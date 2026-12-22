"""Live bounded OOC execution; caches and planner are shared across phases."""
import json
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mana_engine.reference.backend import CudaBackend, cpu_expert, F32ExpertExecutor
from mana_engine.core.budget import BudgetManager
from mana_engine.core.execution import WeightLease, submit_expert
from mana_engine.core.cache import TierCache
from mana_engine.core.ioqueue import IOQueue
from mana_engine.core.planner import Planner
from mana_engine.reference.storage import ExpertStore
from mana_engine.core.residency import ResidencyPolicy


class Recorder:
    def __init__(self, path=None):
        self.file = Path(path).open("w", encoding="utf-8") if path else None
        self.lock = threading.Lock()

    def write(self, event):
        if self.file:
            with self.lock:
                self.file.write(json.dumps(event, ensure_ascii=False) + "\n")

    def close(self):
        if self.file:
            self.file.close()


@dataclass
class SourceLease:
    future: object
    entry: object = None
    transient: bool = False


class Runtime:
    def __init__(self, model_path, strategies, ram_cache_bytes, gpu_bytes,
                 maximum=32, cpu_workers=2, io_workers=2, direct=True, trace=None,
                 eviction_policy="cost", retention="none", retain_fraction=.75, retention_alpha=.5, retention_handoff=False,
                 memory=None):
        if maximum <= 0 or cpu_workers <= 0 or io_workers <= 0 or ram_cache_bytes < 0 or gpu_bytes < 0:
            raise ValueError("invalid runtime capacity or worker count")
        self.store = ExpertStore(model_path, direct)
        self.maximum = maximum
        sizes = {k: v["read_bytes"] for k, v in self.store.entries.items()}
        self.planner = Planner(strategies, self.store.manifest["layers"], sizes, cpu_workers)
        self.residency = ResidencyPolicy(sizes, self.store.manifest["layers"],
            max(k[1] for k in sizes) + 1, ram_cache_bytes, eviction_policy, retention, retain_fraction, retention_alpha, retention_handoff)
        self.recorder = Recorder(trace)
        self.stats = {"cpu_jobs": 0, "gpu_jobs": 0, "gpu_fallbacks": 0,
                      "ram_hits": 0, "gpu_hits": 0, "prefetch_issued": 0,
                      "prefetch_on_time": 0, "prefetch_late": 0, "prefetch_rejected": 0,
                      "prefetch_used": 0, "prefetch_cancelled": 0, "read_ms": 0.0,
                      "prefill_read_calls": 0, "decode_read_calls": 0,
                      "prefill_read_bytes": 0, "decode_read_bytes": 0}
        self.current_phase = "prefill"
        self.stats_lock = threading.Lock()
        self.io = self.cpu = self.gpu_queue = None
        self.stage_slots = io_workers
        self.stage_bytes = max(sizes.values()) * self.stage_slots
        self.stage_gate = threading.BoundedSemaphore(self.stage_slots)
        self.pending = 0
        self.pending_lock = threading.Lock()
        self.read_futures = set()
        self.backend = None
        self.memory = memory or BudgetManager(ram_cache_bytes + self.stage_bytes, gpu_bytes,
            "reference runtime expert cache, bounded staging and CUDA scratch")
        self.reservations = []
        try:
            self.reservations.append(self.memory.reserve("ram", self.stage_bytes, "io_staging"))
            if gpu_bytes:
                needed = maximum * (2*self.store.h + 2*self.store.f)*4 + 256*1024
                if gpu_bytes < needed + max(v["bytes"] for v in self.store.entries.values()):
                    raise ValueError("GPU budget cannot fit scratch plus one expert")
                self.reservations.append(self.memory.reserve("gpu", needed, "kernel_workspace"))
                self.backend = CudaBackend(self.store.h, self.store.f, maximum)
                if self.backend.scratch_bytes != needed:
                    raise RuntimeError("CUDA workspace differs from declared reservation")
            self.executor = F32ExpertExecutor(self.backend)
            self.io = IOQueue(io_workers)
            self.cpu = ThreadPoolExecutor(max_workers=cpu_workers, thread_name_prefix="mesh-cpu")
            self.gpu_queue = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mesh-gpu")
            gpu_cache_bytes = gpu_bytes - self.backend.scratch_bytes if self.backend else 0
            ram_quotas = None if strategies.cache else self.planner.quotas(ram_cache_bytes)
            gpu_quotas = None if strategies.cache else self.planner.quotas(gpu_cache_bytes)
            self.ram = TierCache(ram_cache_bytes, lambda k: self.residency.score(k, lambda key: self.planner.score(key, "ram")),
                                 quotas=ram_quotas, memory=self.memory, tier="ram")
            self.gpu = TierCache(gpu_cache_bytes, lambda k: self.planner.score(k, "gpu"),
                                 dispose=self.backend.free if self.backend else None, quotas=gpu_quotas,
                                 memory=self.memory, tier="gpu")
        except BaseException:
            for pool in (self.io, self.cpu, self.gpu_queue):
                if pool is not None:
                    pool.shutdown(wait=True)
            self.store.close()
            self.recorder.close()
            if self.backend:
                self.backend.close()
            for reservation in self.reservations:
                reservation.close()
            raise

    def add(self, name, amount=1):
        with self.stats_lock:
            self.stats[name] += amount

    def calibrate(self):
        """Warm libraries and measure both paths before timed inference begins."""
        blob = self.store.read((0, 0))
        rows = np.ones((min(4, self.maximum), self.store.h), dtype=np.float32) * 0.01
        cpu_expert(blob, rows, self.store.h, self.store.f)
        times = []
        for _ in range(3):
            start = time.perf_counter()
            cpu_expert(blob, rows, self.store.h, self.store.f)
            times.append((time.perf_counter()-start)*1000/len(rows))
        self.planner.cost.observe("cpu_ms_row", float(np.median(times)))
        if self.backend:
            start = time.perf_counter()
            reservation = self.memory.reserve("gpu", blob.nbytes, "calibration_weight")
            pointer = None
            try:
                pointer = self.backend.upload(blob)
                self.planner.cost.observe("h2d_ms_mb", (time.perf_counter()-start)*1000/(blob.nbytes/2**20))
                self.backend.evaluate(pointer, rows)
                times = []
                for _ in range(3):
                    start = time.perf_counter()
                    self.backend.evaluate(pointer, rows)
                    times.append((time.perf_counter()-start)*1000/len(rows))
                self.planner.cost.observe("gpu_ms_row", float(np.median(times)))
            finally:
                if pointer is not None:
                    self.backend.free(pointer)
                reservation.close()
        self.store.read_bytes = 0
        self.store.read_calls = 0

    def _read(self, key, phase):
        start = time.perf_counter()
        data = self.store.read(key)
        ms = (time.perf_counter() - start) * 1000
        self.planner.cost.observe("io_ms_mb", ms / (self.store.entries[key]["read_bytes"] / 2**20))
        self.add("read_ms", ms)
        self.add(phase + "_read_calls")
        self.add(phase + "_read_bytes", self.store.entries[key]["read_bytes"])
        return data

    def _submit_read(self, key, prefetch=False, deadline=None):
        with self.pending_lock:
            self.pending += 1
        try:
            if deadline is None:
                deadline = time.perf_counter() + self.planner.cost.layer_ms/1000
            future = self.io.submit(self._read, key, self.current_phase, priority=int(prefetch), deadline=deadline)
            with self.pending_lock:
                self.read_futures.add(future)
            def finished(done):
                with self.pending_lock:
                    self.pending -= 1
                    self.read_futures.discard(done)
            future.add_done_callback(finished)
            return future
        except BaseException:
            with self.pending_lock:
                self.pending -= 1
            raise

    def _cached_read(self, entry, deadline=None):
        future = self._submit_read(entry.key, entry.prefetched, deadline)
        entry.value = future
        reference = weakref.ref(entry)
        cache_reference = weakref.ref(self.ram)
        def landed(done):
            current, cache = reference(), cache_reference()
            if done.cancelled() or done.exception() is not None:
                if current is not None and cache is not None:
                    with cache.lock:
                        if not current.pins:
                            cache.abort(current)
                return
            if current is not None and cache is not None:
                cache.publish(current, done)
        future.add_done_callback(landed)
        return future

    def source(self, key):
        with self.ram.lock:
            entry = self.ram.acquire(key)
            if entry is not None:
                self.io.promote(entry.value)
                self.add("ram_hits")
                if entry.prefetched:
                    if not getattr(entry, "prefetch_consumed", False):
                        self.add("prefetch_used")
                        self.add("prefetch_on_time" if entry.ready else "prefetch_late")
                        entry.prefetch_consumed = True
                return SourceLease(entry.value, entry)
            entry = self.ram.reserve(key, self.store.entries[key]["read_bytes"], pin=True)
            if entry is None:
                # Cancel only queued, unleased speculative work. In-flight reads retain ownership.
                victims = sorted((e for e in self.ram.entries.values() if e.prefetched and not e.pins and not e.ready),
                                 key=lambda e: self.planner.score(e.key, "ram"))
                for victim in victims:
                    if victim.value.cancel():
                        self.ram.abort(victim)
                        self.add("prefetch_cancelled")
                        entry = self.ram.reserve(key, self.store.entries[key]["read_bytes"], pin=True)
                        if entry is not None:
                            break
            if entry is not None:
                try:
                    return SourceLease(self._cached_read(entry), entry)
                except BaseException:
                    self.ram.release(entry)
                    self.ram.abort(entry)
                    raise
        # Overflow does not allocate an unbounded list of blobs. Backpressure limits it.
        self.stage_gate.acquire()
        try:
            return SourceLease(self._submit_read(key), transient=True)
        except BaseException:
            self.stage_gate.release()
            raise

    def release_source(self, lease):
        if lease is None:
            return
        lease.future = None
        if lease.entry is not None:
            entry = lease.entry
            lease.entry = None
            with self.ram.lock:
                self.ram.release(entry)
                if (not entry.pins and not entry.ready and entry.value is not None and entry.value.done()
                        and (entry.value.cancelled() or entry.value.exception() is not None)):
                    self.ram.abort(entry)
        if lease.transient:
            lease.transient = False
            self.stage_gate.release()

    def prefetch(self, predictions):
        predictions = list(predictions)
        deadlines = {key: time.perf_counter()+ahead*self.planner.cost.layer_ms/1000
                     for key, _, ahead in predictions}
        with self.pending_lock:
            pending = self.pending
        for key in self.planner.prefetch_candidates(predictions, pending):
            with self.ram.lock:
                if key in self.ram.entries:
                    continue
                entry = self.ram.reserve(key, self.store.entries[key]["read_bytes"], prefetch=True)
                if entry is None:
                    self.add("prefetch_rejected")
                    continue
                try:
                    self._cached_read(entry, deadlines[key])
                except BaseException:
                    self.ram.abort(entry)
                    raise
                self.add("prefetch_issued")

    def _execute(self, key, rows, lease, placement, gpu_entry):
        blob = None
        acquired_gpu = gpu_entry
        held = None
        def release_resources():
            nonlocal acquired_gpu, blob
            blob = None
            if acquired_gpu is not None:
                with self.gpu.lock:
                    self.gpu.release(acquired_gpu)
                    if not acquired_gpu.ready and not acquired_gpu.pins:
                        self.gpu.abort(acquired_gpu)
                acquired_gpu = None
            self.release_source(lease)
        try:
            if placement == "gpu" and acquired_gpu is None:
                blob = lease.future.result()
                acquired_gpu = self.gpu.reserve(key, blob.nbytes, pin=True)
                if acquired_gpu is not None:
                    start = time.perf_counter()
                    pointer = self.backend.upload(blob)
                    self.planner.cost.observe("h2d_ms_mb", (time.perf_counter()-start)*1000 / (blob.nbytes/2**20))
                    self.gpu.publish(acquired_gpu, pointer)
                else:
                    placement = "cpu"
                    self.add("gpu_fallbacks")
            if placement == "gpu":
                start = time.perf_counter()
                held = WeightLease(acquired_gpu.value, release_resources)
                result = submit_expert(self.executor, self.store.groups[key[0]].block(key[1]),
                                       held, rows, "gpu").result()
                self.planner.cost.observe("gpu_ms_row", (time.perf_counter()-start)*1000/len(rows))
                self.add("gpu_jobs")
            else:
                if blob is None:
                    blob = lease.future.result()
                start = time.perf_counter()
                held = WeightLease(blob, release_resources)
                result = submit_expert(self.executor, self.store.groups[key[0]].block(key[1]),
                                       held, rows, "cpu").result()
                self.planner.cost.observe("cpu_ms_row", (time.perf_counter()-start)*1000/len(rows))
                self.add("cpu_jobs")
            return result
        finally:
            if held is not None:
                held.close()
            else:
                release_resources()

    def layer(self, layer, x, ids, weights, predictions=(), phase="decode", window=0):
        start = time.perf_counter()
        self.current_phase = phase
        self.planner.current_layer = layer
        groups = {}
        for row in range(len(x)):
            for rank, expert in enumerate(ids[row]):
                groups.setdefault((layer, int(expert)), []).append((row, rank))
        for key, indices in groups.items():
            self.planner.touch(key, len(indices))
            self.residency.touch(key)
        if phase == "prefill":
            with self.gpu.lock:
                excluded = {k for k, e in self.gpu.entries.items() if e.ready}
            self.residency.observe(layer, len(x), {k: len(v) for k, v in groups.items()}, excluded)
        else:
            self.residency.begin_decode()
        self.prefetch(predictions)
        with self.gpu.lock:
            resident = {k for k, e in self.gpu.entries.items() if e.ready}
        places = self.planner.placements(groups, resident, self.backend is not None)
        futures = []
        try:
            for key, indices in groups.items():
                place = places[key]
                gpu_entry = self.gpu.acquire(key) if place == "gpu" else None
                if gpu_entry is not None:
                    lease = None
                    self.add("gpu_hits")
                else:
                    lease = self.source(key)
                try:
                    rows = np.ascontiguousarray(x[[r for r, _ in indices]])
                    pool = self.gpu_queue if place == "gpu" else self.cpu
                    future = pool.submit(self._execute, key, rows, lease, place, gpu_entry)
                except BaseException:
                    if gpu_entry:
                        self.gpu.release(gpu_entry)
                    self.release_source(lease)
                    raise
                futures.append((indices, future))
            result = np.zeros_like(x)
            # Fixed reduction order independent of task completion order.
            for indices, future in futures:
                values = future.result()
                for j, (row, rank) in enumerate(indices):
                    result[row] += weights[row, rank] * values[j]
        except BaseException:
            for _, future in futures:
                try:
                    future.result()
                except BaseException:
                    pass
            raise
        ms = (time.perf_counter()-start)*1000
        self.planner.cost.observe("layer_ms", ms)
        self.recorder.write({"type": "layer", "phase": phase, "window": window,
                             "layer": layer, "ids": ids.tolist(), "weights": weights.tolist(),
                             "elapsed_ms": ms, "placements": {str(k[1]): v for k, v in places.items()}})
        return result

    def metrics(self):
        return {**self.stats, "expert_read_calls": self.store.read_calls,
                "weight_descriptor": self.store.descriptor.summary(),
                "managed_budget": self.memory.snapshot(),
                "execution_interface": "leased-weight-v1; synchronous CPU/CUDA completion",
                "expert_read_bytes": self.store.read_bytes,
                "read_semantics": "unbuffered_aligned_requests" if self.store.direct else "buffered_logical_requests",
                "ram_cache_budget_bytes": self.ram.budget, "ram_cache_peak_bytes": self.ram.peak,
                "gpu_cache_budget_bytes": self.gpu.budget, "gpu_cache_peak_bytes": self.gpu.peak,
                "staging_reserved_bytes": self.stage_bytes,
                "gpu_scratch_bytes": self.backend.scratch_bytes if self.backend else 0,
                "wasted_prefetch_bytes": self.ram.wasted_prefetch_bytes + sum(
                    e.size for e in self.ram.entries.values() if e.prefetched and not e.used),
                "cost_model": self.planner.cost.snapshot(), **self.residency.metrics()}

    def drain_reads(self):
        with self.pending_lock:
            futures = list(self.read_futures)
        for future in futures:
            if not future.cancelled():
                future.result()

    def close(self):
        # Consumers finish before sources and buffers can be destroyed.
        self.cpu.shutdown(wait=True)
        self.gpu_queue.shutdown(wait=True)
        self.io.shutdown(wait=True)
        self.gpu.close()
        self.ram.close()
        if self.backend:
            self.backend.close()
        self.store.close()
        self.recorder.close()
        for reservation in self.reservations:
            reservation.close()
