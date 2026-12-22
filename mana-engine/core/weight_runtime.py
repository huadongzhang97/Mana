"""Shared Torch loading, bounded shard I/O and leased CPU/GPU weight caches."""
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
import importlib
import heapq
import mmap
import os
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from mana_engine.core.cache import TierCache
from mana_engine.core.execution import WeightLease


@dataclass(frozen=True)
class ShardTensor:
    file: str
    offset: int
    nbytes: int
    shape: tuple
    dtype: str


def load_torch():
    local = project_path(".torch-deps")
    managed = (Path(sys.prefix) == runtime_path(".mana_engine", "inference-v1")
               or os.environ.get("MANA_ENGINE_INFERENCE_PYTHON"))
    if not managed and "torch" not in sys.modules and (local / "torch").is_dir():
        sys.path.insert(0, str(local))
    try:
        return importlib.import_module("torch")
    except ImportError:
        raise RuntimeError("This executor requires PyTorch. Run mana-engine setup --model <family>.") from None


class ShardReader:
    """Serial, bounded range reads; direct mode never falls back to page caching."""
    def __init__(self, root, direct=True):
        self.root, self.direct = Path(root), direct
        self.handles = {}
        self.read_bytes = self.logical_bytes = self.calls = 0
        self.seconds = 0.
        self.merge_reads = os.environ.get("MANA_ENGINE_PACKED_READS", "1") != "0"
        self.merged_ranges = 0
        self.capacity = 8 * 2**20
        self.buffer = mmap.mmap(-1, self.capacity)
        if direct and os.name == "nt":
            from ctypes import wintypes as w
            self.api = ctypes.WinDLL("kernel32", use_last_error=True)
            self.api.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, ctypes.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
            self.api.CreateFileW.restype = w.HANDLE
            self.api.ReadFile.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD, ctypes.POINTER(w.DWORD), ctypes.c_void_p]
            self.api.SetFilePointerEx.argtypes = [w.HANDLE, ctypes.c_longlong, ctypes.c_void_p, w.DWORD]
            self.api.CloseHandle.argtypes = [w.HANDLE]

    def handle(self, file):
        if file not in self.handles:
            path = (self.root / file).resolve()
            if self.root.resolve() not in path.parents:
                raise ValueError("shard path escapes model root")
            if self.direct and os.name == "nt":
                h = self.api.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x20000000 | 0x10000000, None)
                if h == ctypes.c_void_p(-1).value:
                    raise ctypes.WinError(ctypes.get_last_error())
            elif self.direct:
                if not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"):
                    raise RuntimeError("direct I/O unsupported; explicitly select --buffered")
                h = os.open(path, os.O_RDONLY | os.O_DIRECT)
            else:
                h = path.open("rb", buffering=0)
            self.handles[file] = h
        return self.handles[file]

    def read_into(self, file, offset, destination):
        h = self.handle(file)
        out = memoryview(destination).cast("B")
        logical = len(out)
        start_time = time.perf_counter()
        address = ctypes.addressof(ctypes.c_char.from_buffer(self.buffer))
        view = memoryview(self.buffer)
        try:
            done = 0
            while done < logical:
                pos = offset + done
                base = pos // 4096 * 4096 if self.direct else pos
                skip = pos - base
                take = min(logical - done, self.capacity - skip)
                request = ((skip + take + 4095) // 4096 * 4096) if self.direct else take
                if self.direct and os.name == "nt":
                    got = ctypes.c_ulong()
                    if not self.api.SetFilePointerEx(h, base, None, 0) or not self.api.ReadFile(h, address, request, ctypes.byref(got), None):
                        raise ctypes.WinError(ctypes.get_last_error())
                    count = got.value
                elif self.direct:
                    count = os.preadv(h, [view[:request]], base)
                else:
                    h.seek(base)
                    count = h.readinto(view[:request])
                # An aligned final read may end at an unaligned shard EOF.
                if count < skip + take:
                    raise IOError("short checkpoint tensor read")
                out[done:done + take] = view[skip:skip + take]
                done += take
                self.read_bytes += count
                self.calls += 1
            self.logical_bytes += logical
        finally:
            view.release()
            out.release()
            self.seconds += time.perf_counter() - start_time

    def read_packed(self, tensors, destination):
        """Read an encoded expert in layout order, merging exact adjacency only.

        Never bridge holes, reorder projections or increase staging capacity.
        The caller owns a lease on the complete destination through completion.
        """
        spans=[]
        total=0
        for spec in tensors:
            if spec.offset<0 or spec.nbytes<=0:
                raise ValueError("invalid packed tensor range")
            if (self.merge_reads and spans and spans[-1][0]==spec.file
                    and spans[-1][1]+spans[-1][2]==spec.offset):
                file,offset,size=spans[-1];spans[-1]=(file,offset,size+spec.nbytes)
                self.merged_ranges+=1
            else:
                spans.append((spec.file,spec.offset,spec.nbytes))
            total+=spec.nbytes
        out=memoryview(destination).cast("B")
        try:
            if total>len(out):raise ValueError("packed destination is too small")
            pos=0
            for file,offset,size in spans:
                self.read_into(file,offset,out[pos:pos+size]);pos+=size
        finally:
            out.release()

    def tensor(self, tensor, torch):
        dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "I32": torch.int32}[tensor.dtype]
        value = torch.empty(tensor.shape, dtype=dtype, device="cpu")
        self.read_into(tensor.file, tensor.offset, value.view(torch.uint8).numpy())
        return value

    def close(self):
        for h in self.handles.values():
            if self.direct and os.name == "nt":
                self.api.CloseHandle(h)
            elif self.direct:
                os.close(h)
            else:
                h.close()
        self.handles.clear()
        self.buffer.close()


class HeapTierCache(TierCache):
    """Lazy heap of evictable entries, with ownership independent of ranking.

    Entry.generation is exclusively the storage-generation contract. Separate
    membership serials invalidate old heap nodes when an entry becomes pinned;
    a later release cannot resurrect an earlier node with the same score.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.heap = []
        self._heap_versions = {}
        self._heap_serial = 0
        self._heap_dirty = False

    def rebuild(self):
        with self.lock:
            self._heap_dirty = True
            heap, versions, serial = [], {}, self._heap_serial
            for entry in self.entries.values():
                if entry.ready and entry.pins == 0:
                    serial += 1
                    heap.append((self.score(entry.key), entry.generation, entry.key, serial))
                    versions[entry.key] = serial
            heapq.heapify(heap)
            # Publish a complete new index only after ranking/heapify succeeds.
            self.heap, self._heap_versions, self._heap_serial = heap, versions, serial
            self._heap_dirty = False

    def _index(self, entry):
        """Index one owned entry; last-release calls this before dropping pin."""
        try:
            # Direct raw acquire/release can happen without touch or eviction.
            # Compact before inserting: a last-release entry still owns pin 1
            # and is deliberately omitted by rebuild, then indexed below before
            # that final pin drops. Failure therefore retains its owner safely.
            if len(self.heap) >= max(32, 3 * len(self.entries)):
                self.rebuild()
            self._heap_serial += 1
            serial = self._heap_serial
            heapq.heappush(self.heap, (self.score(entry.key), entry.generation, entry.key, serial))
            self._heap_versions[entry.key] = serial
        except BaseException:
            # An insertion can fail after a heap node or dict write partially
            # succeeded. The entries/pins remain authoritative for recovery.
            self._heap_dirty = True
            raise

    def touch(self, entry):
        with self.lock:
            if self.entries.get(entry.key) is not entry:
                return
            if entry.ready and entry.pins == 0:
                self._index(entry)
            else:
                self._heap_versions.pop(entry.key, None)
            if len(self.heap) > max(32, 3 * len(self.entries)):
                self.rebuild()

    def acquire(self, key):
        with self.lock:
            entry = super().acquire(key)
            if entry is not None:
                self._heap_versions.pop(key, None)
            return entry

    def reserve(self, key, size, pin=False, prefetch=False):
        with self.lock:
            entry = super().reserve(key, size, pin=pin, prefetch=prefetch)
            if entry is not None and pin:
                self._heap_versions.pop(key, None)
            return entry

    def release(self, entry):
        with self.lock:
            # Match TierCache's errors before changing either index or pins.
            if self.entries.get(entry.key) is not entry or entry.pins <= 0:
                raise RuntimeError("invalid cache lease release")
            if entry.ready and entry.pins == 1:
                # Ranking/allocation failure leaves the final ownership pin
                # intact so the holder can retry release safely. This index is
                # not visible to another operation until the lock is released.
                self._index(entry)
            super().release(entry)

    def _remove(self, entry):
        # Preserve the previous index if a failing disposer retains ownership.
        super()._remove(entry)
        self._heap_versions.pop(entry.key, None)

    def publish(self, entry, value):
        valid = super().publish(entry, value)
        if valid:
            try:
                self.touch(entry)
            except BaseException:
                # Base publication has already made this owned entry ready.
                self._heap_dirty = True
                raise
        return valid

    def _victims(self, same_layer, key):
        if self._heap_dirty:
            self.rebuild()
        if same_layer:
            yield from super()._victims(same_layer, key)
            return
        removed, seen, failed = [], set(), False
        try:
            while self.heap:
                score, generation, candidate, version = heapq.heappop(self.heap)
                entry = self.entries.get(candidate)
                if (entry is None or not entry.ready or entry.pins != 0
                        or entry.generation != generation or candidate in seen
                        or self._heap_versions.get(candidate) != version):
                    continue
                current = self.score(candidate)
                if score != current:
                    self._index(entry)
                    continue
                seen.add(candidate)
                removed.append(entry)
                yield entry
        except GeneratorExit:
            # TierCache.reserve breaks as soon as enough space is selected.
            # Closing that ordinary iterator is not a failed heap operation.
            raise
        except BaseException:
            # A valid popped candidate may not yet be in removed if score()
            # raised. Do not attempt more ranking while preserving that error;
            # the next admission rebuilds every evictable entry from ownership.
            failed = self._heap_dirty = True
            raise
        finally:
            # A failed reservation must leave every still-owned entry evictable.
            if not failed:
                closing = sys.exc_info()[0] is GeneratorExit
                try:
                    for entry in removed:
                        if (self.entries.get(entry.key) is entry and entry.ready
                                and entry.pins == 0):
                            self._index(entry)
                except BaseException:
                    self._heap_dirty = True
                    # Preserve normal iterator close during reserve's break;
                    # remaining entries will be repaired before a later scan.
                    if not closing:
                        raise


class BoundedCache:
    """Frequency/recency retention with current-window preference and hard leases."""
    def __init__(self, budget, tier, capacity, category, dispose=lambda value: None, adaptive=False, external_capacity=False, fill_resident=False):
        self.budget, self.tier, self.capacity, self.category = budget, tier, capacity, category
        self.history = {}
        self.sizes = {}
        self.last = {}
        self.clock = 0
        self.protected = set()
        self.retained = set()
        self.max_entry_bytes = 0
        self.hits = self.misses = 0
        self.metadata_seconds = 0.
        self.adaptive = adaptive
        self.fill_resident = fill_resident
        self.recent = deque()
        self.step_counts = Counter()
        self._fixed_resident_batch = False
        self._retention_dirty = False
        cls = HeapTierCache if adaptive else TierCache
        self.cache = cls(capacity, lambda k: (k in self.retained, (not adaptive and k in self.protected), self.history.get(k, 0), self.last.get(k, 0)),
                               dispose=dispose, memory=None if external_capacity else budget, tier=tier, category=category)

    @property
    def entries(self):
        return self.cache.entries

    @property
    def used(self):
        return self.cache.bytes

    @property
    def evictions(self):
        return self.cache.evictions

    def acquire(self, key, size, loader):
        if self._fixed_resident_batch:
            raise RuntimeError('cannot acquire weights during fixed-resident bookkeeping')
        self.flush_retention()
        started = time.perf_counter()
        self.max_entry_bytes = max(self.max_entry_bytes, size)
        self.sizes[key] = size
        self.history[key] = self.history.get(key, 0) + 1
        if self.adaptive:
            self.step_counts[key] += 1
        self.clock += 1
        self.last[key] = self.clock

        entry = self.cache.acquire(key)
        if entry is not None:
            self.hits += 1
            if self.adaptive: self.cache.touch(entry)
            self.metadata_seconds += time.perf_counter() - started
        else:
            self.misses += 1
            entry = self.cache.reserve(key, size, pin=True)
            self.metadata_seconds += time.perf_counter() - started
            if entry is None:
                raise MemoryError("insufficient unleased capacity in " + self.category)
            try:
                value = loader()
            except BaseException:
                self.cache.release(entry)
                self.cache.abort(entry)
                raise
            if not self.cache.publish(entry, value):
                raise RuntimeError("stale weight cache publication")
        return WeightLease(entry.value, lambda: self.cache.release(entry))

    def freeze_retention(self):
        """Retain a capacity-feasible ready set across the next layer scan.

        Two maximum-sized blocks remain available for nested demand leases.
        No future routes or unbudgeted bypass allocations are needed.
        """
        if self._fixed_resident_batch:
            raise RuntimeError('cannot freeze through the general API during fixed-resident bookkeeping')
        self.flush_retention()
        self._retention_dirty = True
        self._advance_retention_window()
        self.flush_retention()

    def _advance_retention_window(self):
        """Advance demand aging once; resident selection is a separate view."""
        if self.adaptive:
            self.recent.append(self.step_counts)
            self.step_counts = Counter()
            if len(self.recent) >= 8:
                for key, count in self.recent.popleft().items():
                    self.history[key] -= count

    def _materialize_retention(self):
        capacity = max(0, self.capacity - 2 * self.max_entry_bytes)
        chosen, used = set(), 0
        if self.adaptive:
            # Include evicted candidates, so established residents can be
            # replaced by newly useful experts. Sizes are recorded on demand.
            ordered = sorted(self.history, key=lambda k: (self.history[k], self.last[k]), reverse=True)
            for key in ordered:
                size = self.sizes[key]
                entry = self.entries.get(key)
                eligible = self.history[key] > 0 or (self.fill_resident and entry is not None and entry.ready)
                if eligible and used + size <= capacity:
                    chosen.add(key); used += size
        else:
            ordered = sorted(self.entries.values(),
                             key=lambda e: (self.history.get(e.key, 0), self.last.get(e.key, 0)), reverse=True)
            for entry in ordered:
                if entry.ready and used + entry.size <= capacity:
                    chosen.add(entry.key)
                    used += entry.size
        self.retained = chosen
        if self.adaptive: self.cache.rebuild()

    def flush_retention(self):
        """Repair a pending derived ordering before another cache operation.

        The dirty flag clears only after both selection and heap construction
        succeed. A failed finalization can therefore be retried while the
        resident epoch still owns its weight leases.
        """
        if self._retention_dirty:
            with self.cache.lock:
                self._materialize_retention()
                self._retention_dirty = False

    def record_fixed_resident_steps(self, steps):
        """Commit hits and token aging with one final selection/heap rebuild.

        This restricted API executes no user callback and performs no load,
        acquire, reserve, eviction or lease change. The caller must own a fixed
        resident epoch pinning every ready slot. Each step is an ordered list
        of existing Entry objects, with empty steps retaining their aging
        effect. General freeze_retention and acquire keep their usual behavior.

        Intermediate retained sets cannot affect this operation: only history,
        last-use counters and the seven-token window feed the next step. With
        fixed membership, final selection and heap construction depend solely
        on the final metadata. Subclass policies require their own proof and
        deliberately do not enter this path.
        """
        if type(self) is not BoundedCache or not self.adaptive:
            raise ValueError('fixed-resident batches require the standard adaptive retention policy')
        if self._fixed_resident_batch:
            raise RuntimeError('fixed-resident bookkeeping is not reentrant')
        raw = self.cache
        with raw.lock:
            self.flush_retention()
            if any(not entry.ready or entry.pins <= 0 for entry in raw.entries.values()):
                raise RuntimeError('fixed-resident bookkeeping requires every slot to be leased and ready')
            steps = [tuple(step) for step in steps]
            for step in steps:
                for entry in step:
                    if raw.entries.get(entry.key) is not entry or entry.size <= 0:
                        raise ValueError('fixed-resident step references a stale entry')
            if not steps:
                return
            self._fixed_resident_batch = True
            try:
                for step in steps:
                    # Mark dirty before the first mutation. Even an exceptional
                    # exit must rebuild the view of the metadata reached so far.
                    self._retention_dirty = True
                    for entry in step:
                        key = entry.key
                        self.max_entry_bytes = max(self.max_entry_bytes, entry.size)
                        self.sizes[key] = entry.size
                        self.history[key] = self.history.get(key, 0)+1
                        self.step_counts[key] += 1
                        self.clock += 1
                        self.last[key] = self.clock
                        self.hits += 1
                        entry.used = True
                    # Do not touch the heap here: the canonical final rebuild
                    # would discard every intermediate lazy heap item anyway.
                    self._advance_retention_window()
            finally:
                try:
                    self.flush_retention()
                finally:
                    self._fixed_resident_batch = False

    def close(self):
        if self._fixed_resident_batch:
            raise RuntimeError('cannot close weights during fixed-resident bookkeeping')
        self.flush_retention()
        self.cache.close()


