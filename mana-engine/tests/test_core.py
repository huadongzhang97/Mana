from mana_engine.layout import native_artifact_path, project_path
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from mana_engine.reference.backend import CudaBackend, cpu_expert
from mana_engine.core.cache import TierCache
from mana_engine.core.ioqueue import IOQueue
from mana_engine.core.planner import Planner, Strategies
from mana_engine.reference.storage import ExpertStore
from mana_engine.core.trace import replay

ROOT = Path(__file__).resolve().parents[1]


class CacheTests(unittest.TestCase):
    def test_pinned_and_loading_entries_cannot_be_evicted(self):
        cache = TierCache(8, lambda key: key[1])
        a = cache.reserve((0, 0), 8, pin=True)
        self.assertIsNone(cache.reserve((1, 1), 8))
        cache.publish(a, b"weights")
        self.assertIsNone(cache.reserve((1, 1), 8))
        cache.release(a)
        b = cache.reserve((1, 1), 8)
        self.assertIsNotNone(b)
        self.assertEqual(cache.peak, 8)

    def test_stale_publish_rejected(self):
        disposed = []
        cache = TierCache(8, lambda key: 0, disposed.append)
        a = cache.reserve((0, 0), 8)
        cache.abort(a)
        b = cache.reserve((0, 0), 8)
        self.assertFalse(cache.publish(a, "stale"))
        self.assertEqual(disposed, ["stale"])
        self.assertTrue(cache.publish(b, "fresh"))
        self.assertEqual(cache.entries[(0, 0)].value, "fresh")

    def test_failed_admission_does_not_evict_partial_victims(self):
        cache = TierCache(12, lambda key: key[1])
        a = cache.reserve((0, 0), 4)
        cache.publish(a, 0)
        b = cache.reserve((0, 1), 8, pin=True)
        cache.publish(b, 1)
        self.assertIsNone(cache.reserve((1, 0), 8))
        self.assertIn(a.key, cache.entries)
        self.assertEqual(cache.bytes, 12)

    def test_cross_layer_capacity_and_baseline_quotas(self):
        dynamic = TierCache(16, lambda key: 0)
        fixed = TierCache(16, lambda key: 0, quotas={0: 8, 1: 8})
        for cache in (dynamic, fixed):
            entry = cache.reserve((0, 0), 8, pin=True)
            cache.publish(entry, 0)
        self.assertIsNotNone(dynamic.reserve((0, 1), 8))
        self.assertIsNone(fixed.reserve((0, 1), 8))

    def test_low_value_prefetch_cannot_displace_hot_data(self):
        cache = TierCache(8, lambda key: key[1])
        entry = cache.reserve((0, 9), 8)
        cache.publish(entry, 9)
        self.assertIsNone(cache.reserve((1, 0), 8, prefetch=True))
        self.assertIn(entry.key, cache.entries)


class PlannerTests(unittest.TestCase):
    def test_deadline_rejects_late_prediction(self):
        planner = Planner(Strategies(), 2, {(0, 0): 2**20, (1, 0): 2**20})
        planner.cost.layer_ms = 1
        planner.cost.io_ms_mb = 5
        self.assertEqual(planner.prefetch_candidates([((1, 0), .9, 1)], 0), [])

    def test_cpu_only_and_window_bounds(self):
        planner = Planner(Strategies(), 2, {(0, 0): 100})
        self.assertEqual(planner.placements({(0, 0): [0]}, set(), False), {(0, 0): "cpu"})
        for remaining in range(1, 8):
            self.assertLessEqual(planner.width(4, remaining), min(4, remaining))


class IOQueueTests(unittest.TestCase):
    def test_prefetch_deadline_orders_waiting_requests(self):
        pool = IOQueue(1)
        started, gate = threading.Event(), threading.Event()
        order = []
        def blocker():
            started.set()
            gate.wait(2)
        pool.submit(blocker)
        self.assertTrue(started.wait(1))
        late = pool.submit(lambda: order.append("late"), priority=1, deadline=20)
        early = pool.submit(lambda: order.append("early"), priority=1, deadline=10)
        gate.set()
        early.result(2)
        late.result(2)
        pool.shutdown()
        self.assertEqual(order, ["early", "late"])

    def test_demand_priority_and_queued_cancellation(self):
        pool = IOQueue(1)
        started, gate = threading.Event(), threading.Event()
        order = []
        def blocker():
            started.set()
            gate.wait(2)
        active = pool.submit(blocker)
        self.assertTrue(started.wait(1))
        speculative = pool.submit(lambda: order.append("prefetch"), priority=1)
        cancelled = pool.submit(lambda: order.append("cancelled"), priority=1)
        demand = pool.submit(lambda: order.append("demand"), priority=0)
        self.assertTrue(cancelled.cancel())
        gate.set()
        active.result(2)
        demand.result(2)
        speculative.result(2)
        pool.shutdown()
        self.assertEqual(order, ["demand", "prefetch"])

    def test_promoted_request_executes_only_once(self):
        pool = IOQueue(1)
        started, gate = threading.Event(), threading.Event()
        calls = []
        def blocker():
            started.set()
            gate.wait(2)
        pool.submit(blocker)
        self.assertTrue(started.wait(1))
        task = pool.submit(lambda: calls.append(1), priority=1)
        self.assertTrue(pool.promote(task))
        gate.set()
        task.result(2)
        pool.shutdown()
        self.assertEqual(calls, [1])


class StorageTests(unittest.TestCase):
    def test_parallel_aligned_reads_and_truncation(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            h, f = 4, 8
            data = np.arange(3*h*f, dtype=np.float32)
            (root / "experts.bin").write_bytes(data.tobytes() + b"\0"*(4096-data.nbytes))
            manifest = {"format": "mana_engine-f32-v1", "hidden": h, "ffn": f,
                        "entries": {"0:0": {"offset": 0, "bytes": data.nbytes, "read_bytes": 4096}}}
            (root / "experts.json").write_text(json.dumps(manifest))
            store = ExpertStore(root, direct=True)
            try:
                with ThreadPoolExecutor(max_workers=3) as pool:
                    for result in pool.map(store.read, [(0, 0)]*9):
                        np.testing.assert_array_equal(result, data)
                self.assertEqual(store.read_bytes, 9*4096)
            finally:
                store.close()
            (root / "experts.bin").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                ExpertStore(root)


class TraceTests(unittest.TestCase):
    def test_live_trace_and_bounded_replay(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            trace = root / "trace.jsonl"
            rows = [{"type": "metadata", "schema": "mana_engine-live-v1", "expert_bytes": 4096}]
            rows.extend({"type": "layer", "layer": layer, "ids": [[0, 1]], "weights": [[.5, .5]]}
                        for _ in range(3) for layer in range(2))
            trace.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            result = replay(trace, "all", ram_bytes=8192, gpu_bytes=4096)
            self.assertEqual(result["measurement"], "simulation")
            self.assertLessEqual(result["ram_cache_peak_bytes"], 8192)
            self.assertLessEqual(result["gpu_cache_peak_bytes"], 4096)
            self.assertGreater(result["expert_read_bytes"], 0)
            trace.write_text('{"type": "metadata", "schema": "unknown"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported trace schema"):
                replay(trace)


@unittest.skipUnless((native_artifact_path('build/mana_engine_cuda.dll')).exists() or
                     (project_path('build/libmana_engine_cuda.so')).exists(), "CUDA backend not built")
class CudaTests(unittest.TestCase):
    def test_swiglu_matches_cpu_for_single_and_batch(self):
        rng = np.random.RandomState(4)
        blob = rng.normal(0, .1, 3*16*32).astype(np.float32)
        backend = CudaBackend(16, 32, 8)
        pointer = backend.upload(blob)
        try:
            for count in (1, 3, 8):
                x = rng.normal(size=(count, 16)).astype(np.float32)
                np.testing.assert_allclose(backend.evaluate(pointer, x), cpu_expert(blob, x, 16, 32), atol=2e-6, rtol=2e-5)
        finally:
            backend.free(pointer)
            backend.close()


if __name__ == "__main__":
    unittest.main()
