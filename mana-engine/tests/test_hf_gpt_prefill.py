"""CPU coverage for bounded tail residency and prefill lease ownership."""
from contextlib import contextmanager
from types import SimpleNamespace
import threading
import unittest

from mana_engine.core.weight_runtime import BoundedCache
from mana_engine.backends.gpt_oss.hf_gpt_prefill import GptPrefillResidency


class DeferredFence:
    def __init__(self):
        self.ready = False

    def query(self):
        return self.ready

    def synchronize(self):
        self.ready = True


class PolicyStore:
    """Real cache/leases; fake GPU events stay pending until explicitly drained."""
    def __init__(self, slots):
        self.free = list(range(slots))
        cache = BoundedCache(None, 'gpu', slots, 'test',
            dispose=lambda value: self.free.append(value['slot']), external_capacity=True)
        self.gpu = SimpleNamespace(slots=slots, cache=cache)
        self.pending, self.uploads = [], []
        self.forced_reaps = 0

    def reap(self, force=False):
        if force:
            self.forced_reaps += 1
        remaining = []
        for fence, lease in self.pending:
            if force:
                fence.synchronize()
            if fence.query():
                lease.close()
            else:
                remaining.append((fence, lease))
        self.pending = remaining

    @contextmanager
    def expert(self, layer, expert):
        key = layer, expert
        def load():
            self.uploads.append(key)
            return dict(slot=self.free.pop())
        lease = self.gpu.cache.acquire(key, 1, load)
        try:
            yield lease.value
        finally:
            self.pending.append((DeferredFence(), lease))


class GptPrefillResidencyTests(unittest.TestCase):
    def model(self, slots=8, layers=3, topk=2):
        return SimpleNamespace(store=PolicyStore(slots), config=dict(
            num_hidden_layers=layers, num_experts_per_tok=topk))

    def execute_chunk(self, planner, routes):
        store = planner.store
        for layer in range(planner.model.config['num_hidden_layers']):
            uses = {}
            for row, ids in enumerate(routes):
                for rank, expert in enumerate(ids):
                    uses.setdefault(expert, []).append((row, rank))
            for expert, _ in planner.plan(layer, routes, uses):
                planner.before_acquire()
                with store.expert(layer, expert):
                    planner.hold(layer, expert)
            self.assertLessEqual(store.gpu.cache.used, store.gpu.slots)

    def test_each_layer_tail_survives_without_extra_uploads_or_route_counts(self):
        model = self.model();planner = GptPrefillResidency(model, tail_tokens=1)
        self.execute_chunk(planner, [[0,1],[2,3],[4,5]])
        expected = {(layer, expert) for layer in range(3) for expert in (4,5)}
        self.assertEqual(planner.held, expected)
        self.assertTrue(expected <= set(model.store.gpu.cache.entries))
        self.assertEqual(len(model.store.uploads), 18)
        self.assertEqual(set(model.store.gpu.cache.history.values()), {1})
        self.assertEqual(planner.peak_pins, 6)
        self.assertGreater(model.store.forced_reaps, 0)
        planner.finish();model.store.reap(force=True)
        self.assertTrue(all(entry.pins == 0 for entry in model.store.gpu.cache.entries.values()))
        self.assertEqual(planner.stats()['prefill_residency_live_pins'], 0)

    def test_next_chunk_replaces_prior_tail_after_releasing_pins(self):
        model = self.model();planner = GptPrefillResidency(model, tail_tokens=1)
        self.execute_chunk(planner, [[0,1],[2,3],[4,5]])
        planner.finish()
        self.execute_chunk(planner, [[4,5],[0,1],[2,3]])
        expected = {(layer, expert) for layer in range(3) for expert in (2,3)}
        self.assertEqual(planner.held, expected)
        self.assertTrue(expected <= set(model.store.gpu.cache.entries))
        planner.finish();model.store.reap(force=True)
        self.assertEqual(planner.completed_chunks, 2)

    def test_existing_candidates_are_protected_before_other_uploads(self):
        model = self.model();store = model.store
        for expert in (4,5):
            with store.expert(0, expert):
                pass
        store.reap(force=True)
        planner = GptPrefillResidency(model, tail_tokens=1)
        self.execute_chunk(planner, [[0,1],[2,3],[4,5]])
        self.assertEqual(store.uploads.count((0,4)), 1)
        self.assertEqual(store.uploads.count((0,5)), 1)
        planner.finish();store.reap(force=True)

    def test_tiny_capacity_leaves_scratch_and_does_not_pin(self):
        model = self.model(slots=2)
        planner = GptPrefillResidency(model, tail_tokens=1)
        self.execute_chunk(planner, [[0,1],[2,3]])
        self.assertEqual(planner.capacity, 0)
        self.assertEqual(planner.pins, [])
        planner.finish();model.store.reap(force=True)

    def test_failure_cleanup_releases_real_raw_pins(self):
        model = self.model();planner = GptPrefillResidency(model, tail_tokens=1)
        self.execute_chunk(planner, [[0,1],[2,3],[4,5]])
        with self.assertRaisesRegex(RuntimeError, 'more than once'):
            planner.plan(0, [[4,5]], {4:[(0,0)],5:[(0,1)]})
        planner.finish();model.store.reap(force=True)
        model.store.gpu.cache.close()


class GptPrefillSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        cls.t = load_torch()

    def fixture(self, slots=1, fail_gpu=False, fail_cpu=False):
        from mana_engine.backends.gpt_oss.hf_gpt_prefill import GptPrefillExperts
        t = self.t
        main = threading.get_ident()
        started, gpu_seen = threading.Event(), threading.Event()
        active, calls = set(), []
        class Store:
            cpu_threads = 2
            host = SimpleNamespace(slots=slots)
            gpu = SimpleNamespace(cache=SimpleNamespace(entries={(0,0):SimpleNamespace(ready=True)}))
            index = SimpleNamespace(groups={(0,e):{'data':SimpleNamespace(nbytes=10)} for e in range(4)})
            peak = 0
            def reap(self, force=False):
                pass
            @contextmanager
            def host_expert(self, layer, expert):
                if threading.get_ident() != main:
                    raise AssertionError('host cache mutation escaped caller')
                active.add(expert)
                self.peak = max(self.peak, len(active))
                try:
                    yield dict(expert=expert)
                finally:
                    active.remove(expert)
        class Cpu:
            has_rows = True
            def compute_rows(self, x, payload, architecture, limit, out=None):
                expert = payload['expert']
                if threading.get_ident() == main or expert not in active:
                    raise AssertionError('worker has no host lease')
                calls.append(expert)
                started.set()
                if not gpu_seen.wait(2):
                    raise AssertionError('GPU work was not submitted while CPU task ran')
                if fail_cpu:
                    raise RuntimeError('CPU test failure')
                out.copy_(x*(expert+1))
                return out
        store = Store()
        model = SimpleNamespace(store=store, torch=t, max_chunk=1024,
            config=dict(hidden_size=4, intermediate_size=4, num_experts_per_tok=2))
        class Split(GptPrefillExperts):
            def _gpu(self, hidden, layer, expert, positions, output):
                if threading.get_ident() != main or not started.wait(2):
                    raise AssertionError('GPU/CPU launch order is not overlapped')
                gpu_seen.set()
                if fail_gpu:
                    raise RuntimeError('GPU test failure')
                for row, rank in positions:
                    output[row, rank] = hidden[row]*(expert+1)
                self.gpu_experts += 1
                self.gpu_rows += len(positions)
        return Split(model, Cpu()), store, active, calls

    def test_split_keeps_bounded_host_leases_and_original_rank_weighting(self):
        t=self.t
        executor, store, active, calls = self.fixture()
        try:
            hidden=t.arange(12,dtype=t.bfloat16).reshape(3,4)
            routes=[[0,1],[2,3],[1,2]]
            probability=t.tensor([[.25,.75],[.5,.5],[.75,.25]],dtype=t.bfloat16)
            actual=executor.run(hidden,0,routes,probability)
            per_route=t.stack([t.stack([hidden[row]*(expert+1) for expert in ids])
                               for row,ids in enumerate(routes)])
            expected=t.bmm(probability[:,None,:],per_route).squeeze(1)
            t.testing.assert_close(actual,expected,atol=0,rtol=0)
            self.assertEqual(active,set())
            self.assertEqual(store.peak,1)
            self.assertEqual(calls,[1,2,3])
            self.assertEqual(executor.stats()['prefill_avoided_weight_upload_bytes'],30)
            self.assertEqual(executor.stats()['prefill_cpu_expert_rows'],5)
        finally:
            executor.close()

    def test_gpu_or_cpu_failure_joins_worker_before_releasing_host_lease(self):
        t=self.t
        for gpu, cpu in ((True,False),(False,True)):
            with self.subTest(gpu=gpu,cpu=cpu):
                executor,store,active,calls=self.fixture(fail_gpu=gpu,fail_cpu=cpu)
                try:
                    with self.assertRaisesRegex(RuntimeError,'test failure'):
                        executor.run(t.ones(2,4,dtype=t.bfloat16),0,[[0,1],[0,1]],
                                     t.ones(2,2,dtype=t.bfloat16)*.5)
                    self.assertEqual(active,set())
                    self.assertEqual(calls,[1])
                    self.assertEqual(store.peak,1)
                finally:
                    executor.close()


if __name__ == '__main__':
    unittest.main()
