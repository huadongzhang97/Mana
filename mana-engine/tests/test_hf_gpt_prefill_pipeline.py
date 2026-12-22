"""Route coverage and opt-in real CUDA tests for bounded native prefill."""
import ctypes
import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from mana_engine.backends.gpt_oss.hf_gpt_prefill_pipeline import NativeExpert, ordered_groups, batch_capacity


class PrefillGroupingTests(unittest.TestCase):
    def test_ordered_groups_preserves_rank_and_row_not_expert_sort(self):
        routes = [[3, 1], [0, 3], [1, 0]]
        groups = ordered_groups(routes, 4)
        self.assertEqual(groups, [(3, [(0, 0), (1, 1)]),
                                  (1, [(0, 1), (2, 0)]), (0, [(1, 0), (2, 1)])])
        self.assertEqual(ordered_groups(routes, 4, reversed(groups)), list(reversed(groups)))

    def test_ordered_groups_rejects_omission_duplicate_rank_or_changed_order(self):
        routes = [[0, 1], [1, 0]]
        groups = ordered_groups(routes, 2)
        for bad in (groups[:1], groups + groups[:1],
                    [(0, [(1, 1), (0, 0)]), groups[1]],
                    [(0, [(0, 0), (0, 1)]), groups[1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ordered_groups(routes, 2, bad)

    def test_invalid_routes_do_not_reach_weight_acquisition(self):
        for routes in ([], [[0, 0]], [[0], [1, 2]], [[-1]], [[4]], [[True]]):
            with self.subTest(routes=routes), self.assertRaises(ValueError):
                ordered_groups(routes, 4)

    def test_single_slot_and_tail_scratch_fallback_are_bounded(self):
        self.assertEqual(batch_capacity(4, 1), 1)
        self.assertEqual(batch_capacity(4, 8, 6, 2), 1)
        self.assertEqual(batch_capacity(4, 8, 4, 4), 2)
        self.assertEqual(batch_capacity(4, 8), 4)
        with self.assertRaises(MemoryError):
            batch_capacity(2, 4, 4)

    def test_native_descriptor_layout_matches_cpp(self):
        self.assertEqual(ctypes.sizeof(NativeExpert), 64)
        self.assertEqual(NativeExpert.count.offset, 56)
        self.assertEqual(NativeExpert.reserved.offset, 60)


@unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_GPT_PREFILL_CUDA') == '1',
                     'set MANA_ENGINE_TEST_GPT_PREFILL_CUDA=1 for real CUDA pipeline tests')
class PrefillPipelineCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        cls.t = load_torch()
        if not cls.t.cuda.is_available():
            raise unittest.SkipTest('CUDA unavailable')

    def fixture(self, mode, batch=2, payloads=None):
        from mana_engine.backends.gpt_oss.hf_gpt_prefill_pipeline import GptPrefillPipeline
        t = self.t
        t.manual_seed(913)
        if payloads is None:
            payloads = []
            for _ in range(4):
                values = {}
                for prefix, outputs, columns in (('gate_up_proj', 128, 64), ('down_proj', 64, 64)):
                    values[prefix + '_blocks'] = t.randint(0, 256, (outputs, columns // 2),
                        dtype=t.uint8, device='cuda')
                    values[prefix + '_scales'] = t.randint(122, 126, (outputs, columns // 32),
                        dtype=t.uint8, device='cuda')
                    values[prefix + '_bias'] = t.randn(outputs, dtype=t.bfloat16, device='cuda') * .125
                payloads.append(values)

        class Store:
            gpu = SimpleNamespace(slots=2)
            budget = SimpleNamespace(snapshot=lambda: dict(categories={'gpu': {'compute workspace': 2**30}}))
            index = SimpleNamespace(groups={(0, expert): {} for expert in range(4)})

            def __init__(self):
                self.pending, self.active, self.peak, self.acquires = [], set(), 0, []

            def reap(self, force=False):
                if force:
                    for event, _ in self.pending:
                        event.synchronize()
                    self.pending.clear()
                else:
                    self.pending = [(event, lease) for event, lease in self.pending if not event.query()]

            @contextmanager
            def expert(self, layer, expert):
                if expert in self.active or len(self.active) >= self.gpu.slots:
                    raise AssertionError('prefill exceeded its bounded expert lease group')
                self.active.add(expert)
                self.peak = max(self.peak, len(self.active))
                self.acquires.append(expert)
                try:
                    yield payloads[expert]
                finally:
                    self.active.remove(expert)
                    event = t.cuda.Event()
                    event.record()
                    self.pending.append((event, SimpleNamespace(value={'slot': expert % 2})))

        store = Store()
        model = SimpleNamespace(store=store, torch=t, device=t.device('cuda', t.cuda.current_device()),
            dtype=t.bfloat16, config=dict(hidden_size=64, intermediate_size=64,
                num_local_experts=4, num_experts_per_tok=2, swiglu_limit=7.))
        library = os.environ.get('MANA_ENGINE_GPT_PREFILL_DLL')
        return GptPrefillPipeline(model, library_path=library, mode=mode, batch_experts=batch), payloads

    def test_submit_is_bitwise_same_new_math_as_eager_control_with_real_cuda(self):
        t = self.t
        for rows in (2, 7, 33, 257):
            with self.subTest(rows=rows):
                native, payloads = self.fixture('submit')
                control, _ = self.fixture('control', payloads=payloads)
                try:
                    routes = [[row % 4, (row + 1) % 4] for row in range(rows)]
                    hidden = t.randn(rows, 64, device='cuda', dtype=t.bfloat16) * .25
                    probabilities = t.softmax(t.randn(rows, 2, device='cuda'), dim=-1).bfloat16()
                    expected = control.run(hidden, 0, routes, probabilities)
                    actual = native.run(hidden, 0, routes, probabilities)
                    t.cuda.synchronize()
                    t.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertEqual(native.stats()['prefill_pipeline_peak_batch'], 2)
                    self.assertEqual(native.store.active, set())
                    self.assertEqual(native.store.acquires, list(dict.fromkeys(e for ids in routes for e in ids)))
                    self.assertLessEqual(native.stats()['prefill_pipeline_workspace_bytes'], 128 * 2**20)
                finally:
                    native.close()
                    control.close()

    def test_one_slot_fallback_and_cross_stream_workspace_fence(self):
        t = self.t
        native, payloads = self.fixture('submit', batch=4)
        control, _ = self.fixture('control', payloads=payloads)
        native.store.gpu = SimpleNamespace(slots=1)
        try:
            routes = [[0, 1], [2, 3], [1, 2], [3, 0]]
            hidden = t.randn(4, 64, device='cuda', dtype=t.bfloat16)
            probabilities = t.full((4, 2), .5, device='cuda', dtype=t.bfloat16)
            expected = control.run(hidden, 0, routes, probabilities)
            streams = [t.cuda.Stream(), t.cuda.Stream()]
            results = []
            for stream in streams:
                stream.wait_stream(t.cuda.current_stream())
                with t.cuda.stream(stream):
                    results.append(native.run(hidden, 0, routes, probabilities))
            t.cuda.synchronize()
            for result in results:
                t.testing.assert_close(result, expected, rtol=0, atol=0)
            self.assertEqual(native.stats()['prefill_pipeline_peak_batch'], 1)
        finally:
            native.close()
            control.close()

    def test_bad_payload_releases_acquired_leases_and_close_drains(self):
        t = self.t
        native, payloads = self.fixture('submit')
        payloads[1]['down_proj_blocks'] = payloads[1]['down_proj_blocks'][:, :-1].contiguous()
        try:
            with self.assertRaisesRegex(ValueError, 'geometry'):
                native.run(t.ones(2, 64, device='cuda', dtype=t.bfloat16), 0, [[0, 1], [0, 1]],
                           t.full((2, 2), .5, device='cuda', dtype=t.bfloat16))
            self.assertEqual(native.store.active, set())
        finally:
            native.close()
        self.assertTrue(native.closed)


if __name__ == '__main__':
    unittest.main()
