"""Grouped decode preserves each adapter's projection and reduction semantics."""
from contextlib import contextmanager, ExitStack
from types import SimpleNamespace
import unittest

from mana_engine.core.weight_runtime import load_torch
from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel
from mana_engine.adapters.mimo.mimo import MiMoModel
from mana_engine.adapters.glm.glm_flash import GlmFlashModel
from tests.test_gpt_oss import TinyStore as GptStore
from tests.test_mimo import MemoryStore as MiMoStore, config as mimo_config
from tests.test_glm_flash import tiny_fixture


torch = load_torch()


class GroupStore:
    """CPU projection oracle; group leases own every payload through execution."""
    def __init__(self, original, slots=8):
        self.original = original
        self.gpu = SimpleNamespace(slots=slots)
        self.expert_backend = 'grouped'
        self.kernels = self
        self.groups, self.calls = [], []
        self.active = 0
        self.fail_projection = None
        self.has_ordered_sum = False
        self.ordered_sums = []

    def __getattr__(self, name):
        return getattr(self.original, name)

    @contextmanager
    def experts(self, layer, ids):
        self.groups.append((layer, list(ids)))
        with ExitStack() as stack:
            payloads = [stack.enter_context(self.original.expert(layer, expert)) for expert in ids]
            self.active += 1
            try:
                yield payloads
            finally:
                self.active -= 1

    def grouped_linear(self, x, payloads, prefix):
        if self.active != 1:
            raise AssertionError('grouped projection escaped expert leases')
        self.calls.append((prefix, x.shape[0], len(payloads)))
        if self.fail_projection == prefix:
            raise RuntimeError('injected grouped projection failure')
        outputs = []
        for i, weights in enumerate(payloads):
            row = x if x.shape[0] == 1 else x[i:i+1]
            if prefix+'_decoded' in weights:
                y = torch.nn.functional.linear(row, weights[prefix+'_decoded'])
                y = y+weights[prefix+'_bias']
            else:
                y = torch.nn.functional.linear(row, weights[prefix+'.weight'])
            outputs.append(y)
        return torch.cat(outputs, dim=0)

    def ordered_weighted_sum(self, projected, weights, ranks, mode='fp32'):
        if self.active != 1:
            raise AssertionError('ordered aggregation escaped expert leases')
        self.ordered_sums.append((list(ranks), mode))
        dtype = torch.float32 if mode == 'fp32' else projected.dtype
        result = torch.zeros((1, projected.shape[1]), dtype=dtype)
        for row, rank in enumerate(ranks):
            result.add_((projected[row:row+1]*weights[0, rank:rank+1]).to(dtype))
        return result.to(projected.dtype)


class GroupedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def cases(self):
        original = GptStore(torch)
        yield 'gpt', original.config, original, GptOssModel
        cfg = mimo_config()
        yield 'mimo', cfg, MiMoStore(cfg), MiMoModel
        for dtype in (torch.float32, torch.bfloat16):
            cfg, original = tiny_fixture(dtype=dtype)
            yield 'glm-'+str(dtype), cfg, original, GlmFlashModel

    def test_full_model_single_token_logits_equal_serial(self):
        for name, cfg, original, cls in self.cases():
            with self.subTest(model=name):
                store = GroupStore(original)
                grouped = cls(cfg, store, context=16)
                serial = cls(cfg, original, context=16)
                for token in (1, 7, 3, 9, 2):
                    torch.testing.assert_close(grouped.forward([token]), serial.forward([token]), rtol=0, atol=0)
                self.assertTrue(store.groups)
                self.assertEqual(store.active, 0)
                for _, expert_ids in store.groups:
                    self.assertEqual(len(expert_ids), cfg['num_experts_per_tok'])
                    if name != 'gpt':
                        self.assertEqual(expert_ids, sorted(expert_ids))
                for prefix, rows, experts in store.calls:
                    self.assertEqual(rows, experts if prefix == 'down_proj' else 1)

    def test_prefill_and_too_small_gpu_arena_use_serial(self):
        for name, cfg, original, cls in self.cases():
            for slots, ids in ((8, [1, 7, 3]), (1, [1])):
                with self.subTest(model=name, slots=slots):
                    store = GroupStore(original, slots)
                    grouped = cls(cfg, store, context=16)
                    serial = cls(cfg, original, context=16)
                    torch.testing.assert_close(grouped.forward(ids), serial.forward(ids), rtol=0, atol=0)
                    self.assertEqual(store.groups, [])

    def test_group_projection_error_releases_all_leases(self):
        for name, cfg, original, cls in self.cases():
            with self.subTest(model=name):
                store = GroupStore(original)
                store.fail_projection = 'down_proj'
                model = cls(cfg, store, context=16)
                with self.assertRaisesRegex(RuntimeError, 'injected grouped'):
                    model.forward([1])
                self.assertEqual(store.active, 0)
                self.assertEqual(getattr(original, 'active', 0), 0)
                self.assertEqual(model.position, 0)

    def test_older_kernel_dll_without_grouped_capability_uses_serial(self):
        for name, cfg, original, cls in self.cases():
            with self.subTest(model=name):
                store = GroupStore(original)
                store.has_grouped = False
                grouped = cls(cfg, store, context=16)
                serial = cls(cfg, original, context=16)
                torch.testing.assert_close(grouped.forward([1]), serial.forward([1]), rtol=0, atol=0)
                self.assertEqual(store.groups, [])

    def test_gpt_keeps_topk_rank_order_and_separate_bias_rounding(self):
        original = GptStore(torch)
        store = GroupStore(original)
        model = GptOssModel(original.config, store, context=16)
        serial = GptOssModel(original.config, original, context=16)
        x = torch.linspace(-3, 2, 8).reshape(1, 8).bfloat16()
        ids = torch.tensor([[3, 1]])
        probabilities = torch.tensor([[.75, .25]]).bfloat16()
        got = model._expert_outputs(x, 0, ids, probabilities)
        expected = serial._expert_outputs(x, 0, ids, probabilities)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        self.assertEqual(store.groups, [(0, [3, 1])])

    def test_ordered_reduction_and_decode_shortcuts_keep_exact_logits(self):
        for name, cfg, original, cls in self.cases():
            with self.subTest(model=name):
                store = GroupStore(original)
                store.optimized_decode = True
                store.has_ordered_sum = True
                grouped = cls(cfg, store, context=16)
                serial = cls(cfg, original, context=16)
                for token in (1, 7, 3, 9, 2, 4, 8):
                    torch.testing.assert_close(grouped.forward([token]), serial.forward([token]), rtol=0, atol=0)
                if name == 'mimo':
                    self.assertEqual({mode for _, mode in store.ordered_sums}, {'fp32'})
                elif name == 'glm-torch.bfloat16':
                    self.assertEqual({mode for _, mode in store.ordered_sums}, {'bf16_step'})
                else:
                    self.assertEqual(store.ordered_sums, [])


if __name__ == '__main__':
    unittest.main()
