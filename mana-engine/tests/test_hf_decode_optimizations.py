"""CPU numerical checks for decode-only redundant-work elimination."""
import os
import unittest
from unittest.mock import patch

from mana_engine.adapters.gpt_oss.gpt_oss import attention_with_sinks_efficient
from mana_engine.adapters.mimo.mimo import MiMoModel, attention_efficient
from mana_engine.adapters.glm.glm_flash import GlmFlashModel, PREFIX
from mana_engine.core.weight_runtime import load_torch
from tests.test_mimo import MemoryStore, config
from tests.test_glm_flash import tiny_fixture


torch = load_torch()


class DecodeOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_attention_omits_mask_only_when_every_key_is_visible(self):
        torch.manual_seed(183)
        for family in ('gpt', 'mimo'):
            for count, qpos, kpos, window, should_omit in (
                    (1, 7, 3, 0, True), (1, 7, 3, 5, True),
                    (1, 7, 3, 3, False), (1, 6, 3, 0, False),
                    (2, 7, 3, 0, False)):
                for with_sink in ((True,) if family == 'gpt' else (False, True)):
                    with self.subTest(family=family, count=count, qpos=qpos, window=window, sink=with_sink):
                        seen = []
                        def kernel(q, k, v, bias, need_lse, dropout, causal, scale):
                            seen.append(bias is None)
                            scores = (q.float() @ k.float().transpose(-1, -2))*scale
                            if bias is not None:
                                scores = scores+bias.float()
                            lse = scores.logsumexp(-1)
                            value = (scores.softmax(-1) @ v.float()).to(q.dtype)
                            return value, lse, None, None
                        q = torch.randn(count, 4, 4).bfloat16()
                        k = torch.randn(5, 2, 4).bfloat16()
                        v = torch.randn(5, 2, 4 if family == 'gpt' else 2).bfloat16()
                        sinks = torch.randn(4).bfloat16() if with_sink else None
                        if family == 'gpt':
                            fn, args = attention_with_sinks_efficient, (q, k, v, sinks)
                        else:
                            fn, args = attention_efficient, (q.transpose(0, 1), k.transpose(0, 1),
                                                             v.transpose(0, 1), sinks)
                        with patch.object(torch.ops.aten, '_scaled_dot_product_efficient_attention', kernel):
                            expected = fn(*args, qpos, kpos, window, torch, optimized_decode=False)
                            got = fn(*args, qpos, kpos, window, torch, optimized_decode=True)
                        torch.testing.assert_close(got, expected, atol=0, rtol=0)
                        self.assertEqual(seen, [False, should_omit])

    def test_mimo_reuses_only_current_decode_rope_phases(self):
        cfg = config()
        store = MemoryStore(cfg)
        store.optimized_decode = True
        optimized = MiMoModel(cfg, store, context=24)
        reference = MiMoModel(cfg, MemoryStore(cfg), context=24)
        for token in (1, 7, 9, 2, 5):
            with patch.object(optimized, '_rope_phase', wraps=optimized._rope_phase) as phase:
                got = optimized.forward([token])
                self.assertEqual(phase.call_count, len(optimized._inv_freq))
            torch.testing.assert_close(got, reference.forward([token]), rtol=0, atol=0)
        with patch.object(optimized, '_rope_phase', wraps=optimized._rope_phase) as phase:
            got = optimized.forward([6, 4])
            self.assertEqual(phase.call_count, 2*cfg['num_hidden_layers'])
        torch.testing.assert_close(got, reference.forward([6, 4]), rtol=0, atol=0)

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'opt-in tiny CUDA probe')
    def test_cuda_decode_without_mask_matches_explicit_visible_bias(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        torch.manual_seed(183)
        for family in ('gpt', 'mimo'):
            q = torch.randn(1, 8, 64, device='cuda', dtype=torch.bfloat16)*.3
            k = torch.randn(65, 2, 64, device='cuda', dtype=torch.bfloat16)*.3
            v = torch.randn(65, 2, 64 if family == 'gpt' else 32,
                            device='cuda', dtype=torch.bfloat16)
            sinks = torch.randn(8, device='cuda', dtype=torch.bfloat16)
            if family == 'gpt':
                fn, args = attention_with_sinks_efficient, (q, k, v, sinks)
            else:
                fn, args = attention_efficient, (q.transpose(0, 1), k.transpose(0, 1),
                                                 v.transpose(0, 1), sinks)
            for window in (0, 65):
                with self.subTest(family=family, window=window), torch.inference_mode():
                    expected = fn(*args, 71, 7, window, torch, optimized_decode=False)
                    got = fn(*args, 71, 7, window, torch, optimized_decode=True)
                    torch.testing.assert_close(got, expected, atol=.004, rtol=.009)

    def test_glm_all_selected_pool_shortcut_keeps_tail_and_selection_boundary(self):
        cfg, store = tiny_fixture()
        model = GlmFlashModel(cfg, store, context=16)
        state = model.states[1]
        torch.manual_seed(238)
        state['pooled'].copy_(torch.randn_like(state['pooled']))
        query = torch.randn(cfg['index_n_heads'], cfg['index_head_dim'])
        weights = torch.randn(cfg['index_n_heads'])
        for seen in range(1, 16):
            with self.subTest(seen=seen):
                store.optimized_decode = False
                expected = model._index_rows(query, weights, state, seen)
                store.optimized_decode = True
                got = model._index_rows(query, weights, state, seen)
                torch.testing.assert_close(got, expected, atol=0, rtol=0)
                if seen//cfg['index_kpool'] <= cfg['index_topk']//cfg['index_kpool']:
                    self.assertTrue(torch.equal(got, torch.arange(seen)))

    def test_glm_route_shortcut_keeps_multi_group_selection(self):
        for dtype in (torch.float32, torch.bfloat16):
            cfg, store = tiny_fixture(dtype=dtype)
            # Three singleton groups test that only group==1 is bypassed.
            cfg.update(n_group=3, topk_group=2)
            model = GlmFlashModel(cfg, store, context=16)
            x = torch.randn(3, cfg['hidden_size']).to(dtype)
            prefix = PREFIX+'.layers.1.mlp'
            store.optimized_decode = False
            expected = model._moe(x, 1, prefix)
            store.optimized_decode = True
            actual = model._moe(x, 1, prefix)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
