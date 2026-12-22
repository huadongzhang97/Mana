"""Stateless segment invariants and opt-in CUDA replay correctness."""
import os
import unittest

from mana_engine.backends.shared.hf_decode_graph import CudaGraphSegment, GptOssDecodeGraphs, gpt_pre_attention, gpt_post_attention
from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel
from mana_engine.core.weight_runtime import load_torch
from tests.test_gpt_oss import TinyStore


class DecodeGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = load_torch()

    def cuda_model(self):
        t = self.torch
        store = TinyStore(t)
        store.device = t.device('cuda:0')
        store.weights = {name: value.to(store.device) for name, value in store.weights.items()}
        store.experts = {key: {name: (value.to(store.device) if t.is_tensor(value) else value)
                              for name, value in payload.items()}
                         for key, payload in store.experts.items()}
        return GptOssModel(store.config, store, context=24, attention_backend='eager')

    def test_cpu_and_empty_graph_inputs_are_rejected(self):
        graph = CudaGraphSegment(self.torch, lambda x: x+1)
        for inputs in ((), (self.torch.ones(1),)):
            with self.assertRaisesRegex(ValueError, 'CUDA tensors'):
                graph(*inputs)
        graph.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            graph(self.torch.ones(1))

    def test_pure_gpt_regions_do_not_touch_kv_or_position(self):
        t = self.torch
        model = GptOssModel(TinyStore(t).config, TinyStore(t), context=24)
        model.position = 11
        model.kv.fill_(float('nan'))
        x = t.randn(1, 8).bfloat16()
        q0, k0, v0 = gpt_pre_attention(model, 0, x, model.cos[0:1], model.sin[0:1])
        q1, k1, v1 = gpt_pre_attention(model, 0, x, model.cos[11:12], model.sin[11:12])
        self.assertFalse(t.equal(q0, q1))
        self.assertFalse(t.equal(k0, k1))
        t.testing.assert_close(v0, v1, atol=0, rtol=0)
        hidden, normalized, indices, probabilities = gpt_post_attention(model, 0, x, t.zeros(1, 16).bfloat16())
        self.assertEqual(tuple(hidden.shape), (1, 8))
        self.assertEqual(tuple(normalized.shape), (1, 8))
        self.assertEqual(tuple(indices.shape), (1, 2))
        t.testing.assert_close(probabilities.sum(-1), t.ones(1).bfloat16())
        self.assertEqual(model.position, 11)
        self.assertTrue(t.isnan(model.kv).all())

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'opt-in tiny CUDA probe')
    def test_replay_updates_inputs_once_per_capture_and_guards_layout(self):
        t = self.torch
        if not t.cuda.is_available(): self.skipTest('CUDA unavailable')
        x = t.randn(1, 32, device='cuda')
        graph = CudaGraphSegment(t, lambda z: z.square()+2*z)
        with t.inference_mode():
            for step in range(4):
                value = x+step
                t.testing.assert_close(graph(value), value.square()+2*value, atol=0, rtol=0)
            self.assertEqual(graph.capture_count, 1)
            self.assertEqual(graph.replay_count, 4)
            with self.assertRaisesRegex(ValueError, 'layout changed'):
                graph(x.reshape(2, 16))
        graph.close()

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'opt-in tiny CUDA probe')
    def test_gpt_segments_refresh_rope_inputs_without_recapture(self):
        t = self.torch
        if not t.cuda.is_available(): self.skipTest('CUDA unavailable')
        store = TinyStore(t)
        store.device = t.device('cuda:0')
        store.weights = {name: value.to(store.device) for name, value in store.weights.items()}
        model = GptOssModel(store.config, store, context=24, attention_backend='eager')
        graphs = GptOssDecodeGraphs(model)
        model.kv.fill_(float('nan'))
        with t.inference_mode():
            for position in (0, 1, 12, 3):
                for layer in range(2):
                    x = t.randn(1, 8, device='cuda').bfloat16()
                    cos, sin = model.cos[position:position+1], model.sin[position:position+1]
                    expected = gpt_pre_attention(model, layer, x, cos, sin)
                    actual = graphs.pre_attention(layer, x, cos, sin)
                    for a, b in zip(actual, expected):
                        t.testing.assert_close(a, b, rtol=0, atol=0)
                    attn = t.randn(1, 16, device='cuda').bfloat16()
                    expected = gpt_post_attention(model, layer, x, attn)
                    actual = graphs.post_attention(layer, x, attn)
                    for a, b in zip(actual, expected):
                        t.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(graphs.profile()['captures'], 4)
            self.assertEqual(graphs.profile()['replays'], 16)
            self.assertEqual(model.position, 0)
            self.assertTrue(t.isnan(model.kv).all())
        graphs.close()
        graphs.close()

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'opt-in tiny CUDA probe')
    def test_full_gpt_decode_and_prefix_truncation_match_eager(self):
        t = self.torch
        if not t.cuda.is_available(): self.skipTest('CUDA unavailable')
        model, eager = self.cuda_model(), self.cuda_model()
        model.decode_graphs = True
        try:
            for tokens in ([1, 7, 3], [2], [8], [4]):
                t.testing.assert_close(model.forward(tokens), eager.forward(tokens), atol=0, rtol=0)
                t.testing.assert_close(model.kv[:, :, :model.position],
                                       eager.kv[:, :, :eager.position], atol=0, rtol=0)
            owner = model._decode_graphs[False]
            self.assertEqual(owner.profile()['captures'], 4)
            for operation, tokens in (('truncate', [6]), ('reset', [8, 2])):
                if operation == 'truncate':
                    model.truncate(2); eager.truncate(2)
                else:
                    model.reset(); eager.reset()
                t.testing.assert_close(model.forward(tokens), eager.forward(tokens), atol=0, rtol=0)
                t.testing.assert_close(model.forward([7]), eager.forward([7]), atol=0, rtol=0)
                self.assertEqual(owner.profile()['captures'], 4)
        finally:
            model.close(); eager.close()

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'opt-in tiny CUDA probe')
    def test_allocation_limit_closes_partial_capture_set(self):
        t = self.torch
        if not t.cuda.is_available(): self.skipTest('CUDA unavailable')
        model = self.cuda_model()
        graphs = GptOssDecodeGraphs(model, allocation_limit=1)
        with self.assertRaisesRegex(RuntimeError, 'workspace limit'):
            graphs.pre_attention(0, model.embedding[0:1], model.cos[0:1], model.sin[0:1])
        self.assertTrue(graphs.closed)
        self.assertEqual(graphs.pre, {})
        self.assertEqual(graphs.post, {})
        model.close()


if __name__ == '__main__': unittest.main()
