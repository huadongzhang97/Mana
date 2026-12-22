"""GLM stateless graphs preserve attention state and prefix restoration."""
import os
import unittest
from mana_engine.backends.shared import hf_glm_decode_graph as graphs_module
from mana_engine.adapters.glm import glm_flash as model_module
from tests.test_glm_flash import torch, tiny_fixture


class GlmDecodeGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_pure_segments_never_touch_position_or_attention_state(self):
        c, store = tiny_fixture(torch.bfloat16, hc_mult=4)
        model = model_module.GlmFlashModel(c, store, context=24)
        model.position = 9
        for state in model.states.values():
            for value in state.values():
                value.fill_(float('nan'))
        streams = torch.randn(1, 4, 8).bfloat16()
        for layer in range(4):
            normalized, post, comb = graphs_module.glm_pre_attention(model, layer, streams)
            outputs = graphs_module.glm_post_attention(model, layer, streams, normalized, post, comb)
            self.assertEqual(len(outputs), 4 if layer == 0 else 6)
            if layer:
                expected = model._router(outputs[1], 'model.language_model.layers.%d.mlp' % layer)
                for actual, wanted in zip(outputs[4:], expected):
                    torch.testing.assert_close(actual, wanted, atol=0, rtol=0)
            streams = graphs_module.glm_post_ffn(model, *outputs[:4])
        self.assertEqual(model.position, 9)
        self.assertEqual(store.leases, [])
        for state in model.states.values():
            for value in state.values():
                self.assertTrue(value.isnan().all().item())
        model.close()

    def cuda_model(self, graph=False, fused=False):
        from mana_engine.backends.shared.hf_quant import HFKernels
        c, store = tiny_fixture(torch.bfloat16, hc_mult=4)
        c['hc_sinkhorn_iters'] = 20
        store.weights = {name: weight.cuda() for name, weight in store.weights.items()}
        store.device = torch.device('cuda')
        store.kernels = HFKernels(torch)
        store.optimized_decode = True
        store.fused_decode_ops = fused
        model = model_module.GlmFlashModel(c, store, context=24)
        model.decode_graphs = graph
        return model

    def same_states(self, actual, expected):
        self.assertEqual(actual.position, expected.position)
        pos = actual.position
        for layer, state in actual.states.items():
            other = expected.states[layer]
            if actual.layers[layer] == 'linear_attention':
                for name in ('conv', 'recurrent'):
                    torch.testing.assert_close(state[name], other[name], atol=0, rtol=0)
            else:
                for name, rows in (('latent', pos), ('pooled', pos // actual.pool_size),
                                   ('keys', pos % actual.pool_size), ('gates', pos % actual.pool_size)):
                    torch.testing.assert_close(state[name][:rows], other[name][:rows], atol=0, rtol=0)

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'opt-in CUDA test')
    def test_full_graph_logits_states_prefix_restore_and_reset_match(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        for fused in (False, True):
            graph, eager = self.cuda_model(True, fused), self.cuda_model(False, fused)
            try:
                for ids in ([1, 7, 4], [2], [9], [11]):
                    torch.testing.assert_close(graph.forward(ids), eager.forward(ids), atol=0, rtol=0)
                    self.same_states(graph, eager)
                self.assertEqual(graph.decode_graph_stats()['capture_count'], 12)
                self.assertEqual(graph.decode_graph_stats()['replay_count'], 36)
                checkpoints = [model.save_prefix() for model in (graph, eager)]
                for ids in ([3], [5]):
                    torch.testing.assert_close(graph.forward(ids), eager.forward(ids), atol=0, rtol=0)
                for model, checkpoint in zip((graph, eager), checkpoints):
                    model.restore_prefix(checkpoint)
                torch.testing.assert_close(graph.forward([6]), eager.forward([6]), atol=0, rtol=0)
                self.same_states(graph, eager)
                for model in (graph, eager):
                    model.reset()
                for ids in ([8, 2, 3], [5]):
                    torch.testing.assert_close(graph.forward(ids), eager.forward(ids), atol=0, rtol=0)
                    self.same_states(graph, eager)
                self.assertEqual(graph.decode_graph_stats()['capture_count'], 12)
                self.assertLessEqual(graph.decode_graph_stats()['allocated_increment_bytes'], 256*2**20)
                self.assertEqual(graph.store.leases, eager.store.leases)
            finally:
                graph.close()
                eager.close()
                graph.close()

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'opt-in CUDA test')
    def test_stateful_kda_capture_prefix_restore_and_reset(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        graph, eager = self.cuda_model(True, True), self.cuda_model(True, True)
        graph.stateful_decode_graphs = True
        try:
            for ids in ([1, 7, 4], [2], [9], [11]):
                torch.testing.assert_close(graph.forward(ids), eager.forward(ids), atol=0, rtol=0)
                self.same_states(graph, eager)
            checkpoints = [m.save_prefix() for m in (graph, eager)]
            for ids in ([3], [5]):
                torch.testing.assert_close(graph.forward(ids), eager.forward(ids), atol=0, rtol=0)
            for m, checkpoint in zip((graph, eager), checkpoints):
                m.restore_prefix(checkpoint)
            torch.testing.assert_close(graph.forward([6]), eager.forward([6]), atol=0, rtol=0)
            self.same_states(graph, eager)
            for m in (graph, eager):
                m.reset()
            for ids in ([8, 2], [3]):
                torch.testing.assert_close(graph.forward(ids), eager.forward(ids), atol=0, rtol=0)
                self.same_states(graph, eager)
        finally:
            graph.close()
            eager.close()

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'opt-in CUDA test')
    def test_graph_allocation_failure_closes_all_three_segment_sets(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        model = self.cuda_model()
        owner = graphs_module.GlmDecodeGraphs(model, allocation_limit=1)
        try:
            x = torch.randn(1, 4, 8, device='cuda').bfloat16()
            with self.assertRaisesRegex(RuntimeError, 'workspace limit'):
                owner.pre_attention(0, x)
            self.assertTrue(owner.closed)
            self.assertEqual(owner.pre, {})
            self.assertEqual(owner.post, {})
            self.assertEqual(owner.after, {})
        finally:
            owner.close()
            model.close()


if __name__ == '__main__':
    unittest.main()
