"""MiMo segmented decode keeps dynamic SWA/full KV and prefix state outside."""
import os
import unittest
from unittest.mock import patch

from mana_engine.backends.shared.hf_decode_graph import mimo_pre_attention, mimo_post_attention
from mana_engine.adapters.mimo.mimo import MiMoModel, _attention_geometry
from tests.test_mimo import MemoryStore, config, torch


def fixture(layout='fused_qkv', device='cpu', fused=False, context=24):
    cfg = config()
    cfg['max_position_embeddings']=max(cfg['max_position_embeddings'],context)
    # Distinct full/SWA head geometries and partial rotary widths, while both
    # QKV projections still have 28 output rows for the small store fixture.
    cfg.update(swa_num_attention_heads=2, swa_num_key_value_heads=1,
               swa_head_dim=8, swa_v_head_dim=4)
    store = MemoryStore(cfg)
    store.weights['model.layers.1.self_attn.attention_sink_bias'] = (
        store.weights['model.layers.1.self_attn.attention_sink_bias'][:2].contiguous())
    if layout == 'split':
        for layer in range(cfg['num_hidden_layers']):
            _, heads, kv_heads, dim, vdim = _attention_geometry(cfg, layer)
            prefix = 'model.layers.%d.self_attn.' % layer
            matrix = store.weights.pop(prefix+'qkv_proj.weight')
            pieces = matrix.split((heads*dim, kv_heads*dim, kv_heads*vdim), dim=0)
            for name, value in zip(('q', 'k', 'v'), pieces):
                store.weights[prefix+name+'_proj.weight'] = value.contiguous()
        cfg['attention_projection_layout'] = layout
    store.device = torch.device(device)
    if store.device.type == 'cuda':
        store.weights = {name: value.to(store.device) for name, value in store.weights.items()}
        store.experts = {key: {name: value.to(store.device) for name, value in values.items()}
                         for key, values in store.experts.items()}
        if fused:
            from mana_engine.backends.shared.hf_quant import HFKernels
            store.kernels = HFKernels(torch)
    store.fused_decode_ops = fused
    store.optimized_decode = True
    return MiMoModel(cfg, store, context=context, attention_backend='eager')


class MiMoDecodeGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_pure_segments_preserve_qkv_scale_route_and_dense_mlp(self):
        for layout in ('fused_qkv', 'split'):
            with self.subTest(layout=layout):
                model, reference = fixture(layout), fixture(layout)
                for position in range(7):
                    positions = torch.tensor([position])
                    x = torch.randn(1, 8).bfloat16()
                    model.position = reference.position = position
                    for layer in range(2):
                        base = 'model.layers.%d.' % layer
                        swa = model.config['hybrid_layer_pattern'][layer] == 1
                        phases = model._rope_phase(positions, swa, x.dtype)
                        qkv = mimo_pre_attention(model, layer, x, *phases)
                        normal = reference._norm(x, reference.store.tensor(base+'input_layernorm.weight'))
                        expected_attn = reference._attention(normal, layer, positions)
                        raw_attn = model._attention(x, layer, positions, projected_qkv=qkv, project_output=False)
                        actual = mimo_post_attention(model, layer, x, raw_attn)
                        expected_x = x+expected_attn
                        expected_h = reference._norm(expected_x, reference.store.tensor(base+'post_attention_layernorm.weight'))
                        if layer == 1:
                            expected_route = reference._route(expected_h, layer)
                            for a, b in zip(actual, (expected_x, expected_h, *expected_route)):
                                torch.testing.assert_close(a, b, rtol=0, atol=0)
                        else:
                            expected_x = expected_x+reference._mlp(expected_h, base+'mlp.')
                            torch.testing.assert_close(actual[0], expected_x, rtol=0, atol=0)
                            self.assertEqual(actual[1:], (None, None, None))
                        length = min(position+1, 3) if swa else position+1
                        torch.testing.assert_close(model.keys[layer][:, :length],
                                                   reference.keys[layer][:, :length], rtol=0, atol=0)
                        torch.testing.assert_close(model.values[layer][:, :length],
                                                   reference.values[layer][:, :length], rtol=0, atol=0)

    def test_precomputed_route_skips_router_without_changing_expert_result(self):
        model = fixture()
        x = torch.randn(1, 8).bfloat16()
        route = model._route(x, 1)
        expected = model._moe(x, 1)
        with patch.object(model, '_route', side_effect=AssertionError('router duplicated')):
            actual = model._moe(x, 1, precomputed_route=route)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'opt-in tiny CUDA probe')
    def test_cuda_full_decode_window_rollover_and_prefix_restore_are_exact(self):
        if not torch.cuda.is_available(): self.skipTest('CUDA unavailable')
        for layout in ('fused_qkv', 'split'):
            for fused in (False, True):
                with self.subTest(layout=layout, fused=fused):
                    model, eager = fixture(layout, 'cuda:0', fused), fixture(layout, 'cuda:0', fused)
                    model.decode_graphs = True
                    try:
                        for tokens in ([2, 8], [5], [7], [3], [9]):
                            torch.testing.assert_close(model.forward(tokens), eager.forward(tokens), rtol=0, atol=0)
                            for layer, swa in enumerate(model.config['hybrid_layer_pattern']):
                                length = min(model.position, 3) if swa else model.position
                                torch.testing.assert_close(model.keys[layer][:, :length], eager.keys[layer][:, :length], rtol=0, atol=0)
                                torch.testing.assert_close(model.values[layer][:, :length], eager.values[layer][:, :length], rtol=0, atol=0)
                        owner = model._decode_graphs[fused]
                        self.assertEqual(owner.profile()['captures'], 4)
                        snapshot, eager_snapshot = model.save_prefix(), eager.save_prefix()
                        for tokens in ([6], [1], [4]):
                            torch.testing.assert_close(model.forward(tokens), eager.forward(tokens), rtol=0, atol=0)
                        model.restore_prefix(snapshot); eager.restore_prefix(eager_snapshot)
                        for tokens in ([4], [7]):
                            torch.testing.assert_close(model.forward(tokens), eager.forward(tokens), rtol=0, atol=0)
                        model.reset(); eager.reset()
                        for tokens in ([9, 4, 1], [2]):
                            torch.testing.assert_close(model.forward(tokens), eager.forward(tokens), rtol=0, atol=0)
                        self.assertEqual(owner.profile()['captures'], 4)
                    finally:
                        model.close(); eager.close()


if __name__ == '__main__': unittest.main()
