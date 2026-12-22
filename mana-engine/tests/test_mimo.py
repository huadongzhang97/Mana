"""MiMo semantics without loading a checkpoint or using a GPU."""
import ast
import json
import os
import struct
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from mana_engine.layout import model_path

from mana_engine.adapters.mimo.mimo import MiMoModel, attention_efficient, decode_qkv, dequant_qkv, kv_bytes, prefix_bytes, required_dense_names
from mana_engine.backends.shared.hf_session import HFSession

try:
    from mana_engine.core.weight_runtime import load_torch
    torch = load_torch()
except (ImportError, RuntimeError):
    torch = None


def config():
    return dict(hidden_size=8, intermediate_size=12, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=4, v_head_dim=2,
                swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=4, swa_v_head_dim=2,
                sliding_window=4, hybrid_layer_pattern=[0, 1], moe_layer_freq=[0, 1],
                n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=12,
                n_group=1, topk_group=1, norm_topk_prob=True, routed_scaling_factor=None,
                scoring_func='sigmoid', topk_method='noaux_tc', hidden_act='silu',
                layernorm_epsilon=1e-6, rope_theta=10000000., swa_rope_theta=10000.,
                partial_rotary_factor=.5, max_position_embeddings=64,
                attention_projection_layout='fused_qkv', attention_value_scale=.707,
                add_swa_attention_sink_bias=True, add_full_attention_sink_bias=False,
                vocab_size=31, tie_word_embeddings=False)


class MemoryStore:
    def __init__(self, cfg):
        self.torch, self.device, self.config = torch, torch.device('cpu'), cfg
        self.weights, self.experts, self.acquired = {}, {}, []
        self.retains = 0
        torch.manual_seed(517)
        rand = lambda *shape: (torch.randn(*shape)*.13).bfloat16()
        self.weights['model.embed_tokens.weight'] = rand(cfg['vocab_size'], 8)
        self.weights['model.norm.weight'] = torch.ones(8, dtype=torch.bfloat16)
        self.weights['lm_head.weight'] = rand(cfg['vocab_size'], 8)
        for layer in range(2):
            base = 'model.layers.%d.' % layer
            for norm in ('input_layernorm', 'post_attention_layernorm'):
                self.weights[base+norm+'.weight'] = torch.ones(8, dtype=torch.bfloat16)
            self.weights[base+'self_attn.qkv_proj.weight'] = rand(28, 8)
            self.weights[base+'self_attn.o_proj.weight'] = rand(8, 8)
            if layer:
                self.weights[base+'self_attn.attention_sink_bias'] = torch.tensor([-1., 0., 1., 2.]).bfloat16()
                self.weights[base+'mlp.gate.weight'] = rand(8, 8)
                self.weights[base+'mlp.gate.e_score_correction_bias'] = torch.arange(8).float()*.003
                for expert in range(8):
                    self.experts[layer, expert] = dict(
                        **{'gate_proj.weight': rand(12, 8), 'up_proj.weight': rand(12, 8),
                           'down_proj.weight': rand(8, 12)})
            else:
                for name, shape in [('gate_proj', (12, 8)), ('up_proj', (12, 8)), ('down_proj', (8, 12))]:
                    self.weights[base+'mlp.'+name+'.weight'] = rand(*shape)

    def tensor(self, name):
        return self.weights[name]

    def retain(self):
        self.retains += 1

    def linear(self, x, prefix, weights=None):
        source = self.weights if weights is None else weights
        return torch.nn.functional.linear(x, source[prefix+'.weight'])

    @contextmanager
    def expert(self, layer, expert):
        self.acquired.append((layer, expert))
        yield self.experts[layer, expert]


@unittest.skipIf(torch is None, 'PyTorch is not available')
class MiMoTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.store = MemoryStore(self.cfg)
        self.model = MiMoModel(self.cfg, self.store, context=24)

    def test_dense_manifest_and_kv_budget(self):
        self.assertEqual(set(required_dense_names(self.cfg)), set(self.store.weights))
        self.assertEqual(kv_bytes(self.cfg, 24), (24+3)*2*(4+2)*2)
        self.assertEqual(self.model.kv_bytes(), kv_bytes(self.cfg, 24))
        self.assertEqual(prefix_bytes(self.cfg, 24), 3*2*(4+2)*2)

    def test_partial_rope_leaves_non_rotary_columns_unchanged(self):
        x = torch.arange(40).reshape(2, 5, 4).float().bfloat16()
        p = torch.arange(5)
        out = self.model._rope(x, p, True)
        self.assertTrue(torch.equal(out[..., 2:], x[..., 2:]))
        # Rotary width=2: each pair has base frequency 1.
        expected0 = x[..., 0]*p.float().cos().bfloat16()-x[..., 1]*p.float().sin().bfloat16()
        self.assertTrue(torch.equal(out[..., 0], expected0))

    def test_router_correction_selects_but_does_not_weight(self):
        x = torch.zeros(2, 8, dtype=torch.bfloat16)
        name = 'model.layers.1.mlp.gate.e_score_correction_bias'
        self.store.weights[name] = torch.tensor([10., 9., 0., 0., 0., 0., 0., 0.])
        ids, weights = self.model._route(x, 1)
        self.assertEqual(set(ids[0].tolist()), {0, 1})
        self.assertTrue(torch.equal(weights, torch.full((2, 2), .5)))
        self.assertEqual(weights.dtype, torch.float32)

    def test_group_routing_masks_out_unselected_groups(self):
        self.cfg.update(n_group=2, topk_group=1)
        self.store.weights['model.layers.1.mlp.gate.e_score_correction_bias'] = torch.tensor([8., 7., 0., 0., 9., 1., 0., 0.])
        ids, _ = self.model._route(torch.zeros(1, 8, dtype=torch.bfloat16), 1)
        self.assertEqual(set(ids[0].tolist()), {0, 1})

    def test_moe_accumulates_original_expert_major_fp32_equation(self):
        x = torch.randn(5, 8).bfloat16()
        selected, weights = self.model._route(x, 1)
        expected = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(8):
            rows, ranks = torch.where(selected == expert)
            if rows.numel():
                ew = self.store.experts[1, expert]
                gate = torch.nn.functional.linear(x[rows], ew['gate_proj.weight'])
                up = torch.nn.functional.linear(x[rows], ew['up_proj.weight'])
                y = torch.nn.functional.linear(torch.nn.functional.silu(gate)*up, ew['down_proj.weight'])
                expected.index_add_(0, rows, y*weights[rows, ranks, None])
        self.assertTrue(torch.equal(self.model._moe(x, 1), expected.bfloat16()))
        self.assertEqual(self.store.acquired, sorted(set(self.store.acquired)))

    def test_chunked_and_single_token_forward_preserve_context(self):
        ids = [2, 8, 5, 7, 3, 9, 6, 1, 4]
        whole = self.model.forward(ids, all_logits=True)
        self.assertEqual(whole.shape, (len(ids), 31))
        self.assertEqual(self.model.position, len(ids))
        self.assertEqual(self.model.keys[1].shape[1], 3)
        self.assertEqual(self.model.keys[0].shape[1], 24)
        self.model.reset()
        chunked = torch.cat([self.model.forward(ids[:2], True), self.model.forward(ids[2:6], True),
                             self.model.forward(ids[6:], True)])
        torch.testing.assert_close(chunked, whole, atol=.012, rtol=.02)
        self.model.reset()
        single = torch.stack([self.model.forward([i]) for i in ids])
        torch.testing.assert_close(single, whole, atol=.012, rtol=.02)

    def test_attention_sink_reduces_output_mass_and_window_excludes_old_tokens(self):
        # With zero QK the four heads have probabilities set only by their sink.
        self.store.weights['model.layers.1.self_attn.qkv_proj.weight'].zero_()
        w = self.store.weights['model.layers.1.self_attn.qkv_proj.weight']
        w[24:, :4] = torch.eye(4).bfloat16()
        self.store.weights['model.layers.1.self_attn.o_proj.weight'] = torch.eye(8).bfloat16()
        x = torch.ones(7, 8, dtype=torch.bfloat16)
        positions = torch.arange(7)
        out = self.model._attention(x, 1, positions)
        for pos in range(7):
            n = min(pos+1, 4)
            values = []
            for bias in (-1., 0., 1., 2.):
                logits = torch.tensor([0.]*n+[bias], dtype=torch.bfloat16)
                p = (logits-logits.max()).float().softmax(-1).bfloat16()[:-1]
                value = (p.float().sum() * torch.tensor(.707).bfloat16().float()).bfloat16()
                values.extend([value, value])
            torch.testing.assert_close(out[pos], torch.stack(values), atol=.004, rtol=0)

    def test_context_input_and_reset(self):
        with self.assertRaises(ValueError):
            self.model.forward([])
        with self.assertRaises(ValueError):
            self.model.forward([[1], [2]])
        with self.assertRaises(ValueError):
            self.model.forward([1]*25)
        a = self.model.forward([1, 2, 3])
        self.model.reset()
        b = self.model.forward([[1, 2, 3]])
        self.assertTrue(torch.equal(a, b))
        self.model.close()
        self.assertEqual(self.model.position, 0)
        self.assertTrue(all(k is None for k in self.model.keys))

    def test_qkv_dequant_restarts_scale_blocks_and_deinterleaves_both_types(self):
        cfg = dict(self.cfg, hidden_size=8, num_attention_heads=8, num_key_value_heads=4,
                   head_dim=6, v_head_dim=4, swa_num_attention_heads=8,
                   swa_num_key_value_heads=8, swa_head_dim=6, swa_v_head_dim=4)
        for layer, sizes in [(0, (12, 6, 4)), (1, (12, 12, 8))]:
            rows = sum(sizes)
            weight = torch.arange(4*rows).float()[:, None].expand(-1, 8).contiguous()
            scale = torch.tensor([1., 2., 4., 8.]).reshape(4, 1)
            calls = []
            def dequant(w, s):
                calls.append((tuple(w.shape), tuple(s.shape)))
                return (w*s[0, 0]).bfloat16()
            got = dequant_qkv(cfg, layer, weight, scale, dequant)
            chunks = [(weight[i*rows:(i+1)*rows]*scale[i, 0]).bfloat16() for i in range(4)]
            expected = torch.cat([c[:sizes[0]] for c in chunks]+
                                 [c[sizes[0]:sizes[0]+sizes[1]] for c in chunks]+
                                 [c[-sizes[2]:] for c in chunks])
            self.assertTrue(torch.equal(got, expected))
            self.assertEqual(calls, [((rows, 8), (1, 1))]*4)
            with self.assertRaises(ValueError):
                dequant_qkv(cfg, layer, weight, scale[:3], dequant)
        with self.assertRaises(ValueError):
            decode_qkv(self.store, 'model.layers.0.bad.weight', weight, scale)

    def test_real_qkv_geometry_has_independent_non_aligned_fp8_grids(self):
        cfg = dict(self.cfg, hidden_size=8, num_attention_heads=64, num_key_value_heads=4,
                   head_dim=192, v_head_dim=128, swa_num_attention_heads=64,
                   swa_num_key_value_heads=8, swa_head_dim=192, swa_v_head_dim=128)
        for layer, sizes in [(0, (3072, 192, 128)), (1, (3072, 384, 256))]:
            per_shard = sum(sizes)
            blocks = (per_shard+127)//128
            weight = torch.ones(4*per_shard, 8)
            scales = torch.arange(1, 4*blocks+1).float()[:, None]
            def decode(w, s):
                return (w*s.repeat_interleave(128, 0)[:w.shape[0]]).bfloat16()
            got = dequant_qkv(cfg, layer, weight, scales, decode)
            expected = []
            for kind in range(3):
                start = sum(sizes[:kind])
                for shard in range(4):
                    for row in range(start, start+sizes[kind]):
                        expected.append(float(1+shard*blocks+row//128))
            self.assertTrue(torch.equal(got[:, 0], torch.tensor(expected).bfloat16()))

    def test_local_checkpoint_headers_match_tp4_manifest(self):
        root = model_path('MiMo-V2.6-Flash-RL-Safetensors-MXFP4-FP8')
        if root is None or not (root/'config.json').exists():
            self.skipTest('optional original local checkpoint is not installed')
        cfg = json.loads((root/'config.json').read_text())
        with (root/'model_pp0_ep0_shard0.safetensors').open('rb') as stream:
            length, = struct.unpack('<Q', stream.read(8))
            header = json.loads(stream.read(length))
        for layer, swa in enumerate(cfg['hybrid_layer_pattern']):
            name = 'model.layers.%d.self_attn.qkv_proj.weight' % layer
            self.assertEqual(header[name]['dtype'], 'F8_E4M3')
            self.assertEqual(header[name]['shape'], [14848 if swa else 13568, 4096])
            self.assertEqual(header[name+'_scale_inv']['shape'], [116 if swa else 108, 32])
        self.assertTrue(all(name in header for name in required_dense_names(cfg)))

    def test_attention_matches_official_eager_reference(self):
        root = model_path('MiMo-V2.6-Flash-RL-Safetensors-MXFP4-FP8')
        if root is None:
            self.skipTest('optional original local checkpoint is not installed')
        path = root/'modeling_mimo_v2.py'
        if not path.exists():
            self.skipTest('optional original local reference is not installed')
        # Import only the inspected pure attention function; importing the whole
        # remote module would also construct unrelated multimodal dependencies.
        source = ast.parse(path.read_text(encoding='utf-8'))
        node = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'eager_attention_forward')
        node2 = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'repeat_kv')
        scope = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, Optional=__import__('typing').Optional)
        exec(compile(ast.Module(body=[node2, node], type_ignores=[]), str(path), 'exec'), scope)
        x = torch.randn(7, 8).bfloat16()
        positions = torch.arange(7)
        for layer in (0, 1):
            p = 'model.layers.%d.self_attn.' % layer
            q, k, v = self.store.linear(x, p+'qkv_proj').split((16, 8, 4), -1)
            q = self.model._rope(q.reshape(7, 4, 4).transpose(0, 1), positions, bool(layer))
            k = self.model._rope(k.reshape(7, 2, 4).transpose(0, 1), positions, bool(layer))
            v = v.reshape(7, 2, 2).transpose(0, 1)*.707
            allowed = positions[None, :] <= positions[:, None]
            if layer:
                allowed &= positions[None, :] > positions[:, None]-4
            mask = torch.zeros(7, 7, dtype=torch.bfloat16).masked_fill(~allowed, torch.finfo(torch.bfloat16).min)
            bias = self.store.tensor(p+'attention_sink_bias') if layer else None
            module = SimpleNamespace(num_key_value_groups=2, attention_sink_bias=bias, training=False)
            expected, _ = scope['eager_attention_forward'](module, q[None], k[None], v[None],
                                                          mask[None, None], .5, sinks=bias)
            expected = self.store.linear(expected.reshape(7, 8), p+'o_proj')
            got = self.model._attention(x, layer, positions)
            self.assertTrue(torch.equal(got, expected))

    def test_tiled_grouped_attention_matches_unreplicated_reference(self):
        x = torch.randn(9, 8).bfloat16()
        positions = torch.arange(9)
        for layer in (0, 1):
            self.model.reset()
            self.model.attention_query_tile = 32
            expected = self.model._attention(x, layer, positions)
            self.model.reset()
            self.model.attention_query_tile = 2
            got = self.model._attention(x, layer, positions)
            self.assertTrue(torch.equal(got, expected))

    def test_forward_failure_discards_modified_sliding_history(self):
        self.model.forward([1, 2, 3])
        original = self.store.expert
        @contextmanager
        def failing(*args):
            raise OSError('simulated expert read failure')
            yield
        self.store.expert = failing
        with self.assertRaisesRegex(OSError, 'expert read failure'):
            self.model.forward([4])
        self.assertEqual(self.model.position, 0)
        self.assertIsNone(self.model.keys[1])
        self.store.expert = original
        result = self.model.forward([5, 6])
        self.model.reset()
        self.assertTrue(torch.equal(result, self.model.forward([5, 6])))

    def test_prefix_checkpoint_restores_swa_after_window_has_been_overwritten(self):
        prefix, branch = [1, 2, 3, 4, 5, 6, 7], [15, 16]
        self.model.forward(prefix)
        full_storage = self.model.keys[0].data_ptr()
        snapshot = self.model.save_prefix()
        self.assertIsNone(snapshot.keys[0])
        self.assertIsNone(snapshot.values[0])
        self.assertNotEqual(snapshot.keys[1].data_ptr(), self.model.keys[1].data_ptr())
        size = sum(v.numel()*v.element_size() for v in snapshot.keys+snapshot.values if v is not None)
        self.assertEqual(size, prefix_bytes(self.cfg, 24))
        saved_key = snapshot.keys[1].clone()
        self.model.forward([8, 9, 10, 11, 12])
        self.assertFalse(torch.equal(self.model.keys[1], saved_key))
        self.model.restore_prefix(snapshot)
        self.assertEqual(self.model.position, len(prefix))
        self.assertEqual(self.model.keys[0].data_ptr(), full_storage)
        self.assertIsNone(self.model.last_hidden)
        result = self.model.forward(branch)
        self.assertTrue(torch.equal(snapshot.keys[1], saved_key))
        other = MiMoModel(self.cfg, MemoryStore(self.cfg), context=24)
        other.forward(prefix)
        self.assertTrue(torch.equal(result, other.forward(branch)))
        self.model.restore_prefix(snapshot)
        self.assertTrue(torch.equal(self.model.forward(branch), result))

    def test_prefix_checkpoints_reject_foreign_and_stale_snapshots(self):
        self.model.forward([1, 2, 3])
        first = self.model.save_prefix()
        other = MiMoModel(self.cfg, MemoryStore(self.cfg), context=24)
        other.forward([1, 2, 3])
        with self.assertRaises(ValueError):
            other.restore_prefix(first)
        latest = self.model.save_prefix()
        with self.assertRaises(ValueError):
            self.model.restore_prefix(first)
        self.model.reset()
        with self.assertRaises(ValueError):
            self.model.restore_prefix(latest)

    def test_prefix_replacement_and_restore_reuse_existing_pools(self):
        self.model.forward([1, 2])
        old = self.model.save_prefix()
        pool = old.keys[1].data_ptr()
        self.model.forward([3, 4, 5, 6, 7])
        latest = self.model.save_prefix()
        self.assertEqual(latest.keys[1].data_ptr(), pool)
        self.model.forward([8, 9, 10, 11])
        live = self.model.keys[1].data_ptr()
        self.model.restore_prefix(latest)
        self.assertEqual(self.model.keys[1].data_ptr(), live)
        with self.assertRaises(ValueError):
            self.model.restore_prefix(old)
        self.model.reset()
        self.model.forward([1, 2, 3])
        self.assertEqual(self.model.save_prefix().keys[1].data_ptr(), pool)

    def test_session_uses_real_mimo_checkpoint_without_future_token_leakage(self):
        prefix, suffix = [1, 2, 3, 4, 5, 6, 7], [15, 16]
        session = HFSession(self.model, self.store, checkpoint_prefix=True)
        original, _ = session.prefill(prefix, chunk=3)
        session.forward([8, 9, 10, 11, 12])
        calls = self.store.retains
        restored, reused = session.prefill(prefix, chunk=3)
        self.assertEqual(reused, len(prefix))
        self.assertEqual(self.store.retains, calls)
        self.assertTrue(torch.equal(original, restored))
        session.forward([13, 14, 17, 18, 19])
        result, reused = session.prefill(prefix+suffix, chunk=3)
        self.assertEqual(reused, len(prefix))
        self.assertEqual(session.consumed, prefix+suffix)
        other_store = MemoryStore(self.cfg)
        other = HFSession(MiMoModel(self.cfg, other_store, context=24), other_store)
        other.prefill(prefix, chunk=3)
        expected, _ = other.prefill(prefix+suffix, chunk=3)
        self.assertTrue(torch.equal(result, expected))

    def test_efficient_asymmetric_head_geometry_and_sink_equation(self):
        torch.manual_seed(113)
        q, k = torch.randn(64, 5, 192)*.2, torch.randn(4, 9, 192)*.2
        v = torch.randn(4, 9, 128)
        sinks = torch.linspace(-4, 4, 64)
        observed = []
        def kernel(query, key, value, bias, compute_lse, dropout, causal, scale):
            observed.append((key.stride(1), value.stride(1), bias.stride(0), bias.stride(1),
                             bias.stride(-2), compute_lse, dropout, causal))
            logits = torch.matmul(query.float(), key.float().transpose(-2, -1))*scale+bias.float()
            result = torch.matmul(logits.softmax(-1), value.float()).to(query.dtype)
            return result, logits.logsumexp(-1), None, None
        for window in (0, 4):
            for sink in (None, sinks):
                with mock.patch.object(torch.ops.aten, '_scaled_dot_product_efficient_attention', kernel):
                    got = attention_efficient(q, k, v, sink, 11, 7, window, torch)
                logits = torch.matmul(q, k.repeat_interleave(16, 0).transpose(-2, -1))*(192**-.5)
                qp, kp = torch.arange(11, 16), torch.arange(7, 16)
                valid = kp[None] <= qp[:, None]
                if window:
                    valid &= kp[None] > qp[:, None]-window
                logits.masked_fill_(~valid, -float('inf'))
                if sink is not None:
                    logits = torch.cat((logits, sinks[:, None, None].expand(-1, 5, -1)), -1)
                probability = logits.softmax(-1)[..., :9]
                expected = torch.matmul(probability, v.repeat_interleave(16, 0)).transpose(0, 1).reshape(5, -1)
                torch.testing.assert_close(got, expected, atol=5e-7, rtol=5e-6)
                self.assertEqual(observed[-1], (0, 0, 0, 0, 16, sink is not None, 0., False))

    def test_attention_backend_validation_and_auto_cpu_reference(self):
        automatic = MiMoModel(self.cfg, self.store, context=24, attention_backend='auto')
        self.assertEqual(automatic.attention_backend, 'eager')
        with self.assertRaisesRegex(ValueError, 'requires CUDA'):
            MiMoModel(self.cfg, self.store, context=24, attention_backend='efficient')
        with self.assertRaisesRegex(ValueError, 'backend'):
            MiMoModel(self.cfg, self.store, context=24, attention_backend='invalid')
        self.assertEqual(self.model.attention_backend, 'eager')

    def test_auto_fallback_records_backend_unavailability(self):
        expected = self.model.forward([1, 2, 3])
        self.model.reset()
        self.model.attention_backend = 'efficient'
        self.model.requested_attention_backend = 'auto'
        with mock.patch('mana_engine.adapters.mimo.mimo.attention_efficient', side_effect=RuntimeError('no available kernel')):
            got = self.model.forward([1, 2, 3])
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(self.model.attention_backend, 'eager')
        self.assertEqual(self.model.attention_fallback_reason, 'no available kernel')

    def test_efficient_explicit_and_unrelated_errors_do_not_fall_back(self):
        for requested, message in [('efficient', 'no available kernel'), ('auto', 'CUDA out of memory')]:
            self.model.attention_backend = 'efficient'
            self.model.requested_attention_backend = requested
            with mock.patch('mana_engine.adapters.mimo.mimo.attention_efficient', side_effect=RuntimeError(message)):
                with self.assertRaisesRegex(RuntimeError, message):
                    self.model.forward([1, 2])
            self.assertEqual(self.model.position, 0)
            self.assertIsNone(self.model.attention_fallback_reason)

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_MIMO_CUDA') == '1', 'opt-in CUDA geometry check')
    def test_cuda_efficient_actual_head_dimensions_against_fp32_reference(self):
        self.assertTrue(torch.cuda.is_available())
        torch.manual_seed(991)
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        with torch.inference_mode():
            for kv_heads, key_count, window, with_sink in ((4, 67, 0, False), (8, 135, 128, True)):
                count, heads, dim, vdim = 7, 64, 192, 128
                q = torch.randn(heads, count, dim, device='cuda', dtype=torch.bfloat16)*.2
                k = torch.randn(kv_heads, key_count, dim, device='cuda', dtype=torch.bfloat16)*.2
                v = torch.randn(kv_heads, key_count, vdim, device='cuda', dtype=torch.bfloat16)*.707
                sinks = torch.randn(heads, device='cuda', dtype=torch.bfloat16) if with_sink else None
                qpos = key_count-count
                got = attention_efficient(q, k, v, sinks, qpos, 0, window, torch)
                # Independent FP32 grouped reference avoids allocating repeated
                # KV heads, even in this small validation case.
                groups = heads//kv_heads
                scores = torch.einsum('hgtd,hsd->hgts', q.float().reshape(kv_heads, groups, count, dim), k.float())*(dim**-.5)
                qp = torch.arange(qpos, key_count, device='cuda')
                kp = torch.arange(key_count, device='cuda')
                visible = kp[None] <= qp[:, None]
                if window:
                    visible &= kp[None] > qp[:, None]-window
                scores.masked_fill_(~visible[None, None], -float('inf'))
                if with_sink:
                    bias = sinks.float().reshape(kv_heads, groups, 1, 1).expand(-1, -1, count, -1)
                    scores = torch.cat((scores, bias), -1)
                probability = scores.softmax(-1)[..., :key_count]
                expected = torch.einsum('hgts,hsd->hgtd', probability, v.float()).permute(2, 0, 1, 3).reshape(count, heads*vdim)
                self.assertTrue(torch.isfinite(got).all().item())
                torch.testing.assert_close(got.float(), expected, atol=.004, rtol=.03)
            torch.cuda.synchronize()
        self.assertLess(torch.cuda.max_memory_allocated()-baseline, 32*2**20)


if __name__ == '__main__':
    unittest.main()
