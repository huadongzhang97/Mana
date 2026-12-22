"""CPU-only checks for draft context ownership and independent attention math."""
import copy
import math
import unittest

from mana_engine.adapters.minimax.minimax_dflash import MiniMaxDFlash, LAYER_IDS, _weight_shapes, memory_requirement, validate_config


def exported_config():
    return dict(architectures=['DFlashDraftModel'], model_type='qwen3',
                hidden_size=3072, num_hidden_layers=5, num_attention_heads=32,
                num_key_value_heads=32, head_dim=128, intermediate_size=22016,
                num_target_layers=62, block_size=8, vocab_size=200055,
                rope_theta=5000000.0, max_position_embeddings=196608,
                hidden_act='silu', attention_bias=False, rms_norm_eps=1e-6,
                layer_types=['full_attention']*5,
                dflash_config=dict(target_layer_ids=list(LAYER_IDS), mask_token_id=200054),
                rope_scaling=dict(type='yarn', factor=48.0,
                                  original_max_position_embeddings=4096,
                                  beta_fast=1.0, beta_slow=1.0,
                                  mscale=1.0, mscale_all_dim=1.0))


class DraftConfigurationTests(unittest.TestCase):
    def test_reject_wrong_target_layers_or_rope_even_with_same_shapes(self):
        validate_config(exported_config(), 2048)
        wrong = exported_config()
        wrong['dflash_config']['target_layer_ids'][1] += 1
        with self.assertRaisesRegex(ValueError, 'feature layers'):
            validate_config(wrong, 2048)
        wrong = exported_config()
        wrong['rope_scaling']['mscale_all_dim'] = 0.0
        with self.assertRaisesRegex(ValueError, 'YaRN'):
            validate_config(wrong, 2048)
        with self.assertRaisesRegex(ValueError, '2048'):
            validate_config(exported_config(), 4096)

    def test_actual_checkpoint_weight_budget_excludes_shared_vocabulary(self):
        shapes = _weight_shapes(exported_config())
        self.assertEqual(len(shapes), 58)
        weights = sum(math.prod(s)*2 for s in shapes.values())
        budget = memory_requirement(2048)
        self.assertEqual(weights, budget['weight_bytes'])
        self.assertEqual(budget['cache_bytes'], 160*2**20)
        self.assertNotIn('embed_tokens.weight', shapes)
        self.assertNotIn('lm_head.weight', shapes)


class DraftNumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        cls.torch = load_torch()
        # Do not query CUDA, initialize a GPU context, or run model weights.
        cls.torch.set_num_threads(2)

    def setUp(self):
        t = self.torch
        t.manual_seed(483)
        c = exported_config()
        c.update(hidden_size=8, num_hidden_layers=2, num_attention_heads=2,
                 num_key_value_heads=2, head_dim=4, intermediate_size=12,
                 vocab_size=29, block_size=4, layer_types=['full_attention']*2)
        c['dflash_config'] = dict(target_layer_ids=[1, 4], mask_token_id=28)
        self.config = c
        self.weights = {name: t.randn(shape, dtype=t.float32)*0.2
                        for name, shape in _weight_shapes(c).items()}
        for name in self.weights:
            if name.endswith('norm.weight'):
                self.weights[name] = t.ones_like(self.weights[name])
        self.features = t.randn(6, 16)
        self.embeddings = t.randn(29, 8)
        self.head = t.randn(29, 8)
        self.draft = self.make_draft()

    def make_draft(self):
        draft = MiniMaxDFlash.__new__(MiniMaxDFlash)
        draft._initialize(copy.deepcopy(self.config), 16, self.torch,
                          dict(self.weights), 'cpu')
        draft.bind_target(lambda ids: self.embeddings[ids],
                          lambda x: self.torch.nn.functional.linear(x, self.head))
        return draft

    def reference(self, features, embeddings, position, causal=False):
        """Uncached eager attention recomputes context independently per layer."""
        t, w, c = self.torch, self.weights, self.config
        def norm(x, name):
            return x.float() / (x.float().square().mean(-1, keepdim=True)+c['rms_norm_eps']).sqrt() * w[name]
        def linear(x, name):
            return x @ w[name].T
        # Independently derive YaRN half frequencies for this exported config.
        d = c['head_dim']
        rc = c['rope_scaling']
        cut = d*math.log(rc['original_max_position_embeddings']/(2*math.pi))/(2*math.log(c['rope_theta']))
        low, high = max(0, math.floor(cut)), min(d-1, math.ceil(cut))
        inv = []
        for i in range(d//2):
            mix = min(1.0, max(0.0, (i-low)/(high-low if high != low else .001)))
            inv.append(c['rope_theta']**(-2*i/d)*(1-mix+mix/rc['factor']))
        def rotate(x, start):
            angles = t.arange(start, start+x.shape[0]).float()[:, None]*t.tensor(inv)[None]
            a, b = x[..., :d//2], x[..., d//2:]
            cs, sn = angles.cos()[:, None], angles.sin()[:, None]
            return t.cat((a*cs-b*sn, b*cs+a*sn), dim=-1)
        ctx = norm(linear(features, 'fc.weight'), 'hidden_norm.weight')
        x = embeddings
        for layer in range(c['num_hidden_layers']):
            p = 'layers.%d.' % layer
            a = norm(x, p+'input_layernorm.weight')
            q = rotate(norm(linear(a, p+'self_attn.q_proj.weight').reshape(-1, 2, d), p+'self_attn.q_norm.weight'), position)
            ctxk = norm(linear(ctx, p+'self_attn.k_proj.weight').reshape(-1, 2, d), p+'self_attn.k_norm.weight')
            blockk = norm(linear(a, p+'self_attn.k_proj.weight').reshape(-1, 2, d), p+'self_attn.k_norm.weight')
            k = t.cat((rotate(ctxk, 0), rotate(blockk, position)))
            v = linear(t.cat((ctx, a)), p+'self_attn.v_proj.weight').reshape(-1, 2, d)
            score = t.einsum('qhd,khd->hqk', q, k)/math.sqrt(d)
            if causal:
                mask = t.arange(k.shape[0])[None, :] > (position+t.arange(q.shape[0]))[:, None]
                score.masked_fill_(mask[None], -float('inf'))
            out = t.einsum('hqk,khd->qhd', score.softmax(-1), v).reshape(-1, 8)
            x = x+linear(out, p+'self_attn.o_proj.weight')
            a = norm(x, p+'post_attention_layernorm.weight')
            gate = linear(a, p+'mlp.gate_proj.weight')
            intermediate = gate*gate.sigmoid()*linear(a, p+'mlp.up_proj.weight')
            x = x+linear(intermediate, p+'mlp.down_proj.weight')
        return norm(x, 'norm.weight')

    def test_incremental_context_matches_uncached_bidirectional_reference(self):
        t, draft = self.torch, self.draft
        draft.observe(self.features[:2], 0)
        draft.observe(self.features[2:], 2)
        ids = t.tensor([4, 28, 28, 28])
        actual = draft._draft_hidden(self.embeddings[ids], 6)
        expected = self.reference(self.features, self.embeddings[ids], 6)
        t.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
        causal = self.reference(self.features, self.embeddings[ids], 6, causal=True)
        self.assertGreater((actual-causal).abs().max().item(), 1e-4)
        expected_ids = (expected[1:] @ self.head.T).argmax(-1).tolist()
        self.assertEqual(draft.propose(4, 6, 3), expected_ids)
        self.assertEqual(draft.propose(4, 6, 1), expected_ids[:1])

    def test_rejected_suffix_hidden_and_proposals_do_not_mutate_context(self):
        t, draft = self.torch, self.draft
        draft.observe(self.features, 0)
        draft.truncate(2)
        replacement = -self.features[2:5]
        draft.observe(replacement, 2)
        clean = self.make_draft()
        clean.observe(t.cat((self.features[:2], replacement)), 0)
        before = draft.cache[:, :, :5].clone()
        first = draft.propose(3, 5, 3)
        self.assertEqual(first, clean.propose(3, 5, 3))
        self.assertEqual(first, draft.propose(3, 5, 3))
        self.assertEqual(draft.used_context, 5)
        self.assertTrue(t.equal(before, draft.cache[:, :, :5]))

    def test_context_ownership_and_boundary(self):
        draft = self.draft
        with self.assertRaisesRegex(ValueError, 'append'):
            draft.observe(self.features, 1)
        draft.observe(self.features, 0)
        with self.assertRaisesRegex(ValueError, 'anchor'):
            draft.propose(3, 5, 1)
        with self.assertRaisesRegex(ValueError, 'truncation'):
            draft.truncate(7)
        draft.truncate(0)
        draft.observe(self.features[:1].expand(15, -1), 0)
        self.assertEqual(draft.propose(3, 15, 7), [])
        draft.reset()
        self.assertEqual(draft.used_context, 0)
        with self.assertRaisesRegex(ValueError, 'anchor'):
            draft.propose(3, 0, 1)

    def test_bfloat_norm_rounding_matches_qwen_order(self):
        t, draft = self.torch, self.draft
        x = t.randn(3, 8).to(t.bfloat16)
        name = 'norm.weight'
        draft.weights[name] = t.randn(8).to(t.bfloat16)
        normalized = x.float()*t.rsqrt(x.float().square().mean(-1, keepdim=True)+draft.eps)
        expected = normalized.to(t.bfloat16)*draft.weights[name]
        self.assertTrue(t.equal(draft._norm(x, name), expected))


if __name__ == '__main__':
    unittest.main()
