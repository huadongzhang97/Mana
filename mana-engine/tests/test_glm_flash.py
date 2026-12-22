"""Small CPU-only GLM adapter tests; no checkpoint or GPU is required."""
from contextlib import contextmanager
import copy
import unittest

from mana_engine.adapters.glm.glm_flash import GlmFlashModel, PREFIX, kv_bytes, prefix_bytes, recurrent_kda, required_dense_names, workspace_bytes
from mana_engine.core.weight_runtime import load_torch


torch = load_torch()


class TinyStore:
    def __init__(self, weights):
        self.torch, self.device, self.weights = torch, torch.device("cpu"), weights
        self.leases, self.active, self.maximum_active = [], 0, 0

    def tensor(self, name):
        return self.weights[name]

    def linear(self, x, prefix, weights=None):
        weight = (self.weights if weights is None else weights)[prefix + ".weight"]
        return torch.nn.functional.linear(x.to(weight.dtype), weight)

    @contextmanager
    def expert(self, layer, expert):
        self.leases.append((layer, expert))
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        p = f"{PREFIX}.layers.{layer}.mlp.experts.{expert}."
        try:
            yield {name[len(p):]: value for name, value in self.weights.items() if name.startswith(p)}
        finally:
            self.active -= 1


def tiny_fixture(dtype=None, hc_mult=2):
    dtype = dtype or torch.float32
    c = dict(model_type="glm5_next_text", hidden_size=8, vocab_size=13, num_hidden_layers=4,
        max_position_embeddings=32, mhc=True, hc_mult=hc_mult, hc_eps=1e-6, hc_sinkhorn_iters=3,
        rms_norm_eps=1e-5, hidden_act="silu", swiglu_limit=1.1,
        linear_attn_config=dict(num_heads=2, head_dim=4, short_conv_kernel_size=3, gate_lower_bound=-5.),
        linear_num_heads=2, linear_head_dim=4, linear_conv_kernel_dim=3, linear_lower_bound=-5.,
        layer_types=["linear_attention", "deepseek_sparse_attention", "linear_attention", "deepseek_sparse_attention"],
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"], indexer_types=["full"]*4,
        intermediate_size=12, moe_intermediate_size=6, n_shared_experts=1, n_routed_experts=3,
        num_local_experts=3, num_experts_per_tok=2, n_group=1, topk_group=1, norm_topk_prob=True,
        scoring_func="sigmoid", topk_method="noaux_tc", routed_scaling_factor=2.5,
        num_attention_heads=2, num_key_value_heads=2, q_lora_rank=6, kv_lora_rank=6,
        qk_nope_head_dim=4, qk_rope_head_dim=0, v_head_dim=4, mla_use_nope=True,
        attention_bias=False, attention_dropout=0., _attn_implementation="eager",
        index_kpool=2, index_kpool_compress=True, index_kpool_always_select_tail=True,
        index_topk=4, index_head_dim=4, index_n_heads=2)
    generator = torch.Generator().manual_seed(753)
    weights = {}

    def add(name, shape, scale=.2, offset=0., force_float=False):
        weights[name] = (torch.randn(shape, generator=generator) * scale + offset).to(torch.float32 if force_float else dtype)

    add(f"{PREFIX}.embed_tokens.weight", (13, 8))
    add(f"{PREFIX}.norm.weight", (8,), .05, 1.)
    add("lm_head.weight", (13, 8))
    for layer, kind in enumerate(c["layer_types"]):
        p = f"{PREFIX}.layers.{layer}"
        for n in ("input_layernorm", "post_attention_layernorm"):
            add(f"{p}.{n}.weight", (8,), .05, 1.)
        for site in ("attn", "ffn"):
            add(f"{p}.hc_{site}_fn", (2*hc_mult+hc_mult*hc_mult, 8*hc_mult), .08)
            add(f"{p}.hc_{site}_base", (2*hc_mult+hc_mult*hc_mult,), .08, force_float=True)
            add(f"{p}.hc_{site}_scale", (3,), .01, .1, force_float=True)
        a = p + ".self_attn"
        if kind == "linear_attention":
            shapes = {"q_proj": (8, 8), "k_proj": (8, 8), "v_proj": (8, 8), "o_proj": (8, 8),
                "b_proj": (2, 8), "f_a_proj": (4, 8), "f_b_proj": (8, 4), "g_a_proj": (4, 8), "g_b_proj": (8, 4),
                "q_conv1d": (8, 1, 3), "k_conv1d": (8, 1, 3), "v_conv1d": (8, 1, 3)}
            for name, shape in shapes.items():
                add(f"{a}.{name}.weight", shape)
            add(a + ".A_log", (2,), force_float=True)
            add(a + ".dt_bias", (8,), force_float=True)
            add(a + ".o_norm.weight", (4,), .05, 1.)
        else:
            shapes = {"q_a_proj": (6, 8), "q_b_proj": (8, 6), "kv_a_proj_with_mqa": (6, 8),
                "kv_b_proj": (16, 6), "o_proj": (8, 8), "indexer.wq_b": (8, 6),
                "indexer.wk": (4, 8), "indexer.weights_proj": (2, 8)}
            for name, shape in shapes.items():
                add(f"{a}.{name}.weight", shape)
            add(a + ".q_a_layernorm.weight", (6,), .05, 1.)
            add(a + ".kv_a_layernorm.weight", (6,), .05, 1.)
            add(a + ".indexer.k_norm.weight", (4,), .05, 1.)
            add(a + ".indexer.k_norm.bias", (4,))
            add(a + ".indexer.index_kpool_compress_gate", (4, 8))
            add(a + ".indexer.index_kpool_compress_ape", (2, 4))
        m = p + ".mlp"
        if c["mlp_layer_types"][layer] == "dense":
            mlps = [(m, 12)]
        else:
            add(m + ".gate.weight", (3, 8))
            add(m + ".gate.e_score_correction_bias", (3,), force_float=True)
            mlps = [(m + ".shared_experts", 6)] + [(m + f".experts.{e}", 6) for e in range(3)]
        for path, intermediate in mlps:
            add(path + ".gate_proj.weight", (intermediate, 8))
            add(path + ".up_proj.weight", (intermediate, 8))
            add(path + ".down_proj.weight", (8, intermediate))
    return c, TinyStore(weights)


class GlmFlashTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_native_kda_flag_keeps_cpu_reference_path(self):
        c, store = tiny_fixture()

        class NoCudaCalls:
            has_kda = True

            def kda(self, *args):
                raise AssertionError('CPU adapter must not dispatch CUDA KDA')

        store.kernels = NoCudaCalls()
        automatic = GlmFlashModel(c, store, context=16)
        reference = GlmFlashModel(c, store, context=16, native_kda=False)
        ids = [1, 7, 4, 2, 9]
        torch.testing.assert_close(automatic.forward(ids, True), reference.forward(ids, True), atol=0, rtol=0)
        self.assertTrue(automatic.native_kda)
        self.assertFalse(reference.native_kda)

    def test_kda_wrapper_rejects_cpu_before_loading_or_dispatch(self):
        from mana_engine.backends.shared.hf_quant import HFKernels
        kernels = HFKernels.__new__(HFKernels)
        kernels.torch, kernels.has_kda = torch, False
        q = torch.zeros(2, 3, 4)
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            kernels.kda(q, q, q, q, torch.ones(2, 3), torch.zeros(3, 4, 4))

    def test_required_names_and_actual_state_accounting(self):
        c, store = tiny_fixture()
        names = required_dense_names(c)
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(n in store.weights for n in names))
        self.assertFalse(any(".experts." in n or "visual" in n for n in names))
        model = GlmFlashModel(c, store, context=17)
        actual = sum(v.numel() * v.element_size() for s in model.states.values() for v in s.values())
        self.assertEqual(actual, model.state_bytes)
        self.assertEqual(actual, kv_bytes(c, 17, element_bytes=4))

    def test_chunked_forward_and_reset_match_full_sequence(self):
        c, store = tiny_fixture()
        model = GlmFlashModel(c, store, context=16)
        ids = [1, 7, 4, 2, 9, 11, 3, 5, 8]
        full = model.forward(ids, all_logits=True)
        model.reset()
        split = torch.cat([model.forward(ids[:3], True), model.forward(ids[3:5], True),
                           model.forward(ids[5:], True)])
        torch.testing.assert_close(split, full, atol=2e-6, rtol=2e-5)
        self.assertEqual(model.position, len(ids))
        model.reset()
        tokenwise = torch.stack([model.forward([i]) for i in ids])
        torch.testing.assert_close(tokenwise, full, atol=2e-6, rtol=2e-5)
        self.assertEqual(store.maximum_active, 1)
        self.assertEqual(store.active, 0)

    def test_context_rejection_does_not_advance_state(self):
        c, store = tiny_fixture()
        model = GlmFlashModel(c, store, context=2)
        model.forward([1, 2])
        state = model.states[0]["recurrent"].clone()
        with self.assertRaisesRegex(ValueError, "context exceeded"):
            model.forward([3])
        self.assertEqual(model.position, 2)
        torch.testing.assert_close(state, model.states[0]["recurrent"], rtol=0, atol=0)

    def test_mid_forward_failure_invalidates_recurrence(self):
        c, store = tiny_fixture()
        model = GlmFlashModel(c, store, context=8)
        model.forward([1])
        name = f"{PREFIX}.layers.1.self_attn.q_a_proj.weight"
        saved = store.weights.pop(name)
        with self.assertRaises(KeyError):
            model.forward([2])
        self.assertEqual(model.position, 0)
        self.assertEqual(torch.count_nonzero(model.states[0]["recurrent"]).item(), 0)
        store.weights[name] = saved
        recovered = model.forward([1, 2])
        model.reset()
        torch.testing.assert_close(recovered, model.forward([1, 2]), rtol=0, atol=0)

    def test_pool_selection_excludes_incomplete_future_and_keeps_tail(self):
        c, store = tiny_fixture()
        model = GlmFlashModel(c, store, context=16)
        state = model.states[1]
        state["pooled"].zero_()
        state["pooled"][:4, 0] = torch.tensor([1., 3., 2., 1000.])
        query = torch.zeros(2, 4); query[:, 0] = 1
        heads = torch.ones(2)
        self.assertEqual(model._index_rows(query, heads, state, 7).tolist(), [2, 3, 4, 5, 6])
        self.assertEqual(model._index_rows(query, heads, state, 3).tolist(), [0, 1, 2])

    def test_kda_independent_outer_product_reference(self):
        import numpy as np
        rng = np.random.default_rng(17)
        q, k, v = [rng.standard_normal((5, 2, 3)).astype("float32") for _ in range(3)]
        g = -rng.random((5, 2, 3)).astype("float32")
        b = rng.random((5, 2)).astype("float32")
        expected, memory = [], np.zeros((2, 3, 3), dtype="float32")
        for row in range(5):
            normal_q = q[row] / np.sqrt((q[row] ** 2).sum(-1, keepdims=True) + 1e-6) / np.sqrt(3)
            normal_k = k[row] / np.sqrt((k[row] ** 2).sum(-1, keepdims=True) + 1e-6)
            output = []
            for head in range(2):
                memory[head] *= np.exp(g[row, head])[:, None]
                delta = b[row, head] * (v[row, head] - normal_k[head] @ memory[head])
                memory[head] += np.outer(normal_k[head], delta)
                output.append(normal_q[head] @ memory[head])
            expected.append(output)
        state = torch.zeros(2, 3, 3)
        actual = recurrent_kda(torch, *(torch.from_numpy(z) for z in (q, k, v, g, b)), state)
        torch.testing.assert_close(actual, torch.from_numpy(np.asarray(expected, dtype=memory.dtype)), atol=2e-7, rtol=2e-6)
        torch.testing.assert_close(state, torch.from_numpy(memory), atol=2e-7, rtol=2e-6)

    def test_reject_unimplemented_variants_and_invalid_ids(self):
        c, store = tiny_fixture()
        for key, value in (("qk_rope_head_dim", 2), ("mla_use_nope", False),
                ("indexer_types", ["shared"] * 4), ("index_kpool_always_select_tail", False)):
            broken = copy.deepcopy(c); broken[key] = value
            with self.assertRaises(ValueError):
                GlmFlashModel(broken, store, context=8)
        model = GlmFlashModel(c, store, context=8)
        for ids in ([], [[1]], [-1], [13], [1.5], [True]):
            with self.assertRaises(ValueError):
                model.forward(ids)
        self.assertEqual(model.position, 0)

    def test_chunk_workspace_limit_and_close(self):
        c, store = tiny_fixture()
        model = GlmFlashModel(c, store, context=16, max_chunk=2)
        with self.assertRaisesRegex(ValueError, "workspace limit"):
            model.forward([1, 2, 3])
        self.assertEqual(model.position, 0)
        model.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            model.forward([1])

    def test_prefix_snapshot_repeated_restore_and_tail_overwrite(self):
        c, store = tiny_fixture()
        model = GlmFlashModel(c, store, context=16)
        prefix, suffix = [1, 7, 4], [6, 3, 9]
        model.forward(prefix)
        snapshot = model.save_prefix()
        actual_bytes = sum(v.numel()*v.element_size() for s in model._prefix_buffers.values() for v in s.values())
        self.assertEqual(actual_bytes, prefix_bytes(c, 16, element_bytes=4))
        pointers = [v.data_ptr() for s in model._prefix_buffers.values() for v in s.values()]
        for continuation in ([2, 9, 11, 5], [10, 2]):
            model.forward(continuation)
            model.restore_prefix(snapshot)
            self.assertEqual(model.position, len(prefix))
            result = model.forward(suffix, all_logits=True)
            model.restore_prefix(snapshot)
            cold = GlmFlashModel(c, store, context=16).forward(prefix + suffix, all_logits=True)
            torch.testing.assert_close(result, cold[len(prefix):], atol=2e-6, rtol=2e-5)
        replacement = model.save_prefix()
        self.assertEqual(pointers, [v.data_ptr() for s in model._prefix_buffers.values() for v in s.values()])
        with self.assertRaisesRegex(ValueError, "stale"):
            model.restore_prefix(snapshot)
        foreign = GlmFlashModel(c, store, context=16)
        foreign.forward(prefix)
        with self.assertRaisesRegex(ValueError, "foreign"):
            foreign.restore_prefix(replacement)
        model.reset()
        with self.assertRaisesRegex(ValueError, "stale"):
            model.restore_prefix(replacement)

    def test_session_prefix_checkpoint_exact_repeat_extend_and_diverge(self):
        from mana_engine.backends.shared.hf_session import HFSession
        c, store = tiny_fixture()
        store.retain = lambda: None
        session = HFSession(GlmFlashModel(c, store, context=16), store, checkpoint_prefix=True)
        prefix = [1, 7, 4]
        first, reused = session.prefill(prefix, chunk=2)
        self.assertEqual(reused, 0)
        session.forward([2, 9, 11, 5])
        repeated, reused = session.prefill(prefix, chunk=2)
        self.assertEqual(reused, 3)
        torch.testing.assert_close(repeated, first, atol=0, rtol=0)
        session.forward([10, 2])
        extended, reused = session.prefill(prefix + [6, 3], chunk=2)
        self.assertEqual(reused, 3)
        expected = GlmFlashModel(c, store, context=16).forward(prefix + [6, 3])
        torch.testing.assert_close(extended, expected, atol=2e-6, rtol=2e-5)
        _, reused = session.prefill([2, 7, 4], chunk=2)
        self.assertEqual(reused, 0)

    def test_workspace_guard_rejects_before_changing_state(self):
        c, store = tiny_fixture()
        needed = workspace_bytes(c, 3, 16, all_logits=True)
        model = GlmFlashModel(c, store, context=16, workspace_limit=needed-1)
        with self.assertRaisesRegex(ValueError, "workspace bytes"):
            model.forward([1, 2, 3], all_logits=True)
        self.assertEqual(model.position, 0)
        model.forward([1])

    def test_dsa_expansion_reused_per_call_with_bounded_fallback(self):
        c, store = tiny_fixture()
        ids = [1, 7, 4, 2, 9, 11, 3, 5, 8]
        calls = []
        original = store.linear

        def counted(x, prefix, weights=None):
            if prefix.endswith(".kv_b_proj"):
                calls.append((prefix, x.shape[0]))
            return original(x, prefix, weights)

        store.linear = counted
        reused = GlmFlashModel(c, store, context=16).forward(ids, all_logits=True)
        self.assertEqual(len(calls), 2)  # Once per DSA layer, rather than per query.
        self.assertTrue(all(rows == len(ids) for _, rows in calls))
        calls.clear()
        reference = GlmFlashModel(c, store, context=16, expanded_kv_limit=0)
        reference.dsa_prefill_batch = False
        selected = reference.forward(ids, all_logits=True)
        self.assertEqual(len(calls), 2 * len(ids))
        torch.testing.assert_close(reused, selected, atol=2e-6, rtol=2e-5)
        calls.clear()
        # A full expansion that would exceed the workspace still uses selected
        # rows, even if it is smaller than the separate expansion byte ceiling.
        limit = workspace_bytes(c, len(ids), 16, True, element_bytes=4)
        bounded = GlmFlashModel(c, store, context=16, workspace_limit=limit)
        bounded.forward(ids, all_logits=True)
        self.assertEqual(len(calls), 2 * len(ids))

    def test_dsa_cached_expansion_remains_causal(self):
        c, store = tiny_fixture()
        model = GlmFlashModel(c, store, context=16)
        a = model.forward([1, 7, 4, 2, 9, 11, 3], all_logits=True)
        model.reset()
        b = model.forward([1, 7, 4, 12, 12, 12, 12], all_logits=True)
        torch.testing.assert_close(a[:3], b[:3], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
