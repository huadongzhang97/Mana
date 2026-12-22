"""Tiny CUDA checks for GLM fused operators; no model files are loaded."""
import json
import unittest

from tests.test_glm_flash import torch, tiny_fixture
from mana_engine.adapters.glm.glm_flash import GlmFlashModel, recurrent_kda
from mana_engine.backends.shared.hf_quant import HFKernels


def reference(mixes, scale, base, iters, eps):
    pre = torch.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + eps
    post = 2 * torch.sigmoid(mixes[:, 4:8] * scale[1] + base[4:8])
    comb = (mixes[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


class GlmFlashCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA unavailable")
        cls.kernels = HFKernels(torch)

    def test_sinkhorn_extreme_and_ordinary_logits(self):
        generator = torch.Generator().manual_seed(7701)
        for rows, amplitude in ((1, .1), (3, 1.), (64, 40.)):
            mixes = (torch.randn(rows, 24, generator=generator) * amplitude).cuda()
            scale = torch.tensor([.3, 1.2, .5], device="cuda")
            base = torch.randn(24, generator=generator).cuda()
            for iters in (1, 20):
                with self.subTest(rows=rows, amplitude=amplitude, iters=iters):
                    actual = self.kernels.sinkhorn(mixes, scale, base, iters, 1e-6)
                    expected = reference(mixes, scale, base, iters, 1e-6)
                    for a, e in zip(actual, expected):
                        torch.testing.assert_close(a, e, atol=3e-7, rtol=3e-6)
                        self.assertTrue(torch.isfinite(a).all().item())

    def test_full_hybrid_model_fused_vs_reference_bf16_and_fp32(self):
        ids = [1, 7, 4, 2, 9, 11, 3, 5, 8]
        for dtype in (torch.bfloat16, torch.float32):
            c, store = tiny_fixture(dtype, hc_mult=4)
            c["hc_sinkhorn_iters"] = 20
            store.weights = {n: w.cuda() for n, w in store.weights.items()}
            store.device = torch.device("cuda")
            model = GlmFlashModel(c, store, context=16)
            expected = model.forward(ids, all_logits=True)
            model.reset()
            calls = []
            kernels = self.kernels

            class CountingKernels:
                def sinkhorn(self, *args):
                    calls.append(1)
                    return kernels.sinkhorn(*args)

            store.kernels = CountingKernels()
            actual = model.forward(ids, all_logits=True)
            self.assertEqual(len(calls), 8)
            torch.testing.assert_close(actual, expected,
                atol=0 if dtype == torch.bfloat16 else 3e-6,
                rtol=0 if dtype == torch.bfloat16 else 3e-5)
            self.assertTrue(torch.equal(actual.argmax(-1), expected.argmax(-1)))
            if dtype == torch.float32:
                model.reset()
                split = torch.cat([model.forward(ids[:3], True), model.forward(ids[3:5], True), model.forward(ids[5:], True)])
                torch.testing.assert_close(split, actual, atol=3e-6, rtol=3e-5)
            model.close()

    def test_sinkhorn_contract_rejects_invalid_inputs(self):
        mixes = torch.zeros(2, 24, device="cuda")
        scale = torch.ones(3, device="cuda")
        base = torch.zeros(24, device="cuda")
        for args in ((mixes.cpu(), scale, base), (mixes[:, :23], scale, base),
                (mixes, scale.bfloat16(), base), (mixes, scale, base[:23]),
                (mixes, scale, base, 0), (mixes, scale, base, 20, 0),
                (mixes, scale, base, 20, float("nan"))):
            with self.assertRaises(ValueError):
                self.kernels.sinkhorn(*args)

    def test_cuda_prefix_restore_preserves_bf16_logits_and_one_buffer(self):
        c, store = tiny_fixture(torch.bfloat16, hc_mult=4)
        c["hc_sinkhorn_iters"] = 20
        store.weights = {n: w.cuda() for n, w in store.weights.items()}
        store.device, store.kernels = torch.device("cuda"), self.kernels
        model = GlmFlashModel(c, store, context=16)
        prefix, suffix = [1, 7, 4], [6, 3, 9]
        model.forward(prefix)
        expected = model.forward(suffix, all_logits=True)
        model.reset()
        model.forward(prefix)
        snapshot = model.save_prefix()
        pointers = [v.data_ptr() for s in model._prefix_buffers.values() for v in s.values()]
        for garbage in ([2, 9, 11, 5], [10, 2]):
            model.forward(garbage)
            model.restore_prefix(snapshot)
            actual = model.forward(suffix, all_logits=True)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            model.restore_prefix(snapshot)
        model.save_prefix()
        self.assertEqual(pointers, [v.data_ptr() for s in model._prefix_buffers.values() for v in s.values()])
        model.close()

    def test_cuda_call_local_expansion_matches_selected_projection(self):
        c, store = tiny_fixture(torch.bfloat16, hc_mult=4)
        c["hc_sinkhorn_iters"] = 20
        store.weights = {n: w.cuda() for n, w in store.weights.items()}
        store.device, store.kernels = torch.device("cuda"), self.kernels
        ids = [1, 7, 4, 2, 9, 11, 3, 5, 8]
        expanded = GlmFlashModel(c, store, context=16)
        selected = GlmFlashModel(c, store, context=16, expanded_kv_limit=0)
        actual = expanded.forward(ids, all_logits=True)
        expected = selected.forward(ids, all_logits=True)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        # Continued prefill sees old prefix and current rows in the one expansion.
        for model in (expanded, selected):
            model.reset()
            model.forward(ids[:3])
        torch.testing.assert_close(expanded.forward(ids[3:], True), selected.forward(ids[3:], True), atol=0, rtol=0)
        expanded.close(); selected.close()

    def test_kda_nonzero_state_single_token_and_long_chunk(self):
        self.assertTrue(self.kernels.has_kda, 'rebuild the HF CUDA DLL for KDA tests')
        generator = torch.Generator().manual_seed(7753)
        for dtype in (torch.float32, torch.bfloat16):
            for rows, heads, dim in ((1, 2, 4), (7, 3, 32), (17, 2, 128), (257, 2, 128)):
                with self.subTest(dtype=dtype, rows=rows, dim=dim):
                    q, k, v = [(torch.randn(rows, heads, dim, generator=generator) * .4).to(dtype).cuda()
                               for _ in range(3)]
                    decay = (-5 * torch.rand(rows, heads, dim, generator=generator)).cuda()
                    # Include an exactly non-decaying head to stress accumulated state.
                    decay[:, 0] = 0
                    beta = torch.rand(rows, heads, generator=generator).to(dtype).cuda()
                    initial = (torch.randn(heads, dim, dim, generator=generator) * .1).cuda()
                    expected_state, actual_state = initial.clone(), initial.clone()
                    expected = recurrent_kda(torch, q, k, v, decay, beta, expected_state)
                    actual = self.kernels.kda(q, k, v, decay, beta, actual_state)
                    self.assertEqual(actual.dtype, dtype)
                    self.assertEqual(actual_state.dtype, torch.float32)
                    torch.testing.assert_close(actual_state, expected_state, atol=2e-6, rtol=2e-5)
                    if dtype == torch.float32:
                        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                    else:
                        step = (torch.nextafter(expected, torch.full_like(expected, float('inf'))).float()
                                - expected.float()).abs()
                        self.assertTrue(((actual.float()-expected.float()).abs() <= step+2e-6).all().item())
                    split_state = initial.clone()
                    boundaries = sorted(set((0, min(rows, 1), min(rows, 5), rows)))
                    chunks = [self.kernels.kda(q[a:b], k[a:b], v[a:b], decay[a:b], beta[a:b], split_state)
                              for a, b in zip(boundaries, boundaries[1:])]
                    # Torch normalization can pick a different reduction layout
                    # for a tiny batch; its FP32 rounding is not bitwise invariant.
                    torch.testing.assert_close(torch.cat(chunks), actual,
                        atol=2e-6 if dtype == torch.float32 else 0,
                        rtol=2e-5 if dtype == torch.float32 else 0)
                    torch.testing.assert_close(split_state, actual_state, atol=2e-6, rtol=2e-5)

    def test_kda_native_recurrence_split_is_exact_with_fixed_normalized_inputs(self):
        generator = torch.Generator().manual_seed(7754)
        rows, heads, dim = 37, 2, 128
        q, k, v = [torch.randn(rows, heads, dim, generator=generator).cuda() for _ in range(3)]
        q = (q / torch.sqrt(q.square().sum(-1, keepdim=True)+1e-6)) * dim**-.5
        k = k / torch.sqrt(k.square().sum(-1, keepdim=True)+1e-6)
        decay = (-torch.rand(rows, heads, dim, generator=generator)).cuda()
        beta = torch.rand(rows, heads, generator=generator).cuda()
        initial = torch.randn(heads, dim, dim, generator=generator).cuda()

        def apply(a, b, state):
            output = torch.empty_like(q[a:b])
            self.kernels.check(self.kernels.dll.hf_kda(q[a:b].data_ptr(), k[a:b].data_ptr(),
                v[a:b].data_ptr(), decay[a:b].data_ptr(), beta[a:b].data_ptr(), state.data_ptr(),
                output.data_ptr(), b-a, heads, dim, torch.cuda.current_stream().cuda_stream))
            return output

        full_state, split_state = initial.clone(), initial.clone()
        actual = apply(0, rows, full_state)
        split = torch.cat([apply(0, 1, split_state), apply(1, 5, split_state), apply(5, rows, split_state)])
        torch.testing.assert_close(split, actual, atol=0, rtol=0)
        torch.testing.assert_close(split_state, full_state, atol=0, rtol=0)

    def test_kda_hybrid_model_and_official_tiny_logits(self):
        from tests.test_glm_flash_oracle import FIXTURE
        fixture = json.loads(FIXTURE.read_text(encoding='utf-8'))
        for name, dtype in (('float32', torch.float32), ('bfloat16', torch.bfloat16)):
            c, store = tiny_fixture(dtype)
            store.weights = {n: w.cuda() for n, w in store.weights.items()}
            store.device, store.kernels = torch.device('cuda'), self.kernels
            native = GlmFlashModel(c, store, context=16)
            reference_model = GlmFlashModel(c, store, context=16, native_kda=False)
            expected = reference_model.forward(fixture['ids'], True)
            actual = native.forward(fixture['ids'], True)
            torch.testing.assert_close(actual, expected,
                atol=3e-6 if dtype == torch.float32 else .002,
                rtol=3e-5 if dtype == torch.float32 else .008)
            official = torch.tensor(fixture['logits'][name], device='cuda')
            torch.testing.assert_close(actual, official,
                atol=4e-6 if dtype == torch.float32 else .003,
                rtol=4e-5 if dtype == torch.float32 else .008)
            self.assertTrue(torch.equal(actual.argmax(-1), official.argmax(-1)))
            native.reset(); reference_model.reset()
            for part in (fixture['ids'][:3], fixture['ids'][3:5], fixture['ids'][5:]):
                torch.testing.assert_close(native.forward(part, True), reference_model.forward(part, True),
                    atol=3e-6 if dtype == torch.float32 else .002,
                    rtol=3e-5 if dtype == torch.float32 else .008)
            native.close(); reference_model.close()

    def test_kda_contract_rejects_invalid_state_and_shapes(self):
        q = torch.zeros(2, 3, 4, device='cuda')
        beta = torch.ones(2, 3, device='cuda')
        state = torch.zeros(3, 4, 4, device='cuda')
        for args in ((q.cpu(), q, q, q, beta, state), (q, q, q, q, beta[:, :2], state),
                     (q, q, q, q, beta, state.bfloat16()), (q, q, q, q, beta, state.transpose(1, 2)),
                     (q, q, q, q.bfloat16(), beta, state)):
            with self.assertRaises(ValueError):
                self.kernels.kda(*args)


if __name__ == "__main__":
    unittest.main()
