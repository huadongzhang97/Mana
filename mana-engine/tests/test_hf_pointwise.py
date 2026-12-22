"""Fused pointwise operators keep the existing Torch reduction and BF16 boundaries."""
import unittest


class HFPointwiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.hf_quant import HFKernels
        cls.t = load_torch()
        if not cls.t.cuda.is_available():
            raise unittest.SkipTest('CUDA unavailable')
        cls.k = HFKernels(cls.t)
        if not getattr(cls.k, 'has_pointwise_norm', False) or not getattr(cls.k, 'has_rotary', False):
            raise unittest.SkipTest('rebuild HF CUDA kernels')

    def test_norm_production_widths_and_rounding_modes(self):
        t = self.t
        for width in (1, 128, 512, 1536, 2880, 3072, 4096, 7168):
            for rows in (1, 7):
                t.manual_seed(312 + width + rows)
                x = (t.randn(rows, width, device='cuda') * 8).bfloat16()
                weight = (t.randn(width, device='cuda') * 2).bfloat16()
                for scale_after in (False, True):
                    with self.subTest(width=width, rows=rows, scale_after=scale_after):
                        normalized = x.float() * t.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
                        expected = (normalized.bfloat16() * weight if scale_after
                                    else (normalized * weight.float()).bfloat16())
                        actual = self.k.rms_norm(x, weight, 1e-5, scale_after)
                        t.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_norm_zero_tiny_and_large_inputs(self):
        t = self.t
        x = t.tensor([[0., -0., 1e-30, -1e-30], [1e20, -1e20, 1., -1.]], device='cuda').bfloat16()
        weight = t.tensor([1., -1., 2., .5], device='cuda').bfloat16()
        for scale_after in (False, True):
            normalized = x.float() * t.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
            expected = (normalized.bfloat16() * weight if scale_after
                        else (normalized * weight.float()).bfloat16())
            actual = self.k.rms_norm(x, weight, 1e-5, scale_after)
            t.testing.assert_close(actual, expected, rtol=0, atol=0)
            t.testing.assert_close(t.signbit(actual), t.signbit(expected), rtol=0, atol=0)

    def test_norm_nonfinite_values_and_epsilon_rounding(self):
        t = self.t
        x = t.tensor([[float('nan'), 0., 1., -1.], [float('inf'), -float('inf'), 0., -0.],
                      [1., -.03125, 1e-15, -1e-15]], device='cuda').bfloat16()
        weight = t.tensor([1., -1., 2., .5], device='cuda').bfloat16()
        for epsilon in (1e-6, 1.0000000596046448e-5, .1):
            for scale_after in (False, True):
                normalized = x.float() * t.rsqrt(x.float().square().mean(-1, keepdim=True) + epsilon)
                expected = (normalized.bfloat16() * weight if scale_after
                            else (normalized * weight.float()).bfloat16())
                actual = self.k.rms_norm(x, weight, epsilon, scale_after)
                t.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def test_gpt_rope_production_shape_and_strides(self):
        from mana_engine.adapters.gpt_oss.gpt_oss import apply_rope
        t = self.t
        for tokens, heads, dim in ((1, 64, 64), (7, 8, 64), (1, 8, 128)):
            t.manual_seed(918 + tokens)
            # A strided view exercises fused-qkv outputs without a contiguous copy.
            x = t.randn(tokens, heads, dim*3, device='cuda').bfloat16()[..., :dim]
            phase = t.randn(tokens, dim//2, device='cuda')
            cos, sin = phase.cos(), phase.sin()
            for dtype in (t.float32, t.bfloat16):
                c, s = cos.to(dtype), sin.to(dtype)
                expected = apply_rope(x, c, s, t)
                actual = self.k.rotary(x, c, s)
                t.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_mimo_partial_rope_with_transposed_heads(self):
        t = self.t
        for tokens, heads, dim, rotary in ((1, 64, 128, 64), (7, 8, 128, 128), (3, 2, 64, 32)):
            t.manual_seed(192 + tokens)
            x = t.randn(tokens, heads, dim, device='cuda').bfloat16().transpose(0, 1)
            phase = t.randn(1, tokens, rotary, device='cuda')
            for dtype in (t.float32, t.bfloat16):
                c, s = phase.cos().to(dtype), phase.sin().to(dtype)
                # Production phases are BF16; FP32 is accepted and first cast
                # exactly as GPT's phase path, rather than promoted arithmetic.
                bc, bs = c.bfloat16(), s.bfloat16()
                rotated = t.cat((-x[..., rotary//2:rotary], x[..., :rotary//2]), dim=-1)
                expected = t.cat((x[..., :rotary]*bc + rotated*bs, x[..., rotary:]), dim=-1)
                actual = self.k.rotary(x, c, s, 'mimo_v2')
                t.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_rope_signed_zero_and_nonfinite(self):
        from mana_engine.adapters.gpt_oss.gpt_oss import apply_rope
        t = self.t
        x = t.tensor([[[0., -0., float('inf'), float('nan'), -0., 0., 1., -1.]]],
                     device='cuda').bfloat16()
        c = t.tensor([[0., 1., -1., 1.]], device='cuda')
        s = t.tensor([[1., -1., 0., 1.]], device='cuda')
        actual = self.k.rotary(x, c, s)
        expected = apply_rope(x, c, s, t)
        t.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        finite = expected.isfinite()
        t.testing.assert_close(t.signbit(actual[finite]), t.signbit(expected[finite]), rtol=0, atol=0)

    def test_rejects_bad_shapes(self):
        t = self.t
        x = t.ones(1, 8, device='cuda', dtype=t.bfloat16)
        with self.assertRaises(ValueError):
            self.k.rms_norm(x, t.ones(7, device='cuda', dtype=t.bfloat16), 1e-5)
        with self.assertRaises(ValueError):
            self.k.rms_norm(x[:, ::2], x[0, :4], 1e-5)
        with self.assertRaises(ValueError):
            self.k.rotary(x, x, x)
        with self.assertRaises(ValueError):
            self.k.rotary(x.reshape(1, 1, 8), x, x)


if __name__ == '__main__':
    unittest.main()
