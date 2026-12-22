"""Optional gate/up/activation fusion must match the original launches exactly."""
import os
import unittest


class HFGatedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.hf_quant import HFKernels
        cls.t = load_torch()
        if not cls.t.cuda.is_available():
            raise unittest.SkipTest('CUDA unavailable')
        cls.k = HFKernels(cls.t, library_path=os.environ.get('MANA_ENGINE_TEST_HF_DLL'))
        if not cls.k.has_grouped_gated:
            raise unittest.SkipTest('rebuild HF CUDA kernels')

    def payload(self, architecture, n, width, bias=False):
        t = self.t
        result = {}
        for prefix in (('gate_up_proj',) if architecture == 'gpt_oss' else ('gate_proj', 'up_proj')):
            rows = n*2 if architecture == 'gpt_oss' else n
            if architecture == 'glm5_next':
                result[prefix+'.weight'] = (t.randn(rows, width, device='cuda')*.3).to(t.float8_e4m3fn)
                result[prefix+'.weight_scale_inv'] = t.rand((rows+127)//128, (width+127)//128, device='cuda')+0.1
            elif architecture == 'gpt_oss':
                result[prefix+'_blocks'] = t.randint(0, 256, (rows, width//32, 16), device='cuda', dtype=t.uint8)
                result[prefix+'_scales'] = t.randint(121, 129, (rows, width//32), device='cuda', dtype=t.uint8)
            else:
                result[prefix+'.weight'] = t.randint(0, 256, (rows, width//2), device='cuda', dtype=t.uint8)
                result[prefix+'.weight_scale'] = t.randint(121, 129, (rows, width//32), device='cuda', dtype=t.uint8)
            if bias:
                suffix = '_bias' if architecture == 'gpt_oss' else '.bias'
                result[prefix+suffix] = (t.randn(rows, device='cuda')*3).bfloat16()
        return result

    def check_exact(self, x, payloads, architecture, limit=7.):
        t, k = self.t, self.k
        if architecture == 'gpt_oss':
            gate = k.grouped_linear(x, payloads, 'gate_up_proj')
            expected = k.expert_activation(gate, architecture=architecture, limit=limit)
        else:
            gate = k.grouped_linear(x, payloads, 'gate_proj')
            up = k.grouped_linear(x, payloads, 'up_proj')
            expected = k.expert_activation(gate, up, architecture, limit)
        actual = k.grouped_gated_activation(x, payloads, architecture, limit)
        t.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        # Signed zero is part of the old kernel's output contract too.
        finite = ~t.isnan(expected)
        self.assertTrue(t.equal(actual.view(t.int16)[finite], expected.view(t.int16)[finite]))

    def test_expert_counts_shapes_biases_and_projection_boundaries(self):
        t = self.t
        t.manual_seed(1142)
        for architecture in ('gpt_oss', 'mimo_v2', 'glm5_next'):
            for experts, n, width in ((1, 17, 320), (4, 129, 288), (8, 67, 4096), (16, 3, 32)):
                with self.subTest(architecture=architecture, experts=experts, n=n, width=width):
                    payloads = [self.payload(architecture, n, width, bias=i%2==0) for i in range(experts)]
                    x = t.randn(1, width, device='cuda').bfloat16()
                    self.check_exact(x, payloads, architecture)
                    self.check_exact(x*.25, payloads, architecture, limit=10.)

    def test_fp8_partial_columns(self):
        t = self.t
        payloads = [self.payload('glm5_next', 259, 129, bias=True)]
        self.check_exact(t.randn(1, 129, device='cuda').bfloat16(), payloads, 'glm5_next')

    def test_encoding_endpoints_nonfinite_and_signed_zero(self):
        t = self.t
        for architecture in ('gpt_oss', 'mimo_v2', 'glm5_next'):
            payload = self.payload(architecture, 256, 32)
            for name, value in payload.items():
                if name.endswith('_blocks') or name.endswith('.weight'):
                    codes = t.arange(value.numel(), device='cuda', dtype=t.int64).to(t.uint8).reshape(value.shape)
                    value.view(t.uint8).copy_(codes)
                elif value.dtype == t.uint8:
                    value.copy_(t.arange(value.numel(), device='cuda', dtype=t.int64).to(t.uint8).reshape(value.shape))
            for v in (0., 1., -1.):
                self.check_exact(t.full((1, 32), v, device='cuda', dtype=t.bfloat16), [payload], architecture)

    def test_invalid_requests_rejected_before_launch(self):
        t, k = self.t, self.k
        x = t.ones(1, 32, device='cuda', dtype=t.bfloat16)
        payload = self.payload('mimo_v2', 3, 32)
        for supplied in ([], [payload]*17):
            with self.assertRaisesRegex(ValueError, 'payloads'):
                k.grouped_gated_activation(x, supplied, 'mimo_v2')
        for supplied in (x.cpu(), x.expand(2, -1)):
            with self.assertRaisesRegex(ValueError, 'input'):
                k.grouped_gated_activation(supplied, [payload], 'mimo_v2')
        with self.assertRaisesRegex(ValueError, 'width'):
            k.grouped_gated_activation(x[:, :31], [payload], 'mimo_v2')
        for limit in (0., -1., float('inf'), float('nan')):
            with self.assertRaisesRegex(ValueError, 'limit'):
                k.grouped_gated_activation(x, [payload], 'mimo_v2', limit)
        bad = dict(payload)
        bad['up_proj.weight'] = bad['up_proj.weight'][:2]
        bad['up_proj.weight_scale'] = bad['up_proj.weight_scale'][:2]
        with self.assertRaisesRegex(ValueError, 'geometry'):
            k.grouped_gated_activation(x, [bad], 'mimo_v2')
        bad = dict(payload)
        bad['gate_proj.bias'] = t.zeros(3, device='cuda')
        with self.assertRaisesRegex(ValueError, 'bias'):
            k.grouped_gated_activation(x, [bad], 'mimo_v2')


if __name__ == '__main__':
    unittest.main()
