"""Fused GPU activation must preserve the existing BF16 operation boundaries."""
import unittest


class HFActivationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.hf_quant import HFKernels
        cls.t = load_torch()
        if not cls.t.cuda.is_available():
            raise unittest.SkipTest('CUDA unavailable')
        cls.k = HFKernels(cls.t)
        if not cls.k.has_expert_activation:
            raise unittest.SkipTest('rebuild HF CUDA kernels')

    def check_values(self, gate, up, limit):
        t = self.t
        from mana_engine.adapters.gpt_oss.gpt_oss import interleaved_swiglu
        interleaved = t.stack((gate, up), dim=-1).flatten(-2).contiguous()
        cases = [('gpt_oss', interleaved, None, interleaved_swiglu(interleaved,t,limit)),
                 ('mimo_v2', gate, up, t.nn.functional.silu(gate)*up),
                 ('glm5_next', gate, up, t.nn.functional.silu(gate.clamp(max=limit))*up.clamp(-limit,limit))]
        for architecture, first, second, expected in cases:
            with self.subTest(architecture=architecture,limit=limit):
                actual = self.k.expert_activation(first,second,architecture,limit)
                t.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)

    def test_random_production_widths(self):
        t = self.t
        for experts,width in ((4,2880),(8,2048)):
            t.manual_seed(827)
            gate = (t.randn(experts,width,device='cuda')*9).bfloat16()
            up = (t.randn_like(gate)*7).contiguous()
            self.check_values(gate,up,7.0)
            self.check_values(gate,up,10.0)

    def test_all_bfloat16_values(self):
        t = self.t
        gate = t.arange(65536,device='cuda',dtype=t.int32).to(t.int16).view(t.bfloat16)[None].contiguous()
        up = gate.flip(-1).contiguous()
        self.check_values(gate,up,7.0)

    def test_rejects_bad_layout(self):
        t=self.t
        with self.assertRaises(ValueError):
            self.k.expert_activation(t.zeros(1,3,device='cuda',dtype=t.bfloat16))


if __name__ == '__main__':
    unittest.main()
