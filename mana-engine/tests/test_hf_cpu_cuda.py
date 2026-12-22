"""Cross-device original-weight FFNs at actual checkpoint projection sizes."""
import unittest


class HFCpuCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        from mana_engine.backends.shared.hf_quant import HFKernels
        cls.t=load_torch()
        if not cls.t.cuda.is_available():
            raise unittest.SkipTest('CUDA unavailable')
        cls.cpu=HFCpuExperts(cls.t,threads=8)
        cls.gpu=HFKernels(cls.t)
        cls.previous_threads=cls.t.get_num_threads()
        cls.t.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.t.set_num_threads(cls.previous_threads)

    def check_architecture(self,architecture,hidden,intermediate):
        from tests.test_hf_cpu import HFCpuTests
        fixture=HFCpuTests();fixture.t=self.t
        t=self.t;t.manual_seed(924)
        payloads=[fixture.payload(architecture,hidden,intermediate) for _ in range(2)]
        gpu_payloads=[{name:value.cuda() for name,value in p.items()} for p in payloads]
        x=(t.randn(1,hidden)*.1).bfloat16()
        actual=self.cpu.compute(x,payloads,architecture,7.)
        device_x=x.cuda()
        if architecture=='gpt_oss':
            from mana_engine.adapters.gpt_oss.gpt_oss import interleaved_swiglu
            projected=self.gpu.grouped_linear(device_x,gpu_payloads,'gate_up_proj')
            activated=interleaved_swiglu(projected,t,7.)
        else:
            gate=self.gpu.grouped_linear(device_x,gpu_payloads,'gate_proj')
            up=self.gpu.grouped_linear(device_x,gpu_payloads,'up_proj')
            if architecture=='glm5_next':
                gate=gate.clamp(max=7.);up=up.clamp(-7.,7.)
            activated=t.nn.functional.silu(gate)*up
        expected=self.gpu.grouped_linear(activated,gpu_payloads,'down_proj').cpu()
        t.testing.assert_close(actual,expected,atol=0,rtol=0)

    def test_gpt_original_mxfp4_ffn(self):
        self.check_architecture('gpt_oss',2880,2880)

    def test_mimo_original_mxfp4_ffn(self):
        self.check_architecture('mimo_v2',4096,2048)

    def test_glm_original_fp8_ffn(self):
        self.check_architecture('glm5_next',4096,2048)


if __name__=='__main__':
    unittest.main()
