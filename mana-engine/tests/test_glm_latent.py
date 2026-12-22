import unittest
from mana_engine.core.weight_runtime import load_torch
from mana_engine.adapters.glm.glm_latent import GlmLatentKernels

torch=load_torch()
@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class LatentTests(unittest.TestCase):
    def test_device_ordered_write_and_gather(self):
        kernels=GlmLatentKernels(torch)
        bank=torch.empty((37,512),dtype=torch.bfloat16,pin_memory=True)
        x=torch.randn((19,512),device='cuda',dtype=torch.bfloat16)
        rows=torch.tensor([19,5,12,5,6],device='cuda',dtype=torch.long)
        kernels.store(bank,x,4)
        actual=kernels.gather(bank,rows)
        torch.testing.assert_close(actual,x.index_select(0,rows-4),atol=0,rtol=0)
        torch.cuda.synchronize()
        torch.testing.assert_close(bank[4:23],x.cpu(),atol=0,rtol=0)
        with self.assertRaises(ValueError):kernels.store(bank,x,30)
    def test_full_adapter_and_native_decode_match_gpu_state(self):
        from tests.test_compiled_decoder import CompiledControlTests,DenseDecoder
        reference=CompiledControlTests().models(2)
        candidate=CompiledControlTests().models(2)
        candidate.latent_device='ram'
        candidate.latent_kernels=GlmLatentKernels(torch)
        for state in candidate.states.values():
            if 'latent' in state:
                state['latent']=torch.empty(state['latent'].shape,dtype=torch.bfloat16,pin_memory=True)
        owners=[]
        try:
            with torch.inference_mode():
                a=reference.forward([1,7,4,2,9],True)
                b=candidate.forward([1,7,4,2,9],True)
                torch.testing.assert_close(a,b,atol=0,rtol=0)
                owners=[DenseDecoder(reference,2),DenseDecoder(candidate,2)]
                for token in [3,1,6,2]:
                    a,b=[owner.consume(token) for owner in owners]
                    torch.testing.assert_close(a,b,atol=0,rtol=0)
        finally:
            for owner in owners:owner.close()
            reference.close();candidate.close()

    def test_model_close_drains_pending_host_state_writes(self):
        from tests.test_compiled_decoder import CompiledControlTests
        model=CompiledControlTests().models(2)
        model.latent_device='ram';model.latent_kernels=GlmLatentKernels(torch)
        bank=torch.zeros((8,512),dtype=torch.bfloat16,pin_memory=True)
        model.states[3]['latent']=bank
        x=torch.full((1,512),7,device='cuda',dtype=torch.bfloat16)
        torch.cuda._sleep(10000000)
        model._latent_write(bank,x,7)
        model.close()
        self.assertTrue((bank[7]==7).all().item())

    def test_rejects_unpinned_or_wrong_dtype(self):
        kernels=GlmLatentKernels(torch)
        with self.assertRaises(ValueError):kernels.check_bank(torch.empty((3,4),dtype=torch.bfloat16))
        with self.assertRaises(ValueError):kernels.check_bank(torch.empty((3,4),dtype=torch.float32,pin_memory=True))
if __name__=='__main__':unittest.main()
