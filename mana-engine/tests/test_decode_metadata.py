"""Keep expert routing/accumulation identical when coalescing CUDA indices."""
from concurrent.futures import Future
from types import SimpleNamespace
import unittest


class DecodeMetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        cls.t=load_torch()
        if not cls.t.cuda.is_available():raise unittest.SkipTest('CUDA unavailable')

    def test_batched_expert_gather_and_ordered_accumulation(self):
        from mana_engine.adapters.deepseek.deepseek import DeepSeekModel
        from mana_engine.core.execution import WeightLease
        t=self.t;t.manual_seed(320)
        model=object.__new__(DeepSeekModel);model.torch=t;model.execution='optimized'
        model.trace=False;model.progress=None;model.kernels=SimpleNamespace(reference=False)
        released=[]
        model.store=SimpleNamespace(acquire=lambda layer,e:(e,WeightLease(e,lambda:released.append(e))),
                                    gpu=SimpleNamespace(cache=SimpleNamespace()))
        class Executor:
            asynchronous=False
            def supports(self,*args):return True
            def submit(self,block,value,inputs,device):
                x,w=inputs;f=Future();out=(x.float()*(block+1)*w).bfloat16()
                t.cuda.synchronize();f.set_result(out);return f
        model.executor=Executor()
        x=t.randn(5,128,device='cuda').bfloat16()
        ids=t.tensor([[4,1,3],[2,4,0],[3,0,1],[1,2,3],[0,3,4]],device='cuda')
        w=t.rand(5,3,device='cuda');expected=t.zeros_like(x,dtype=t.float32)
        for e in range(5):
            rows,ranks=t.where(ids==e)
            expected[rows]+=(x[rows].float()*(e+1)*w[rows,ranks,None]).bfloat16()
        actual=model._experts(0,x,w,ids)
        self.assertTrue(t.equal(actual,expected));self.assertEqual(released,list(range(5)))

    def test_native_hadamard_preserves_float_butterflies(self):
        from mana_engine.adapters.deepseek.deepseek_ops import DeepSeekKernels, install, hadamard
        t=self.t;k=DeepSeekKernels();install(k);t.manual_seed(321)
        for width in (1,16,32,128,512,1024):
            x=t.randn(7,width*2,device='cuda').bfloat16()[:,::2]
            y=x.float();step=1
            while step<width:
                v=y.reshape(7,-1,2,step);a,b=v[...,0,:],v[...,1,:]
                y=t.stack((a+b,a-b),-2).reshape(x.shape);step*=2
            self.assertTrue(t.equal(hadamard(x),(y*width**-.5).bfloat16()),width)

    def test_norm_preserves_original_variance_and_rounding(self):
        from mana_engine.adapters.deepseek.deepseek_ops import DeepSeekKernels, install, rms_norm
        t=self.t;k=DeepSeekKernels();install(k);t.manual_seed(952)
        for shape in ((1,1,4096),(1,15,1024),(1,4,512),(1,1,128)):
            x=(t.randn(shape,device='cuda')*2).bfloat16();weight=t.randn(shape[-1],device='cuda');xf=x.float()
            expected=(weight*(xf*t.rsqrt(xf.square().mean(-1,keepdim=True)+1e-6))).bfloat16()
            self.assertTrue(t.equal(rms_norm(x,weight,1e-6),expected),shape)


if __name__=='__main__':unittest.main()
