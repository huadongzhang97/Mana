from mana_engine.layout import native_artifact_path, project_path
import unittest
from pathlib import Path
from types import SimpleNamespace


class CompactDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (native_artifact_path('build/deepseek/quant_cuda.dll')).exists():
            raise unittest.SkipTest('DeepSeek kernels not built')
        from mana_engine.core.weight_runtime import load_torch
        cls.t=load_torch()
        if not cls.t.cuda.is_available():raise unittest.SkipTest('CUDA unavailable')
        from mana_engine.adapters.deepseek.deepseek_ops import DeepSeekKernels
        cls.k=DeepSeekKernels()

    def fixture(self):
        from mana_engine.core.weights import Quantization, TensorLayout, WeightGroup
        t=self.t;t.manual_seed(41891);h,f=256,128;tensors=[];pos=0
        # Deliberately noncanonical physical tensor order.
        for role in ('w2','w3','w1'):
            n,c=(h,f) if role=='w2' else (f,h)
            for suffix,shape,size in [('weight',(n,c),n*c//2),('scale',(n,c//32),n*c//32)]:
                tensors.append(TensorLayout(role+'.'+suffix,'fixture',pos,size,size,shape,
                    Quantization('deepseek-mxfp4','uint8',32)));pos+=size
        block=WeightGroup('fixture','expert',0,7,tuple(tensors),pos,pos,'deepseek-v4-weighted-clipped-swiglu').block(0)
        arena=t.randint(0,256,(7,pos),device='cuda',dtype=t.uint8);offset=0
        for tensor in block.tensors:
            if tensor.role.endswith('.scale'):arena[:,offset:offset+tensor.nbytes].random_(119,124)
            offset+=tensor.nbytes
        return block,arena,t.randn(1,h,device='cuda').bfloat16(),t.rand(1,6,device='cuda')

    def test_rank_permutations_counts_and_workspace_reuse(self):
        from mana_engine.backends.deepseek.deepseek_decode import CompactExperts
        block,arena,x,weights=self.fixture();t=self.t
        for limit in (0.,1.5):
            plan=CompactExperts(t,self.k,arena,block,6,limit)
            for slots,ranks in [([5,0,4,2,6,1],[2,5,0,3,1,4]),([3],[4]),([1,6,3],[5,0,2])]*2:
                expected=self.k.experts(arena,slots,block,x,weights[:,ranks].contiguous(),limit)
                actual=plan.run(slots,ranks,x,weights)
                self.assertTrue(t.equal(actual,expected))

    def test_rejects_invalid_inputs_before_submission(self):
        from mana_engine.backends.deepseek.deepseek_decode import CompactExperts
        block,arena,x,weights=self.fixture();t=self.t
        plan=CompactExperts(t,self.k,arena,block,6,1.5)
        for slots,ranks,a,w in [([],[],x,weights),([7],[0],x,weights),([0],[6],x,weights),
                               ([0],[0],x.float(),weights),([0],[0],x,weights.bfloat16())]:
            with self.assertRaises(ValueError):plan.run(slots,ranks,a,w)
        with t.cuda.stream(t.cuda.Stream()):
            with self.assertRaisesRegex(ValueError,'stream'):plan.run([0],[0],x,weights)

    def test_forced_eviction_keeps_weights_leased_until_completion(self):
        import weakref
        from mana_engine.backends.deepseek.deepseek_decode import DeepSeekDecode
        from mana_engine.backends.minimax.minimax_runtime import ExpertArena
        from mana_engine.core.budget import BudgetManager
        block,source,x,weights=self.fixture();t=self.t;stride=source.shape[1]
        arena=ExpertArena(t,BudgetManager(0,3*stride,'test'),'gpu',3*stride,stride,'frequency')
        arena_tensor=weakref.ref(arena.data)
        def acquire(layer,expert):
            def load(destination):destination.copy_(source[expert]);return block
            return block,arena.acquire((layer,expert),load)
        store=SimpleNamespace(gpu=arena,acquire=acquire)
        pipeline=DeepSeekDecode(store,self.k,t,block,2,1.5)
        try:
            for layer in range(12):
                experts=[layer%7,(layer+3)%7];ranks=[4,1]
                expected=self.k.experts(source,experts,block,x,weights[:,ranks].contiguous(),1.5)
                actual=pipeline.run(layer,experts,block,x,weights,ranks)
                self.assertTrue(t.equal(actual,expected));self.assertLessEqual(arena.cache.used,3*stride)
            self.assertGreater(arena.cache.evictions,0)
        finally:pipeline.close();arena.close()
        self.assertIsNone(arena_tensor())


if __name__=='__main__':unittest.main()
