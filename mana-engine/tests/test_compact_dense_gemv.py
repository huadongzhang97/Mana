import unittest
from types import SimpleNamespace
from unittest.mock import patch
from mana_engine.backends.shared.compiled_decoder import CompiledDecodeMixin
from mana_engine.backends.shared.hf_runtime import HFWeights


class DenseGemvTests(unittest.TestCase):
    def test_compiled_graph_rebuilds_for_math_policy_and_refuses_active_change(self):
        class Decoder:
            def __init__(self, model, family):
                self.compact_dense_gemv=model.store.compact_dense_gemv
                self.active=self.closed=False
            def close(self):self.closed=True
        model=CompiledDecodeMixin()
        model.store=SimpleNamespace(compact_dense_gemv=False,index=SimpleNamespace(architecture='glm5_next'))
        with patch('mana_engine.backends.shared.compiled_decoder.CompiledDecoder',Decoder):
            first=model._compiled()
            self.assertIs(first,model._compiled())
            model.store.compact_dense_gemv=True
            second=model._compiled()
            self.assertTrue(first.closed)
            self.assertIsNot(first,second)
            second.active=True;model.store.compact_dense_gemv=False
            with self.assertRaisesRegex(RuntimeError,'during native generation'):model._compiled()
            self.assertFalse(second.closed)
            second.active=False;model.close_compiled_decoder()

    def test_cuda_original_encoding_tail_and_dispatch(self):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.hf_quant import HFKernels
        t=load_torch()
        if not t.cuda.is_available():self.skipTest('CUDA required')
        kernels=HFKernels(t);t.manual_seed(73)
        for n,k in ((129,257),(4096,4096)):
            w=(t.randn(n,k,device='cuda')*.2).to(t.float8_e4m3fn)
            s=t.rand((n+127)//128,(k+127)//128,device='cuda')*.3+.1
            dense=kernels.dequant(w,s,8)
            store=HFWeights.__new__(HFWeights)
            store.torch=t;store.kernels=kernels;store.compact_dense_gemv=True
            store.index=SimpleNamespace(architecture='glm5_next',tensors={'layer.weight':None})
            store._compact_specs={'layer.weight':'scale'}
            store._load_compact_dense=lambda name:(w,s)
            reads=[]
            def tensor(name):
                reads.append(name)
                return dense if name.endswith('.weight') else bias
            store.tensor=tensor
            x=t.randn(1,k,device='cuda').bfloat16()
            actual=store.linear(x,'layer')
            t.testing.assert_close(actual,kernels.linear(x,w,s,8),rtol=0,atol=0)
            self.assertEqual(reads,[])
            for rows in (2,5):
                value=t.randn(rows,k,device='cuda').bfloat16()
                t.testing.assert_close(store.linear(value,'layer'),t.nn.functional.linear(value,dense),rtol=0,atol=0)
            bias=t.randn(n,device='cuda').bfloat16();store.index.tensors['layer.bias']=None
            t.testing.assert_close(store.linear(x,'layer'),t.nn.functional.linear(x,dense,bias),rtol=0,atol=0)
            del store.index.tensors['layer.bias'];store.compact_dense_gemv=False
            t.testing.assert_close(store.linear(x,'layer'),t.nn.functional.linear(x,dense),rtol=0,atol=0)
            store.compact_dense_gemv=True;store.index.architecture='mimo_v2'
            t.testing.assert_close(store.linear(x,'layer'),t.nn.functional.linear(x,dense),rtol=0,atol=0)

if __name__=='__main__':unittest.main()
