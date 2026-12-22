"""Native GQA views must preserve independent-head attention exactly."""
from mana_engine.layout import native_artifact_path, project_path
import unittest
from types import SimpleNamespace
from pathlib import Path
from mana_engine.core.weight_runtime import load_torch
t=load_torch()

@unittest.skipUnless(t.cuda.is_available(),'CUDA required')
class GqaViewsTests(unittest.TestCase):
    @t.inference_mode()
    def test_ratios_and_prefix_lengths(self):
        t.ops.load_library(str(native_artifact_path('build/hf/decode_runtime.dll').resolve()))
        from mana_engine.backends.shared.compiled_decode_program import DecodeProgram
        t.manual_seed(520)
        for kh,groups,dim in ((1,1,64),(2,2,64),(8,6,128)):
            for length in (1,17,256,2048):
                kv=t.randn(1,2,kh,length,dim,device='cuda')*.2
                model=SimpleNamespace(geometry=[[kh*groups,kh,dim,dim,0]],position=length-1,kv=kv,gqa_broadcast=False,native_attention=False)
                q=t.randn(1,kh*groups,dim,device='cuda')*.1;k=t.randn(1,kh,dim,device='cuda')*.1;v=t.randn_like(k)
                expected=DecodeProgram.minimax_attention(model,0,q,k,v)
                model.gqa_broadcast=True
                actual=DecodeProgram.minimax_attention(model,0,q,k,v)
                t.testing.assert_close(actual,expected,atol=0,rtol=0)
if __name__=='__main__':unittest.main()
