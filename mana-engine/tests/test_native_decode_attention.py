from mana_engine.layout import native_artifact_path, project_path
import ctypes,unittest
from pathlib import Path
from mana_engine.core.weight_runtime import load_torch
from mana_engine.backends.shared.compiled_decoder import address

t=load_torch()
@unittest.skipUnless(t.cuda.is_available(),'CUDA required')
class NativeAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        t.ops.load_library(str(native_artifact_path('build/hf/decode_runtime.dll')))
        cls.dll=ctypes.CDLL(str(native_artifact_path('build/hf/decode_device.dll')))
        cls.pointer=address(cls.dll.tm_f32_attention)
    @t.inference_mode()
    def test_tile_boundaries_groups_and_stable_softmax(self):
        t.manual_seed(817)
        for n,h,kh,d in [(1,12,4,64),(127,48,8,128),(128,48,8,128),(129,48,8,128),(513,8,1,256),(4096,48,8,128)]:
            for scale in (.3,3.):
                q=t.randn(1,h,d,device='cuda')*scale
                k=t.randn(kh,n+17,d,device='cuda')*scale;v=t.randn_like(k)
                expected=t.nn.functional.scaled_dot_product_attention(q.reshape(kh,h//kh,1,d),
                    k[:,:n].unsqueeze(1).expand(-1,h//kh,-1,-1),v[:,:n].unsqueeze(1).expand(-1,h//kh,-1,-1)).reshape(1,-1)
                actual=t.ops.mana_engine_decode.f32_attention(q,k,v,n,self.pointer)
                self.assertTrue(t.isfinite(actual).all())
                self.assertLess(float((actual-expected).norm()/expected.norm()),1e-5)
                self.assertLess(float((actual-expected).abs().max()),3e-5)
                # Back-to-back calls must not reuse live output/scratch storage.
                saved=actual.clone()
                t.ops.mana_engine_decode.f32_attention(q*.5,k,v,n,self.pointer)
                t.testing.assert_close(actual,saved,atol=0,rtol=0)
    def test_invalid_geometry(self):
        q=t.zeros(1,8,128,device='cuda');k=t.zeros(2,4,128,device='cuda')
        for n in (0,5):
            with self.assertRaisesRegex(RuntimeError,'geometry'):
                t.ops.mana_engine_decode.f32_attention(q,k,k,n,self.pointer)
if __name__=='__main__':unittest.main()
