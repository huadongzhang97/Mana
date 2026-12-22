import unittest

import numpy as np

from mana_engine.adapters.qwen.fp8_weights import encode_fp8
from mana_engine.core.weight_adapters import NativeExpertIndex, NativeExpertRow


class Fp8Tests(unittest.TestCase):
    def test_preserves_codes_and_each_original_block_scale(self):
        x=(np.arange(256*256,dtype=np.uint32)%126).astype(np.uint8).reshape(256,256)
        scales=np.array([[0x3c00,0x3c80],[0x3d00,0x3d80]],dtype=np.uint16)
        y=encode_fp8(x,scales)
        self.assertTrue(np.array_equal(y[:,:,:128].reshape(x.shape),x))
        expanded=y[:,:,128:].copy().view('<u2').reshape(256,2)
        for r in range(256):self.assertTrue(np.array_equal(expanded[r],scales[r//128]))
        x[0,0]=127
        with self.assertRaisesRegex(ValueError,'non-finite'):encode_fp8(x,scales)
        with self.assertRaisesRegex(ValueError,'geometry'):encode_fp8(x[:128],scales)

    def test_interleaved_expert_offsets_do_not_overlap_next_role(self):
        per=640*2560//128*130;blob=3*per
        index=NativeExpertIndex(512,(NativeExpertRow(0,1001,1001,0,blob,0,per,per*2,'pack/experts.bin'),))
        d=index.descriptor('target-dense.gguf','official-FP8',2560,640,interleaved=True)
        g=d.groups[0]
        self.assertEqual(g.device_bytes,blob)
        for i,t in enumerate(g.tensors):
            self.assertEqual(t.offset,i*per)
            self.assertEqual(t.stride,blob)
            self.assertEqual(t.nbytes,per)

if __name__=='__main__':unittest.main()

