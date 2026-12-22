import unittest
from types import SimpleNamespace
import numpy as np
from mana_engine.adapters.qwen.fp8_weights import ple_scale_bits,encode_fp8

class OriginalFp8Tests(unittest.TestCase):
    def test_ple_global_scale_is_not_assumed_to_be_one(self):
        key='model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale'
        source=SimpleNamespace(index={key:'part'},raw=lambda _: (np.array([14673],np.uint16),'BF16'))
        bits=ple_scale_bits(source)
        self.assertEqual(bits,14673)
        value=np.array([bits<<16],np.uint32).view(np.float32)[0]
        self.assertEqual(float(value),0.00019931793212890625)
        self.assertNotEqual(value,1)
    def test_missing_or_invalid_ple_scale_is_rejected(self):
        for names,value,kind in [({},[14673],'BF16'),({'x.ngram_embedding.weight_scale':'p'},[0],'BF16'),({'x.ngram_embedding.weight_scale':'p'},[14673,14673],'BF16'),({'x.ngram_embedding.weight_scale':'p'},[14673],'F32')]:
            with self.assertRaises(ValueError):ple_scale_bits(SimpleNamespace(index=names,raw=lambda _,v=value,k=kind:(np.array(v,np.uint16),k)))
    def test_product_expert_storage_preserves_every_block(self):
        raw=(np.arange(256*384)%126).astype(np.uint8).reshape(256,384)
        scale=np.array([[0x3911,0x3922,0x3933],[0x3944,0x3955,0x3966]],np.uint16)
        out=encode_fp8(raw,scale)
        np.testing.assert_array_equal(out[:,:,:128].reshape(raw.shape),raw)
        np.testing.assert_array_equal(out[:,:,128:].copy().view('<u2').reshape(256,3),np.repeat(scale,128,0))
