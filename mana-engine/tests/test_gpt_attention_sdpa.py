"""Tiny opt-in GPU checks for the experimental sink/SDPA prototype."""
import os
import unittest
from unittest.mock import patch

from mana_engine.adapters.gpt_oss.gpt_oss import attention_with_sinks, attention_with_sinks_efficient, sink_attention_bias, GptOssModel
from mana_engine.core.weight_runtime import load_torch


class SinkAttentionAlgebraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch=load_torch()

    def test_sink_rescaling_identity_and_extreme_sink(self):
        t=self.torch;t.manual_seed(993)
        scores=t.randn(3,7,dtype=t.float64)
        values=t.randn(7,5,dtype=t.float64)
        for sink in (-1000.,-3.,0.,7.,1000.):
            sink=t.full((3,1),sink,dtype=t.float64)
            direct=t.cat((scores,sink),dim=-1).softmax(-1)[:,:-1]@values
            ordinary=scores.softmax(-1)@values
            scaled=ordinary*t.sigmoid(t.logsumexp(scores,-1,keepdim=True)-sink)
            t.testing.assert_close(scaled,direct,atol=1e-14,rtol=1e-14)

    def test_mask_absolute_positions_sliding_and_padded_stride(self):
        t=self.torch
        q=t.empty(3,4,64,dtype=t.bfloat16);k=t.empty(65,2,64,dtype=t.bfloat16)
        mask=sink_attention_bias(q,k,67,5,3,t)
        self.assertEqual(mask.stride(0),72)
        self.assertEqual(tuple(mask.shape),(3,65))
        expected=t.zeros(3,65,dtype=t.bool)
        for row in range(3):
            for col in range(65):
                expected[row,col]=67+row-3<5+col<=67+row
        self.assertTrue(t.equal(mask==0,expected))

    def test_explicit_backend_and_auto_fallback_do_not_hide_unrelated_errors(self):
        from tests.test_gpt_oss import TinyStore
        t=self.torch;store=TinyStore(t)
        model=GptOssModel(store.config,store,16)
        self.assertEqual(model.attention_backend,'eager')
        with self.assertRaisesRegex(ValueError,'requires CUDA'):
            GptOssModel(store.config,store,16,attention_backend='efficient')
        q=t.zeros(1,4,4);k=t.zeros(1,2,4);v=t.ones_like(k);s=t.zeros(4)
        model.attention_backend='efficient'
        with patch('mana_engine.adapters.gpt_oss.gpt_oss.attention_with_sinks_efficient',side_effect=RuntimeError('No kernel found to launch')):
            actual=model._attention(q,k,v,s,0,0,0)
        t.testing.assert_close(actual,t.full((1,16),.5))
        self.assertEqual(model.attention_backend,'eager')
        self.assertIn('No kernel found',model.attention_fallback_reason)
        model.attention_backend='efficient'
        with patch('mana_engine.adapters.gpt_oss.gpt_oss.attention_with_sinks_efficient',side_effect=RuntimeError('CUDA out of memory')):
            with self.assertRaisesRegex(RuntimeError,'out of memory'):
                model._attention(q,k,v,s,0,0,0)

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA')=='1','opt-in tiny CUDA probe')
    def test_cuda_efficient_matches_float_reference_for_irregular_context(self):
        t=self.torch
        if not t.cuda.is_available():self.skipTest('CUDA unavailable')
        t.manual_seed(655)
        q=t.randn(3,8,64,device='cuda',dtype=t.bfloat16)*.3
        k=t.randn(65,2,64,device='cuda',dtype=t.bfloat16)*.3
        v=t.randn_like(k);s=t.randn(8,device='cuda',dtype=t.bfloat16)
        for window in (0,3):
            with self.subTest(window=window),t.inference_mode():
                actual=attention_with_sinks_efficient(q,k,v,s,67,5,window,t)
                reference=attention_with_sinks(q.float(),k.float(),v.float(),s.float(),67,5,window,t)
                # Fused attention and output rescaling round differently from
                # eager BF16 scores; compare to independent F32 math instead.
                t.testing.assert_close(actual.float(),reference,rtol=.009,atol=.004)
                self.assertTrue(t.isfinite(actual).all())


if __name__=='__main__':unittest.main()
