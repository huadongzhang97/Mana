"""MiniMax QK-normalization capture and complete native token/state equivalence."""
import unittest
from tests import test_compiled_decoder as fixtures
DenseDecoder,t=fixtures.DenseDecoder,fixtures.t
from mana_engine.adapters.minimax.minimax_fp8 import MiniMaxFP8Model

@unittest.skipUnless(t.cuda.is_available(),'CUDA required')
class MiniMaxFP8GraphTests(unittest.TestCase):
    def fixture(self):
        model=fixtures.CompiledControlTests().models(1)
        model.__class__=MiniMaxFP8Model
        model._inv_freq.pop(True,None)
        model.config.update(hybrid_layer_pattern=[0,0],attention_projection_layout='split',
            attention_value_scale=None,add_full_attention_sink_bias=False,add_swa_attention_sink_bias=False)
        for layer in range(2):
            prefix='model.layers.%d.self_attn.'%layer
            q,k,v=model.store.weights.pop(prefix+'qkv_proj.weight').split((16,8,8),dim=0)
            for name,value in zip(('q','k','v'),(q,k,v)):
                model.store.weights[prefix+name+'_proj.weight']=value.contiguous()
            model.store.weights[prefix+'q_norm.weight']=t.linspace(.7,1.3,16,device='cuda').bfloat16()
            model.store.weights[prefix+'k_norm.weight']=t.linspace(.8,1.2,8,device='cuda').bfloat16()
        return model

    @t.inference_mode()
    def test_native_generation_retains_qk_norm_and_prefix(self):
        reference,actual=self.fixture(),self.fixture();owner=None
        try:
            expected=reference.forward([1,7,4]);logits=actual.forward([1,7,4])
            t.testing.assert_close(logits,expected,atol=0,rtol=0)
            snapshot=actual.save_prefix();owner=DenseDecoder(actual,1);actual._compiled_decoder=owner
            self.assertNotIn('prim::PythonOp',str(owner.program.run.inlined_graph))
            ids=[]
            for i in range(8):
                token=int(expected.argmax(-1).item());ids.append(token)
                if i<7:expected=reference.forward([token])
            result=owner.generate(logits,8)
            self.assertEqual(result['token_ids'],ids)
            t.testing.assert_close(result['logits'].reshape(-1),expected.reshape(-1),atol=0,rtol=0)
            actual.restore_prefix(snapshot)
            self.assertEqual(owner.generate(logits,8)['token_ids'],ids)
        finally:
            if owner:owner.close();actual._compiled_decoder=None
            actual.close();reference.close()

if __name__=='__main__':unittest.main()
