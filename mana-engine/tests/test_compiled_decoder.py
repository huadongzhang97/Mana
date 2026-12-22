"""Compiled control/state tests; expert encodings have separate kernel tests."""
import unittest
from unittest.mock import patch
from mana_engine.core.weight_runtime import load_torch
from mana_engine.backends.shared.compiled_decoder import CompiledDecoder

t=load_torch()


class DenseDecoder(CompiledDecoder):
    """Only the expert store is omitted; production graphs/control are unchanged."""
    def _create_experts(self):
        c=self.model.config
        # Dense-only fixtures still configure a valid native CPU entry point;
        # the quota stays zero and no expert payload is ever executed.
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        self.cpu=HFCpuExperts(t,threads=1)
        self.store.cpu_experts=0
        self.layers,self.experts,self.topk=c['num_hidden_layers'],1,1
        self.hidden,self.middle=c['hidden_size'],1
        self.ctx=self.ops.create([self.family,self.layers,1,self.hidden,1,1,0,1,
            t.cuda.current_device(),1,1100000],[0]*5,t.full((self.layers,9),-1,dtype=t.int64),
            t.zeros(self.layers,dtype=t.int64),t.zeros(self.layers,dtype=t.int64))

    def _drain(self):
        t.cuda.synchronize()

    def _publish(self):
        table=t.zeros((self.layers,1,10),dtype=t.int64)
        self.ops.publish(self.ctx,table,table)


@unittest.skipUnless(t.cuda.is_available(),'CUDA required')
class CompiledControlTests(unittest.TestCase):
    def test_native_window_yield_preserves_generation_history(self):
        model=self.models(2);owner=None
        try:
            with t.inference_mode():
                logits=model.forward([1,7,4]);snapshot=model.save_prefix()
                owner=DenseDecoder(model,2)
                expected=owner.generate(logits,12)['token_ids']
                model.restore_prefix(snapshot)
                class Placement:
                    def __init__(self,decoder,tokens):self.windows=0
                    def observe(self,trace):pass
                    def boundary(self,remaining):self.windows+=1;return 2
                model.native_gpu_placement=True;model.native_gpu_interval=8
                with patch('mana_engine.backends.shared.online_placement.NativeOnlinePlacement',Placement):
                    actual=owner.generate(logits,12)
                self.assertEqual(actual['token_ids'],expected)
                self.assertEqual(actual['consumed_ids'],expected[:-1])
                self.assertEqual(model.position,14)
                self.assertEqual(owner.placement.windows,2)
        finally:
            if owner:owner.close()
            model.close()

    def test_wide_outputs_survive_later_graph_scratch_reuse(self):
        model=self.models(2);owner=None
        original=model._mlp
        def scratch_mlp(*args,**kwargs):
            # Model compact FP8 expansion scratch whose lifetime ends at MLP
            # return, but whose writes remain in the captured CUDA graph.
            scratch=t.empty((2048,),device='cuda',dtype=t.bfloat16)
            scratch.fill_(float('nan'))
            return original(*args,**kwargs)
        model._mlp=scratch_mlp
        try:
            with t.inference_mode():
                logits=model.forward([1,7,4]);snapshot=model.save_prefix()
                expected=model.forward([3]).clone();model.restore_prefix(snapshot)
                model.native_wide_graphs=True
                owner=DenseDecoder(model,2)
                actual=owner.consume(3).reshape_as(expected)
                t.testing.assert_close(actual,expected,atol=0,rtol=0)
        finally:
            if owner:owner.close()
            model.close()

    def test_glm_native_transaction_restores_recurrence(self):
        model=self.models(2);owner=None
        try:
            with t.inference_mode():
                model.forward([1,2,3])
                owner=DenseDecoder(model,2)
                live=[value for state in model.states.values() for name,value in state.items()
                      if name in ('conv','recurrent')]
                expected=[value.clone() for value in live]
                token=t.zeros(1,device='cuda',dtype=t.int64)
                owner.ops.graph(owner.program.checkpoint,[token])
                model.forward([2,5])
                self.assertTrue(any(not t.equal(a,b) for a,b in zip(live,expected)))
                owner.ops.graph(owner.program.rollback,[token])
                for actual,reference in zip(live,expected):
                    t.testing.assert_close(actual,reference,atol=0,rtol=0)
        finally:
            if owner:owner.close()
            model.close()

    def test_generation_owns_inference_context_and_drains_callback_error(self):
        model=self.models(2)
        owner=None
        try:
            logits=model.forward([1,2])
            owner=DenseDecoder(model,2)
            def failure(token):
                raise RuntimeError('injected delivery error')
            with self.assertRaisesRegex(RuntimeError,'injected delivery'):
                owner.generate(logits,4,on_token=failure)
            self.assertFalse(owner.active)
            model.reset()
            logits=model.forward([1,2])
            result=owner.generate(logits,3)
            self.assertEqual(len(result['token_ids']),3)
        finally:
            if owner:
                owner.close()
            model.close()

    def models(self,family):
        from mana_engine.backends.shared.hf_quant import HFKernels
        if family==1:
            from tests.test_mimo_decode_graph import fixture
            m=fixture(device='cuda',fused=True)
            m.attention_backend='efficient'
            m.config['moe_layer_freq']=[0,0]
            m.config.update(num_attention_heads=2,num_key_value_heads=1,head_dim=8,v_head_dim=8,
                swa_num_attention_heads=2,swa_num_key_value_heads=1,swa_head_dim=8,swa_v_head_dim=8)
            generator=t.Generator().manual_seed(490)
            for layer in range(2):
                p='model.layers.%d.self_attn.'%layer
                m.store.weights[p+'qkv_proj.weight']=(t.randn(32,8,generator=generator)*.1).bfloat16().cuda()
                m.store.weights[p+'o_proj.weight']=(t.randn(8,16,generator=generator)*.1).bfloat16().cuda()
            for name,value in m.store.experts[1,0].items():
                m.store.weights['model.layers.1.mlp.'+name]=value
        else:
            from tests.test_glm_flash import tiny_fixture
            from mana_engine.adapters.glm.glm_flash import GlmFlashModel
            c,s=tiny_fixture(t.bfloat16,hc_mult=4)
            c['hc_sinkhorn_iters']=20
            for layer in range(1,4):
                p='model.language_model.layers.%d.mlp.'%layer
                for name in ('gate_proj.weight','up_proj.weight','down_proj.weight'):
                    s.weights[p+name]=s.weights[p+'shared_experts.'+name]
            c['mlp_layer_types']=['dense']*4
            s.weights={n:v.cuda() for n,v in s.weights.items()}
            s.device=t.device('cuda')
            s.kernels=HFKernels(t)
            s.optimized_decode=s.fused_decode_ops=True
            s._compact_specs={}
            m=GlmFlashModel(c,s,context=24)
        return m

    def test_complete_generation_state_reset_callback_and_prefix(self):
        t.set_num_threads(1)
        for family in (1,2):
            with self.subTest(family=family),t.inference_mode():
                reference,actual=self.models(family),self.models(family)
                owner=None
                try:
                    prefix=[1,7,4]
                    expected=reference.forward(prefix)
                    logits=actual.forward(prefix)
                    t.testing.assert_close(logits,expected,atol=0,rtol=0)
                    snapshot=actual.save_prefix()
                    owner=DenseDecoder(actual,family)
                    actual.native_wide_graphs=family==2
                    actual._compiled_decoder=owner
                    self.assertNotIn('prim::PythonOp',str(owner.program.run.inlined_graph))
                    def reject_reentrant_mutation(token):
                        for operation in (lambda:actual.forward([token]),actual.save_prefix,
                                          lambda:actual.restore_prefix(snapshot),actual.reset,actual.close):
                            with self.assertRaisesRegex(RuntimeError,'active|during native'):
                                operation()
                        delivered.append(token)
                    generated=[]
                    for i in range(8):
                        token=int(expected.argmax(-1).item())
                        generated.append(token)
                        if i<7:
                            expected=reference.forward([token])
                    delivered=[]
                    result=owner.generate(logits,8,on_token=reject_reentrant_mutation)
                    self.assertEqual(result['token_ids'],generated)
                    self.assertEqual(delivered,generated)
                    t.testing.assert_close(result['logits'].reshape(-1),expected.reshape(-1),atol=0,rtol=0)
                    self.assertEqual(actual.position,reference.position)
                    if family==1:
                        t.testing.assert_close(actual.last_hidden,reference.last_hidden,atol=0,rtol=0)
                    actual.restore_prefix(snapshot)
                    self.assertEqual(actual.position,len(prefix))
                    cancelled=owner.generate(logits,8,on_token=lambda _:True)
                    self.assertEqual(len(cancelled['token_ids']),1)
                    self.assertEqual(actual.position,len(prefix))
                    actual.reset()
                    logits=actual.forward([2,3])
                    one=owner.generate(logits,3,eos=[int(logits.argmax(-1).item())])
                    self.assertEqual(len(one['token_ids']),1)
                    with self.assertRaisesRegex(ValueError,'capacity'):
                        owner.generate(logits,100)
                finally:
                    if owner:
                        owner.close()
                        actual._compiled_decoder=None
                    actual.close()
                    reference.close()


if __name__=='__main__':
    unittest.main()
