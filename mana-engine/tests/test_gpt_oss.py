"""CPU architecture checks: sinks, MXFP4 projection layout and leased routing."""
import math
import unittest
from contextlib import contextmanager

from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel, apply_rope, attention_with_sinks, dense_names, interleaved_swiglu, rms_norm, yarn_parameters


def toy_config():
    return dict(model_type='gpt_oss', quantization_config={'quant_method':'mxfp4'},
                hidden_size=8, intermediate_size=8, head_dim=4,
                num_attention_heads=4, num_key_value_heads=2,
                num_hidden_layers=2, num_local_experts=4, num_experts_per_tok=2,
                vocab_size=31, sliding_window=2,
                layer_types=['sliding_attention','full_attention'], attention_bias=True,
                hidden_act='silu', swiglu_limit=7.0, rms_norm_eps=1e-5,
                rope_theta=150000., max_position_embeddings=32,
                rope_scaling=dict(rope_type='yarn', factor=32., beta_fast=32.,
                                  beta_slow=1., original_max_position_embeddings=4096,
                                  truncate=False))


class TinyStore:
    """In-memory BF16 matrices stand in for the store's already tested decoder."""
    def __init__(self, torch):
        self.torch, self.device, self.config = torch, torch.device('cpu'), toy_config()
        self.weights, self.experts, self.calls = {}, {}, []
        self.active = 0
        self.fail = False
        t, c = torch, self.config
        t.manual_seed(419)
        def weight(shape):
            return (t.randn(shape)*.1).to(t.bfloat16)
        self.weights['model.embed_tokens.weight'] = weight((31,8))
        self.weights['lm_head.weight'] = weight((31,8))
        self.weights['model.norm.weight'] = t.ones(8,dtype=t.bfloat16)
        for layer in range(2):
            base = 'model.layers.%d.'%layer
            for name in ('input_layernorm.weight','post_attention_layernorm.weight'):
                self.weights[base+name] = t.ones(8,dtype=t.bfloat16)
            self.weights[base+'self_attn.sinks'] = weight((4,))
            for name, shape in [('q_proj',(16,8)),('k_proj',(8,8)),('v_proj',(8,8)),('o_proj',(8,16))]:
                self.weights[base+'self_attn.'+name+'.weight'] = weight(shape)
                self.weights[base+'self_attn.'+name+'.bias'] = weight((shape[0],))
            self.weights[base+'mlp.router.weight'] = t.zeros((4,8),dtype=t.bfloat16)
            self.weights[base+'mlp.router.bias'] = t.tensor([2.,1.,0.,-1.],dtype=t.bfloat16)
            for expert in range(4):
                self.experts[layer,expert] = dict(gate_up_proj_blocks=t.zeros((16,4),dtype=t.uint8),
                    gate_up_proj_scales=None, gate_up_proj_bias=weight((16,)),
                    down_proj_blocks=t.zeros((8,4),dtype=t.uint8), down_proj_scales=None,
                    down_proj_bias=weight((8,)), gate_up_proj_decoded=weight((16,8)),
                    down_proj_decoded=weight((8,8)))

    def tensor(self, name):
        return self.weights[name]

    def linear(self, x, name, weights=None):
        if weights is None:
            return self.torch.nn.functional.linear(x,self.weights[name+'.weight'],self.weights.get(name+'.bias'))
        if self.active != 1:
            raise AssertionError('expert weight computation escaped its lease')
        return self.torch.nn.functional.linear(x,weights[name+'_decoded'])+weights[name+'_bias']

    @contextmanager
    def expert(self, layer, expert):
        self.calls.append((layer,expert))
        self.active += 1
        try:
            if self.fail:
                raise RuntimeError('injected read failure')
            yield self.experts[layer,expert]
        finally:
            self.active -= 1

    def dequant_mxfp4(self, blocks, scales):
        if self.active != 1:
            raise AssertionError('expert weight computation escaped its lease')
        return blocks


class GptOssArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        cls.torch = load_torch()
        cls.torch.set_num_threads(2)

    def test_interleaving_gate_negative_tail_and_extra_up_bias(self):
        t = self.torch
        x = t.tensor([[-9., 100., 100., -100., 1., 0.]])
        actual = interleaved_swiglu(x, t)
        expected = t.tensor([[-9/(1+math.exp(1.702*9))*8,
                              7/(1+math.exp(-1.702*7))*(-6),
                              1/(1+math.exp(-1.702))]])
        t.testing.assert_close(actual,expected)

    def test_sink_is_extra_softmax_probability_not_value_or_bias(self):
        t = self.torch
        q = t.zeros(1,4,4)
        k = t.zeros(3,2,4)
        v = t.tensor([1.,2.,900.])[:,None,None].expand(3,2,4).clone()
        sinks = t.zeros(4)
        # Query at position1: two visible values and a zero-value sink.
        actual = attention_with_sinks(q,k,v,sinks,1,0,0,t)
        t.testing.assert_close(actual,t.ones(1,16))
        # A one-token window retains only current value2; sink halves it.
        actual = attention_with_sinks(q,k,v,sinks,1,0,1,t)
        t.testing.assert_close(actual,t.ones(1,16))
        sink_large = attention_with_sinks(q,k,v,t.full((4,),20.),1,0,0,t)
        self.assertLess(sink_large.abs().max().item(),1e-7)

    def test_grouped_attention_matches_explicit_head_expansion(self):
        t = self.torch
        t.manual_seed(73)
        q,k,v=t.randn(3,4,4),t.randn(7,2,4),t.randn(7,2,4)
        sink=t.randn(4)
        actual=attention_with_sinks(q,k,v,sink,4,0,3,t,query_tile=2)
        kk=k.repeat_interleave(2,dim=1).permute(1,2,0)
        vv=v.repeat_interleave(2,dim=1).transpose(0,1)
        scores=(q.transpose(0,1)@kk)/2
        mask=t.stack([(t.arange(7)<=p)&(t.arange(7)>p-3) for p in range(4,7)])
        scores=scores.masked_fill(~mask[None],-float('inf'))
        scores=t.cat((scores,sink[:,None,None].expand(-1,3,1)),dim=-1)
        expected=(scores.softmax(-1)[...,:-1]@vv).transpose(0,1).reshape(3,16)
        t.testing.assert_close(actual,expected)

    def test_yarn_uses_fractional_boundaries_and_concentration(self):
        t = self.torch
        c=toy_config();c['head_dim']=64
        inv,scale=yarn_parameters(c,t,'cpu')
        expected=[]
        low=32*math.log(4096/(32*2*math.pi))/math.log(150000)
        high=32*math.log(4096/(2*math.pi))/math.log(150000)
        for i in range(32):
            ramp=min(1.,max(0.,(i-low)/(high-low)))
            expected.append(150000**(-i/32)*(1-ramp+ramp/32))
        t.testing.assert_close(inv,t.tensor(expected),atol=1e-8,rtol=1e-6)
        self.assertAlmostEqual(scale,1+.1*math.log(32))
        x=t.randn(2,3,64)
        angle=t.arange(2)[:,None]*inv
        rotated=apply_rope(x,angle.cos()*scale,angle.sin()*scale,t)
        t.testing.assert_close(rotated.square().sum(-1),x.square().sum(-1)*scale**2)

    def test_norm_scales_before_bfloat_rounding(self):
        t=self.torch;t.manual_seed(18)
        x=t.randn(4,8).to(t.bfloat16);weight=t.randn(8).to(t.bfloat16)
        expected=(x.float()*t.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-5)*weight.float()).to(t.bfloat16)
        self.assertTrue(t.equal(rms_norm(x,weight,1e-5,t),expected))

    def test_full_model_prefill_decode_and_leased_expert_reuse(self):
        t=self.torch;store=TinyStore(t)
        model=GptOssModel(store.config,store,context=16)
        self.assertEqual(set(dense_names(store.config)),set(store.weights))
        chunk=model.forward([1,2,3,4],all_logits=True)
        self.assertEqual(store.calls,[(0,0),(0,1),(1,0),(1,1)])
        self.assertEqual(store.active,0)
        self.assertEqual(model.position,4)
        model.reset();store.calls.clear()
        streamed=t.cat([model.forward([token]) for token in [1,2,3,4]])
        t.testing.assert_close(chunk,streamed,atol=.008,rtol=.03)
        self.assertTrue(t.equal(chunk.argmax(-1),streamed.argmax(-1)))
        self.assertEqual(len(store.calls),16)

    def test_last_logit_default_and_larger_prefill_chunk(self):
        t=self.torch;store=TinyStore(t)
        store.config['max_position_embeddings']=2048
        model=GptOssModel(store.config,store,context=1024)
        ids=[1,2,3,4]*256
        last=model.forward(ids)
        self.assertEqual(tuple(last.shape),(1,31))
        self.assertEqual(model.position,1024)
        model.reset()
        whole=model.forward(ids,all_logits=True)
        self.assertEqual(tuple(whole.shape),(1024,31))
        self.assertTrue(t.equal(last,whole[-1:]))

    def test_truncate_overwrites_rejected_suffix_and_read_failure_keeps_length(self):
        t=self.torch;store=TinyStore(t);model=GptOssModel(store.config,store,context=16)
        model.forward([1,2]);model.forward([3,4,5]);model.truncate(2)
        altered=model.forward([9,8])
        model.reset();model.forward([1,2]);clean=model.forward([9,8])
        self.assertTrue(t.equal(altered,clean))
        position=model.position;store.fail=True
        with self.assertRaisesRegex(RuntimeError,'injected'):
            model.forward([6])
        self.assertEqual(model.position,position)
        self.assertEqual(store.active,0)
        store.fail=False
        recovered=model.forward([6])
        model.reset();model.forward([1,2]);model.forward([9,8]);expected=model.forward([6])
        self.assertTrue(t.equal(recovered,expected))
        model.close()
        with self.assertRaisesRegex(RuntimeError,'closed'):
            model.forward([1])


if __name__=='__main__':
    unittest.main()
