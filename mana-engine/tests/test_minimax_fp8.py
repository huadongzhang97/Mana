"""CPU-only contracts for MiniMax's FP8 adapter and shared template handling."""
import unittest
from types import SimpleNamespace
from mana_engine.adapters.minimax.minimax_fp8 import normalized_config,canonical_name,required_dense_names,MiniMaxFP8Model
from mana_engine.backends.deepseek41.runtime import render_prompt
from mana_engine.core.weight_runtime import load_torch

def config():
 return normalized_config(dict(model_type='minimax_m2',hidden_act='silu',qk_norm_type='per_layer',use_qk_norm=True,
  scoring_func='sigmoid',shared_intermediate_size=0,attn_type_list=[1],quantization_config=dict(quant_method='fp8',weight_block_size=[128,128]),
  num_local_experts=4,intermediate_size=8,num_hidden_layers=1,rms_norm_eps=1e-6,rotary_dim=4,head_dim=4,hidden_size=8,
  num_attention_heads=4,num_key_value_heads=2,num_experts_per_tok=2,rope_theta=10000,max_position_embeddings=64))

class MiniMaxFP8Tests(unittest.TestCase):
 def test_storage_aliases_preserve_roles(self):
  self.assertEqual(canonical_name('model.layers.2.block_sparse_moe.experts.19.w2.weight_scale_inv'),'model.layers.2.mlp.experts.19.down_proj.weight_scale_inv')
  self.assertEqual(canonical_name('model.layers.0.block_sparse_moe.e_score_correction_bias'),'model.layers.0.mlp.gate.e_score_correction_bias')
  self.assertEqual(canonical_name('model.layers.0.self_attn.q_norm.weight'),'model.layers.0.self_attn.q_norm.weight')
 def test_configuration_fails_closed(self):
  c=config();c['qk_norm_type']='per_head'
  with self.assertRaises(ValueError):normalized_config(c)
  self.assertIn('model.layers.0.self_attn.k_norm.weight',required_dense_names(config()))
 def test_qk_norm_is_over_flat_projection_not_per_head(self):
  t=load_torch();m=object.__new__(MiniMaxFP8Model);m.torch=t;m.config=config()
  weights={'model.layers.0.self_attn.q_norm.weight':t.linspace(.5,1.5,16).bfloat16(),
           'model.layers.0.self_attn.k_norm.weight':t.linspace(.6,1.6,8).bfloat16()}
  m.store=SimpleNamespace(tensor=lambda name:weights[name])
  q=t.arange(32).reshape(2,16).bfloat16();k=t.arange(16).reshape(2,8).bfloat16()
  a,b=m.normalize_qk(q,k,0)
  for x,y,key in [(q,a,'q'),(k,b,'k')]:
   expected=(x.float()*t.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)).bfloat16()*weights['model.layers.0.self_attn.'+key+'_norm.weight']
   self.assertTrue(t.equal(y,expected))
 def test_router_matches_official_bf16_rounding_and_bias_semantics(self):
  t=load_torch();m=object.__new__(MiniMaxFP8Model);m.torch=t;m.config=config()
  logits=t.tensor([[.1,-.2,1.3,-2.1],[1.1,.9,-.6,.2]],dtype=t.bfloat16)
  bias=t.tensor([0.,1.,0.,0.],dtype=t.bfloat16)
  m.store=SimpleNamespace(linear=lambda x,name:logits,tensor=lambda name:bias)
  ids,weights=m._route(t.zeros((2,8),dtype=t.bfloat16),0)
  scores=logits.float().sigmoid();expected=(scores+bias).topk(2,dim=-1,sorted=False).indices
  w=scores.gather(1,expected);w=(w/w.sum(-1,keepdim=True)).bfloat16().float()
  self.assertTrue(t.equal(ids,expected));self.assertTrue(t.equal(weights,w))
 def test_generic_template_time_tools_and_full_conversation(self):
  index=SimpleNamespace(meta={'tokenizer.chat_template':"{{ strftime_now('%Y') }} {{ messages[0].content }} {{ messages[1].content }} {{ tools }}",'tokenizer.ggml.tokens':[]})
  value=render_prompt(index,'unused',messages=[dict(role='system',content='system'),dict(role='user',content='question')])
  self.assertIn('system question None',value)
if __name__=='__main__':unittest.main()
