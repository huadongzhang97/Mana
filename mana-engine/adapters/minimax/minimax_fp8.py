"""MiniMax M2 original FP8 adapter on the shared native full-attention executor.

Equations and names are checked against the checkpoint's modeling_minimax_m2.py.
Only storage names are canonicalized; original tensor bytes and scales are kept.
The family-1 executor supplies plain SiLU expert math, full GQA, and partial RoPE.
"""
import re
from mana_engine.adapters.mimo.mimo import MiMoModel, required_dense_names as base_dense_names, kv_bytes, prefix_bytes

def normalized_config(config):
    c=dict(config)
    if (c.get('model_type')!='minimax_m2' or c.get('hidden_act')!='silu'
        or c.get('qk_norm_type')!='per_layer' or not c.get('use_qk_norm')
        or c.get('scoring_func')!='sigmoid' or c.get('shared_intermediate_size',0)!=0
        or any(x!=1 for x in c.get('attn_type_list',[]))):
        raise ValueError('unsupported MiniMax attention/router configuration')
    q=c.get('quantization_config',{})
    if q.get('quant_method')!='fp8' or q.get('weight_block_size')!=[128,128]:
        raise ValueError('MiniMax adapter requires original 128x128 block FP8')
    c.update(n_routed_experts=c['num_local_experts'],moe_intermediate_size=c['intermediate_size'],
        hybrid_layer_pattern=[0]*c['num_hidden_layers'],moe_layer_freq=[1]*c['num_hidden_layers'],
        layernorm_epsilon=c['rms_norm_eps'],partial_rotary_factor=c['rotary_dim']/c['head_dim'],
        attention_projection_layout='split',attention_bias=False,n_group=1,norm_topk_prob=True,expert_accumulation='bf16_step')
    return c

def canonical_name(name):
    name=name.replace('.block_sparse_moe.','.mlp.')
    name=name.replace('.mlp.e_score_correction_bias','.mlp.gate.e_score_correction_bias')
    return re.sub(r'(\.experts\.\d+)\.(w[123])\.',lambda m:m[1]+'.'+
                  {'w1':'gate_proj','w2':'down_proj','w3':'up_proj'}[m[2]]+'.',name)

def required_dense_names(config):
    names=base_dense_names(config)
    for layer in range(config['num_hidden_layers']):
        names.extend('model.layers.%d.self_attn.%s_norm.weight'%(layer,q) for q in ('q','k'))
    return names

class MiniMaxFP8Model(MiMoModel):
    def normalize_qk(self,q,k,layer):
        prefix='model.layers.%d.self_attn.'%layer
        return self._norm(q,self.store.tensor(prefix+'q_norm.weight')),self._norm(k,self.store.tensor(prefix+'k_norm.weight'))

    def _route(self,x,layer):
        prefix='model.layers.%d.mlp.gate.'%layer
        # The official router GEMM is in input dtype, sigmoid/selection in FP32.
        logits=self.store.linear(x,prefix[:-1])
        scores=logits.float().sigmoid()
        choices=scores+self.store.tensor(prefix+'e_score_correction_bias')
        ids=choices.topk(self.config['num_experts_per_tok'],dim=-1,sorted=False).indices
        weights=scores.gather(1,ids)
        weights=weights/weights.sum(-1,keepdim=True)
        # Native descriptors store FP32 weights; retain the checkpoint's BF16 rounding.
        return ids,weights.to(logits.dtype).float()
