"""GLM original next-token layer; independent state, shared bounded weight store.

Math follows llama.cpp glm5-next.cpp build_graph_mtp: post-norm target hidden,
[normalized embedding, normalized hidden], ordinary residual DSA and MoE.
The draft never changes which target-model experts are evaluated.
"""
import re
from mana_engine.adapters.glm.glm_flash import GlmFlashModel, PREFIX


def add_mtp_weights(index):
    c = index.text_config
    if index.architecture != 'glm5_next' or int(c.get('num_nextn_predict_layers',0)) != 1:
        raise ValueError('GLM MTP requires exactly one released next-token layer')
    layer = int(c['num_hidden_layers'])
    prefix = f'{PREFIX}.layers.{layer}.'
    names = [n for n in index.tensors if n.startswith(prefix) and '.experts.' not in n
             and not n.endswith('.weight_scale_inv') and not n.endswith('.weight_scale')]
    required = [prefix+n+'.weight' for n in ('eh_proj','enorm','hnorm','shared_head.norm')]
    if not set(required).issubset(names): raise ValueError('GLM next-token weights are missing')
    groups = {}
    for name, tensor in index.tensors.items():
        match = re.fullmatch(re.escape(prefix)+r'mlp\.experts\.(\d+)\.(.+)',name)
        if match:groups.setdefault((layer,int(match[1])),{})[match[2]] = tensor
    if len(groups)!=int(c['n_routed_experts']): raise ValueError('incomplete GLM MTP experts')
    for group in groups.values():
        if not all(role+'.weight' in group for role in ('gate_proj','up_proj','down_proj')):
            raise ValueError('incomplete GLM MTP projection')
    index.groups.update(groups)
    return names


class GlmMtpDraft:
    _norm=GlmFlashModel._norm
    _latent_write=GlmFlashModel._latent_write
    _latent_read=GlmFlashModel._latent_read
    _index_rows=GlmFlashModel._index_rows
    _dsa=GlmFlashModel._dsa
    _mlp=GlmFlashModel._mlp
    _router=GlmFlashModel._router
    _moe=GlmFlashModel._moe

    def __init__(self, target):
        for name in ('store','torch','device','dtype','config','eps','pool_size','index_dim',
                     'context','workspace_limit','expanded_kv_limit','dsa_prefill_batch'):
            setattr(self,name,getattr(target,name))
        self.verify_state=None
        self.latent_device='gpu'
        self.latent_kernels=None
        self.layer=int(self.config['num_hidden_layers'])
        self.prefix=f'{PREFIX}.layers.{self.layer}'
        t,c=self.torch,self.config
        self.states={self.layer:dict(
            latent=t.empty((self.context,int(c['kv_lora_rank'])),device=self.device,dtype=self.dtype),
            pooled=t.empty(((self.context+self.pool_size-1)//self.pool_size,self.index_dim),device=self.device,dtype=self.dtype),
            keys=t.empty((self.pool_size,self.index_dim),device=self.device,dtype=self.dtype),
            gates=t.empty((self.pool_size,self.index_dim),device=self.device,dtype=self.dtype))}
        self.position=0

    def forward(self, hidden, tokens, logits=True):
        t,p=self.torch,self.prefix
        if len(tokens)!=len(hidden) or not len(tokens) or self.position+len(tokens)>self.context:
            raise ValueError('invalid GLM MTP inputs/capacity')
        with t.inference_mode():
            ids=t.as_tensor(tokens,device=self.device,dtype=t.long)
            e=self.store.tensor(PREFIX+'.embed_tokens.weight').index_select(0,ids)
            x=self.store.linear(t.cat([self._norm(e,p+'.enorm.weight'),
                self._norm(hidden,p+'.hnorm.weight')],dim=-1),p+'.eh_proj')
            x=x+self._dsa(self._norm(x,p+'.input_layernorm.weight'),self.layer,p+'.self_attn')
            x=x+self._moe(self._norm(x,p+'.post_attention_layernorm.weight'),self.layer,p+'.mlp')
            h=self._norm(x,p+'.shared_head.norm.weight')
            self.position+=len(tokens)
            return self.store.linear(h,'lm_head').float() if logits else h

    def reset(self):
        self.position=0
