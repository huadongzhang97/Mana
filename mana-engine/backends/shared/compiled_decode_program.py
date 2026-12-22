"""Compiled token/layer control. All custom operators are implemented in C++.

Import after load_torch() and loading decode_runtime.dll. The Python model is
used only to construct graph segments and borrowed state before compilation.
"""
from typing import List
import torch
from torch import Tensor
from torch.nn import functional as F


class DecodeProgram(torch.nn.Module):
    __constants__ = ['family', 'layer_count', 'context', 'pool_size', 'index_topk',
                     'index_dim', 'dequant_fn', 'gemv_fn', 'latent_store_fn', 'latent_gather_fn']
    graphs: List[List[int]]
    geometry: List[List[int]]
    sparse: List[bool]
    blocked_groups: List[bool]
    keys: List[Tensor]
    values: List[Tensor]
    sinks: List[Tensor]
    latents: List[Tensor]
    index_keys: List[Tensor]
    index_gates: List[Tensor]
    pooled: List[Tensor]
    apes: List[Tensor]
    kv_weights: List[Tensor]
    kv_scales: List[Tensor]
    stage: List[Tensor]
    output_ids: List[int]

    def __init__(self, spec):
        super().__init__()
        for name in ('family','layer_count','context','pool_size','index_topk','index_dim',
                     'dequant_fn','gemv_fn','ctx','embedding','head','phase0','phase1','checkpoint','rollback',
                     'graphs','geometry','sparse','keys','values','sinks','latents',
                     'index_keys','index_gates','pooled','apes','kv_weights','kv_scales',
                     'kv','cos','sin'):
            setattr(self,name,spec[name])
        self.latent_store_fn=int(spec.get("latent_store_fn",0))
        self.latent_gather_fn=int(spec.get("latent_gather_fn",0))
        self.window_stop=0
        self.position=0
        self.wide_graphs=False
        self.transactional=False
        self.gqa_broadcast=False
        self.native_attention=False
        self.attention_fn=int(spec.get('attention_fn',0))
        self.fault_group=0
        self.resume_group=-1
        self.blocked_groups=[False for _ in range(self.layer_count)]
        self.group_x=spec['empty']
        self.pending=-1
        self.need_consume=False
        self.x=spec['empty']
        self.logits=spec['empty']
        self.last_hidden=spec['empty']
        self.stage=[]
        self.output_ids=torch.jit.annotate(List[int],[])

    @torch.jit.export
    def start(self, logits: Tensor, position: int):
        if self.pending>=0:
            raise RuntimeError('cannot overwrite an unfinished native token')
        self.logits=logits
        self.last_hidden=logits.new_empty([0])
        self.position=position
        # Mutate persistent storage explicitly: the optimized JIT can reuse
        # a constant comprehension list whose entries were changed by faults.
        for index in range(self.layer_count):
            self.blocked_groups[index]=False
        self.output_ids.clear()
        self.need_consume=False

    def mimo_attention(self, layer: int, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        heads,kh,dim,vdim,window=self.geometry[layer]
        stop=self.position+1
        if window>0:
            k=torch.cat([self.keys[layer],k],dim=1)
            v=torch.cat([self.values[layer],v],dim=1)
            keep=min(stop,window-1)
            self.keys[layer]=k[:,-keep:].clone()
            self.values[layer]=v[:,-keep:].clone()
        else:
            self.keys[layer][:,self.position:stop].copy_(k)
            self.values[layer][:,self.position:stop].copy_(v)
            k=self.keys[layer][:,:stop]
            v=self.values[layer][:,:stop]
        groups=heads//kh
        query=q.reshape(kh,groups,1,dim)
        keys=k[:,None].expand(-1,groups,-1,-1)
        values=v[:,None].expand(-1,groups,-1,-1)
        has_sink=self.sinks[layer].numel()>0
        result,lse,seed,offset=torch.ops.aten._scaled_dot_product_efficient_attention(
            query,keys,values,None,has_sink,0.0,False,scale=float(dim)**-0.5)
        if has_sink:
            sink=self.sinks[layer].reshape(kh,groups,1).float()
            result=(result.float()*torch.sigmoid(lse[...,:1]-sink)[...,None]).to(q.dtype)
        return result.permute(2,0,1,3).reshape(1,heads*vdim)

    def minimax_attention(self, layer: int, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        heads,kh,dim,vdim,window=self.geometry[layer]
        stop=self.position+1
        self.kv[layer,0,:,self.position:stop].copy_(k.transpose(0,1))
        self.kv[layer,1,:,self.position:stop].copy_(v.transpose(0,1))
        if self.native_attention and dim<=256 and stop<=1048576:
            return torch.ops.mana_engine_decode.f32_attention(q,self.kv[layer,0],self.kv[layer,1],stop,self.attention_fn)
        if self.gqa_broadcast:
            mask=torch.ones((1,stop),dtype=torch.bool,device=q.device)
            out=F.scaled_dot_product_attention(q.reshape(kh,heads//kh,1,dim),
                self.kv[layer,0,:,:stop].unsqueeze(1).expand(-1,heads//kh,-1,-1),
                self.kv[layer,1,:,:stop].unsqueeze(1).expand(-1,heads//kh,-1,-1),
                attn_mask=mask,dropout_p=0.0)
            return out.reshape(1,heads*dim)
        keys=self.kv[layer,0,:,:stop].repeat_interleave(heads//kh,dim=0)
        values=self.kv[layer,1,:,:stop].repeat_interleave(heads//kh,dim=0)
        mask=torch.ones((1,stop),dtype=torch.bool,device=q.device)
        out=F.scaled_dot_product_attention(q.transpose(0,1).unsqueeze(0),keys.unsqueeze(0),
            values.unsqueeze(0),attn_mask=mask,dropout_p=0.0)
        return out.squeeze(0).transpose(0,1).reshape(1,heads*dim)

    def dsa(self, layer: int, x: Tensor) -> Tensor:
        parts=torch.ops.mana_engine_decode.graph(self.graphs[layer][3],[x])
        query,latent,iq,ik,gate,head_weights=parts
        pos=self.position
        seen=pos+1
        if self.latents[layer].is_cuda:
            self.latents[layer][pos:seen].copy_(latent)
        else:
            torch.ops.mana_engine_decode.latent_store(self.latents[layer],latent,pos,self.latent_store_fn)
        slot=pos%self.pool_size
        self.index_keys[layer][slot].copy_(ik[0])
        self.index_gates[layer][slot].copy_(gate[0])
        if slot==self.pool_size-1:
            probs=(self.index_gates[layer].float()+self.apes[layer]).softmax(0).to(x.dtype)
            self.pooled[layer][pos//self.pool_size].copy_((probs*self.index_keys[layer]).sum(0))
        complete=seen//self.pool_size
        count=min(self.index_topk//self.pool_size,complete)
        if count==complete:
            rows=torch.arange(seen,device=x.device)
        else:
            scores=(iq[0].float()@self.pooled[layer][:complete].float().T)*(float(self.index_dim)**-0.5)
            scores=(scores.relu()*head_weights[0].float().unsqueeze(-1)).sum(0)
            selected=scores.topk(count,sorted=False).indices
            rows=(selected.unsqueeze(-1)*self.pool_size+torch.arange(self.pool_size,device=x.device)).flatten()
            if seen%self.pool_size:
                rows=torch.cat([rows,torch.arange(complete*self.pool_size,seen,device=x.device)])
            rows=rows.sort().values
        heads,kh,qdim,vdim,window=self.geometry[layer]
        if self.latents[layer].is_cuda:
            selected_latent=self.latents[layer].index_select(0,rows)
        else:
            selected_latent=torch.ops.mana_engine_decode.latent_gather(self.latents[layer],rows,self.latent_gather_fn)
        if self.kv_scales[layer].numel()>0:
            expanded=torch.ops.mana_engine_decode.linear(selected_latent,self.kv_weights[layer],
                self.kv_scales[layer],self.dequant_fn,self.gemv_fn,heads*(qdim+vdim),latent.shape[1])
        else:
            expanded=F.linear(selected_latent,self.kv_weights[layer])
        expanded=expanded.reshape(-1,heads,qdim+vdim)
        key,value=expanded.split([qdim,vdim],dim=-1)
        scores=torch.einsum('hd,shd->hs',[query[0],key])*(float(qdim)**-0.5)
        weights=scores.float().softmax(-1).to(x.dtype)
        out=torch.einsum('hs,shd->hd',[weights,value]).reshape(1,-1)
        return torch.ops.mana_engine_decode.graph(self.graphs[layer][5],[out])[0]

    @torch.jit.export
    def forward_token(self, token: int) -> bool:
        if not 0<=self.position<self.context:
            raise RuntimeError('native decoder context capacity exceeded')
        device=self.logits.device
        old_keys=torch.jit.annotate(List[Tensor],[])
        old_values=torch.jit.annotate(List[Tensor],[])
        token_tensor=torch.tensor([token],dtype=torch.int64,device=device)
        if self.transactional and self.fault_group==0:
            torch.ops.mana_engine_decode.token_begin(self.ctx)
            old_keys=[v for v in self.keys]
            old_values=[v for v in self.values]
            if self.checkpoint:
                torch.ops.mana_engine_decode.graph(self.checkpoint,[token_tensor])
        phases0=torch.jit.annotate(List[Tensor],[])
        phases1=torch.jit.annotate(List[Tensor],[])
        if self.family==1:
            pos=torch.tensor([self.position],dtype=torch.int64,device=device)
            phases0=torch.ops.mana_engine_decode.graph(self.phase0,[pos])
            phases1=torch.ops.mana_engine_decode.graph(self.phase1,[pos])
        resuming=self.pending>=0 or self.resume_group>=0
        if self.pending>=0:
            first=self.pending
        elif self.resume_group>=0:
            first=self.resume_group
            self.x=self.group_x
            self.resume_group=-1
        else:
            self.x=torch.ops.mana_engine_decode.graph(self.embedding,[token_tensor])[0]
            first=0
        group_start=first
        if self.fault_group>0:
            group_start=first//self.fault_group*self.fault_group
        for layer in range(first,self.layer_count):
            if self.fault_group>0 and layer%self.fault_group==0 and not (layer==first and resuming):
                enabled=not self.blocked_groups[layer//self.fault_group]
                torch.ops.mana_engine_decode.group_begin(self.ctx,enabled)
                self.transactional=enabled
                if enabled:
                    group_start=layer
                    self.group_x=self.x.clone()
                    old_keys=[v for v in self.keys]
                    old_values=[v for v in self.values]
                    if self.checkpoint:
                        torch.ops.mana_engine_decode.graph(self.checkpoint,[token_tensor])
            if self.pending<0:
                if self.family==2:
                    if self.wide_graphs and self.graphs[layer][6]>0:
                        self.stage=torch.ops.mana_engine_decode.graph(self.graphs[layer][6],[self.x])
                    else:
                        pre=torch.ops.mana_engine_decode.graph(self.graphs[layer][0],[self.x])
                        if self.geometry[layer][4]<0:
                            attention=torch.ops.mana_engine_decode.graph(self.graphs[layer][3],[pre[0]])[0]
                        else:
                            attention=self.dsa(layer,pre[0])
                        self.stage=torch.ops.mana_engine_decode.graph(self.graphs[layer][1],
                            [self.x,attention,pre[1],pre[2]])
                else:
                    current_phases=phases0
                    if self.family==0:
                        current_phases=[self.cos[self.position:self.position+1,None,:],
                                 self.sin[self.position:self.position+1,None,:]]
                    elif self.geometry[layer][4]>0:
                        current_phases=phases1
                    pre=torch.ops.mana_engine_decode.graph(self.graphs[layer][0],
                        [self.x,current_phases[0],current_phases[1]])
                    if self.family==0:
                        attention=self.minimax_attention(layer,pre[0],pre[1],pre[2])
                    else:
                        attention=self.mimo_attention(layer,pre[0],pre[1],pre[2])
                    self.stage=torch.ops.mana_engine_decode.graph(self.graphs[layer][1],[self.x,attention])
                self.pending=layer
            if self.sparse[layer]:
                if self.family==2:
                    ids,weights=self.stage[4],self.stage[5]
                else:
                    ids,weights=self.stage[2],self.stage[3]
                result=torch.ops.mana_engine_decode.experts(self.ctx,layer,self.stage[1].contiguous(),
                    ids,weights,self.graphs[layer][4])
                if result.numel()==0:
                    if self.transactional:
                        if self.rollback:
                            torch.ops.mana_engine_decode.graph(self.rollback,[token_tensor])
                        self.keys=old_keys;self.values=old_values
                        self.pending=-1;self.stage=[]
                        if self.fault_group>0:
                            self.resume_group=group_start
                            self.blocked_groups[group_start//self.fault_group]=True
                        torch.ops.mana_engine_decode.token_rollback(self.ctx)
                    return False
            elif self.family==2:
                result=torch.ops.mana_engine_decode.graph(self.graphs[layer][4],[self.stage[1]])[0]
            else:
                result=torch.zeros_like(self.stage[0])
            if self.family==2:
                self.x=torch.ops.mana_engine_decode.graph(self.graphs[layer][2],
                    [self.stage[0],result,self.stage[2],self.stage[3]])[0]
            else:
                self.x=self.stage[0]+result
            self.pending=-1
            if self.fault_group>0 and self.transactional and ((layer+1)%self.fault_group==0 or layer==self.layer_count-1):
                if not torch.ops.mana_engine_decode.token_complete(self.ctx):
                    if self.rollback:
                        torch.ops.mana_engine_decode.graph(self.rollback,[token_tensor])
                    self.keys=old_keys;self.values=old_values
                    self.stage=[];self.resume_group=group_start
                    self.blocked_groups[group_start//self.fault_group]=True
                    torch.ops.mana_engine_decode.token_rollback(self.ctx)
                    return False
        if self.fault_group==0 and self.transactional and not torch.ops.mana_engine_decode.token_complete(self.ctx):
            if self.rollback:
                torch.ops.mana_engine_decode.graph(self.rollback,[token_tensor])
            self.keys=old_keys;self.values=old_values
            self.stage=[]
            torch.ops.mana_engine_decode.token_rollback(self.ctx)
            return False
        head=torch.ops.mana_engine_decode.graph(self.head,[self.x])
        self.logits=head[0]
        if self.family==1 or self.family==2:
            self.last_hidden=head[1]
        self.position+=1
        return True

    @torch.jit.export
    def run(self, max_tokens: int, eos: List[int]) -> int:
        while len(self.output_ids)<max_tokens:
            if self.need_consume:
                if not self.forward_token(self.output_ids[-1]):
                    return 1
                self.need_consume=False
            token=int(self.logits.reshape(-1).argmax().item())
            self.output_ids.append(token)
            stop=torch.ops.mana_engine_decode.emit(self.ctx,token)
            if stop or token in eos or len(self.output_ids)==max_tokens:
                return 0
            self.need_consume=True
            if self.window_stop>0 and len(self.output_ids)>=self.window_stop:
                return 2
        return 0
