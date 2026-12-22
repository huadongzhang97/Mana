"""Layer-major prefill with bounded, original-arithmetic microblocks.

Only scheduling changes: one encoded expert lease serves the microblocks of a
window. Each projection retains its original row shape and reduction order.
There is no expanded full-model cache or speculative route prediction.
"""
from collections import defaultdict
from mana_engine.core.prefill_loan import WindowLoan


def _expanded_hf(store,payload):
    """One expert's temporary BF16 matrices, only for the existing GEMM path."""
    kernels=getattr(store,'kernels',None)
    if kernels is None:return payload
    specs=[];bytes_needed=0
    for name in ('gate_proj','up_proj','down_proj'):
        if name+'_blocks' in payload:
            w,scale,bits=payload[name+'_blocks'],payload[name+'_scales'],4
        else:
            w=payload[name+'.weight']
            scale=payload.get(name+'.weight_scale',payload.get(name+'.weight_scale_inv'))
            if scale is None:return payload
            bits=4 if w.dtype in (store.torch.uint8,store.torch.int8) else 8
        w=w.reshape(w.shape[0],-1)
        rows,cols=kernels.shape(w,scale,bits)
        bytes_needed+=rows*cols*2;specs.append((name,w,scale,bits))
    if bytes_needed>128*2**20:return payload
    result={}
    for name,w,scale,bits in specs:
        result[name+'.weight']=kernels.dequant(w,scale,bits)
        if name+'_bias' in payload:result[name+'.bias']=payload[name+'_bias']
        elif name+'.bias' in payload:result[name+'.bias']=payload[name+'.bias']
    return result


def _mini_attention(m, x, layer, pos, scratch):
    from mana_engine.adapters.minimax.minimax import apply_rope
    t,c=m.torch,m.config
    n=len(x);p='blk.%d.'%layer
    h,kh,d=(c[k] for k in ('attention.head_count','attention.head_count_kv','attention.key_length'))
    eps=c['attention.layer_norm_rms_epsilon']
    a=m.norm(x,m.norms[p+'attn_norm.weight'],eps)
    q=m.norm(m.linear(a,p+'attn_q.weight'),m.norms[p+'attn_q_norm.weight'],eps).reshape(n,h,d)
    k=m.norm(m.linear(a,p+'attn_k.weight'),m.norms[p+'attn_k_norm.weight'],eps).reshape(n,kh,d)
    v=m.linear(a,p+'attn_v.weight').reshape(n,kh,d)
    cos,sin=m.cos[pos:pos+n,None,:],m.sin[pos:pos+n,None,:]
    rope=m.kernels.rope if 1<n<=getattr(m.kernels,'verify_rows',0) else lambda a,b,c,d:apply_rope(a,b,c,d,t)
    q,k=rope(q,cos,sin,c['rope.dimension_count']),rope(k,cos,sin,c['rope.dimension_count'])
    m.kv[layer,0,:,pos:pos+n].copy_(k.transpose(0,1))
    m.kv[layer,1,:,pos:pos+n].copy_(v.transpose(0,1))
    keys=m.kv[layer,0,:,:pos+n].repeat_interleave(h//kh,dim=0)
    values=m.kv[layer,1,:,:pos+n].repeat_interleave(h//kh,dim=0)
    mask=t.arange(pos+n,device=x.device)[None,:]<=t.arange(pos,pos+n,device=x.device)[:,None]
    out=t.nn.functional.scaled_dot_product_attention(q.transpose(0,1).unsqueeze(0),keys.unsqueeze(0),
        values.unsqueeze(0),attn_mask=mask,dropout_p=0.).squeeze(0).transpose(0,1).reshape(n,h*d)
    x=scratch.residual(t,x,m.linear(out,p+'attn_output.weight'))
    a=m.norm(x,m.norms[p+'ffn_norm.weight'],eps)
    scores=m.linear(a,p+'ffn_gate_inp.weight').sigmoid()
    ids=(scores+m.norms[p+'exp_probs_b.bias']).topk(c['expert_used_count'],dim=-1,sorted=True).indices
    weights=scores.gather(1,ids)
    return x,a,ids,weights/weights.sum(-1,keepdim=True).clamp_min(6.103515625e-5),None


def _attention(m,family,x,layer,pos,all_logits,scratch):
    t,c=m.torch,m.config
    if family==0:return _mini_attention(m,x,layer,pos,scratch)
    m.position=pos
    if family==1:
        p='model.layers.%d.'%layer
        h=m._norm(x,m.store.tensor(p+'input_layernorm.weight'))
        x=scratch.residual(t,x,m._attention(h,layer,t.arange(pos,pos+len(x),device=x.device)))
        h=m._norm(x,m.store.tensor(p+'post_attention_layernorm.weight'))
        if c['moe_layer_freq'][layer]:
            ids,weights=m._route(h,layer)
            return x,h,ids,weights,None
        return x+m._mlp(h,p+'mlp.'),None,None,None,None
    p='model.language_model.layers.%d'%layer
    h,post,comb=m._hc_pre(x,p+'.hc_attn')
    h=m._norm(h,p+'.input_layernorm.weight')
    attn=(m._kda(h,layer,p+'.self_attn') if c['layer_types'][layer]=='linear_attention'
          else m._dsa(h,layer,p+'.self_attn',all_logits=all_logits))
    x=m._hc_post(x,attn,post,comb,scratch=scratch)
    h,post,comb=m._hc_pre(x,p+'.hc_ffn')
    h=m._norm(h,p+'.post_attention_layernorm.weight')
    if c['mlp_layer_types'][layer]=='sparse':
        ids,weights=m._router(h,p+'.mlp')
        return x,h,ids,weights,(post,comb)
    return m._hc_post(x,m._mlp(h,p+'.mlp.'),post,comb),None,None,None,None


def _run_experts(m,family,layer,frames,scratch):
    t=m.torch
    step_bf16 = family==2 or m.config.get('expert_accumulation')=='bf16_step'
    # One route transfer and one metadata upload for the whole layer/window.
    routes=t.cat([f[2] for f in frames]).cpu().tolist()
    grouped=defaultdict(lambda:defaultdict(list))
    offset=0
    outputs=[]
    for block,(residual,x,ids,weights,state) in enumerate(frames):
        if family==0 and getattr(m,'trace',False):
            m.routes.append(dict(position=m.used_context+offset,tokens=len(x),layer=layer,
                                 experts=routes[offset:offset+len(x)]))
        for row,selected in enumerate(routes[offset:offset+len(x)]):
            for rank,expert in enumerate(selected):grouped[expert][block].append((row,rank))
        offset+=len(x)
        shape=(len(x),ids.shape[1],x.shape[1]) if family==0 else x.shape
        dtype=weights.dtype if family==1 and not step_bf16 else x.dtype
        outputs.append(scratch.empty(t,shape,x.device,dtype,zero=family!=0))
    entries=[];work=[]
    for expert in sorted(grouped):
        for block,uses in sorted(grouped[expert].items()):
            work.append((expert,block,len(entries),len(uses)))
            entries.extend(uses)
    metadata=t.tensor(entries,device=frames[0][1].device,dtype=t.int64).T.contiguous()
    counts=getattr(m,'prefill_reuse_stats',None)
    if counts is None:counts=m.prefill_reuse_stats=dict(windows=0,expert_leases=0,microblock_uses=0)
    cursor=0
    for expert in sorted(grouped):
        if family==0:
            block,lease=m.store.acquire(layer,expert)
            decoded={}
            def compute(x):
                # Preserve the existing per-microblock dequant/GEMM selection.
                if len(x)>max(1,getattr(m.kernels,'verify_rows',0)):
                    needed=sum(v.shape[0]*v.shape[1]*4 for v in block.tensors)
                    if needed<=128*2**20:
                        if not decoded:
                            offset=0
                            for value in block.tensors:
                                decoded[value.role]=m.kernels.dequant(lease.value['data'][offset:offset+value.nbytes],
                                    value.shape,int(value.quantization.storage_dtype))
                                offset+=value.nbytes
                        linear=t.nn.functional.linear
                        return linear(t.nn.functional.silu(linear(x,decoded['gate']))*linear(x,decoded['up']),decoded['down'])
                completion=m.executor.submit(block,lease.value,x,'cuda')
                return completion.value if m.executor.asynchronous else completion.result()
            close=lease.close
        else:
            manager=m.store.expert(layer,expert)
            payload=manager.__enter__()
            decoded=None
            def compute(x):
                nonlocal decoded
                if len(x)>1:
                    if decoded is None:decoded=_expanded_hf(m.store,payload)
                    return m._mlp(x,'',weights=decoded)
                return m._mlp(x,'',weights=payload)
            close=lambda:manager.__exit__(None,None,None)
        try:
            counts['expert_leases']+=1
            while cursor<len(work) and work[cursor][0]==expert:
                _,b,start,count=work[cursor];cursor+=1
                rows,ranks=metadata[:,start:start+count]
                x,weights=frames[b][1],frames[b][3]
                value=compute(x.index_select(0,rows))
                if family==0:
                    outputs[b].view(-1,x.shape[1]).index_copy_(0,rows*weights.shape[1]+ranks,value)
                else:
                    value=value*weights[rows,ranks,None]
                    outputs[b].index_add_(0,rows,value.to(x.dtype) if step_bf16 else value)
                counts['microblock_uses']+=1
        finally:
            if family==0:t.cuda.current_stream().synchronize()
            close()
    result=[]
    for frame,out in zip(frames,outputs):
        residual,x,ids,weights,state=frame
        if family==0:result.append(residual+(out*weights.unsqueeze(-1)).sum(1))
        elif family==1:result.append(residual+out.to(x.dtype))
        else:
            shared=m._mlp(x,'model.language_model.layers.%d.mlp.shared_experts.'%layer)
            result.append(m._hc_post(residual,out+shared,*state))
    return result


def forward_window(m,ids,family,all_logits=False):
    t,c=m.torch,m.config
    micro=int(getattr(m,'prefill_micro',64 if family==0 else 128))
    window=int(getattr(m,'prefill_window',0))
    if micro<2 or micro>1024 or window<micro or window>4096 or len(ids)>window:
        raise ValueError('prefill reuse requires 2 <= micro <= 1024 and micro <= window <= 4096')
    from mana_engine.core.prefill_budget import validate_window_budget
    validate_window_budget(m,family,len(ids),all_logits)
    if family==2:
        from mana_engine.adapters.glm.glm_flash import workspace_bytes
        if micro>m.max_chunk:
            raise ValueError('prefill microblock exceeds GLM chunk workspace limit')
        required=workspace_bytes(c,min(micro,len(ids)),m.context,all_logits,
                                 element_bytes=t.empty((),dtype=m.dtype).element_size())
        if required>m.workspace_limit:
            raise ValueError('prefill microblock exceeds GLM operator workspace limit')
    if family==0 and (m.reference or m.execution=='serial' or getattr(m,'feature_layers',())):
        raise ValueError('prefill reuse requires ordinary optimized MiniMax execution')
    pos=m.used_context if family==0 else m.position
    if pos+len(ids)>m.context:raise ValueError('prefill window exceeds context')
    tail=len(ids)%micro
    if tail==1 or (family==0 and 0<tail<=getattr(m.kernels,'verify_rows',0)):
        # A singleton uses the established decode arithmetic, after committing
        # every preceding microblock. Never merge it into a larger GEMM.
        prefix=ids[:-tail]
        first=(forward_window(m,prefix,family,all_logits) if len(prefix)>micro else
               m._forward(prefix,all_logits) if family==0 else m.forward(prefix,all_logits=all_logits))
        last=m._forward(ids[-tail:],all_logits) if family==0 else m.forward(ids[-tail:],all_logits=all_logits)
        return t.cat([first,last]) if all_logits else last
    ids=t.as_tensor(ids,device='cuda' if family==0 else m.device)
    if ids.dtype not in (t.int8,t.int16,t.int32,t.int64,t.uint8):
        raise ValueError('prefill token IDs must be integers')
    ids=ids.long()
    if ids.ndim!=1 or len(ids)<=micro:raise ValueError('prefill reuse requires multiple microblocks')
    vocab=m.index.dense['token_embd.weight'].shape[0] if family==0 else c['vocab_size']
    if bool(((ids<0)|(ids>=vocab)).any()):raise ValueError('invalid prefill token')
    offsets=list(range(0,len(ids),micro))
    xs=[]
    try:
        with t.inference_mode():
            m.release_native_epoch() if family else None
            if family==0:
                if m._compiled_decoder is not None:
                    m._compiled_decoder.release()
                m.decode.drain()
                item=m.index.dense['token_embd.weight'];stride=item.nbytes//item.shape[0]
                # Match the original per-token embedding dequantization.
                for start in offsets:
                    xs.append(t.cat([m.kernels.dequant(m.store.dense[item.name][int(i)*stride:(int(i)+1)*stride],
                        (1,item.shape[1]),item.qtype) for i in ids[start:start+micro].cpu().tolist()]))
            else:
                name='model.embed_tokens.weight' if family==1 else 'model.language_model.embed_tokens.weight'
                for start in offsets:
                    x=m.store.tensor(name).index_select(0,ids[start:start+micro])
                    xs.append(x if family==1 else x.unsqueeze(1).expand(-1,m.hc,-1).contiguous())
            layers=c['block_count'] if family==0 else c['num_hidden_layers']
            for layer in range(layers):
                # One lease covers residuals, routing and output reduction.
                # Only independent tensors may survive the layer handoff.
                with WindowLoan(m.store,layer) as scratch:
                    frames=[_attention(m,family,x,layer,pos+start,all_logits,scratch) for x,start in zip(xs,offsets)]
                    xs=_run_experts(m,family,layer,frames,scratch) if frames[0][1] is not None else [f[0] for f in frames]
                # The next layer must not retain the preceding layer's normalized
                # rows, routes and HC maps while constructing its own frames.
                del frames
                if family==0 and getattr(m,'progress',None):
                    m.progress(dict(position=pos,tokens=len(ids),layer=layer+1,layers=layers))
            selected=xs if all_logits or (family==2 and getattr(m,'capture_hidden',False)) else [xs[-1]]
            hidden_rows=[]
            logits=[]
            for x in selected:
                if family==0:
                    h=m.norm(x if all_logits else x[-1:],m.norms['output_norm.weight'],c['attention.layer_norm_rms_epsilon'])
                    logits.append(m.linear(h,'output.weight'))
                elif family==1:
                    h=m._norm(x,m.store.tensor('model.norm.weight'))
                    m.last_hidden=h[-1:]
                    logits.append(m.store.linear(h if all_logits else h[-1:],'model.embed_tokens' if c.get('tie_word_embeddings',False) else 'lm_head').float())
                else:
                    h=m._norm(x.mean(1),'model.language_model.norm.weight')
                    hidden_rows.append(h)
                    m.last_hidden=h[-1:]
                    logits.append(m.store.linear(h if all_logits else h[-1:],'lm_head').float())
            if family==2 and getattr(m,'capture_hidden',False):m.last_hidden=t.cat(hidden_rows)
            if family==0:
                m.used_context=pos+len(ids);m.store.retain();m.last_features=None
                t.cuda.synchronize()
            else:m.position=pos+len(ids)
            m.prefill_reuse_stats['windows']+=1
            out=t.cat(logits)
            return out if family==0 or all_logits else out[-1]
    except BaseException:
        m.reset()
        raise
