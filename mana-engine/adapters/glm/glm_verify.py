"""Two-row GLM verification with independent recurrent midpoint checkpoints."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import ctypes

class VerifyState:
    def __init__(self,model):
        self.model=model
        self.buffers={l:{name:value.clone() for name,value in state.items()
                        if name in ('recurrent','conv','keys','gates')}
                      for l,state in model.states.items()}
        self.position=0
    def begin(self):
        self.position=self.model.position+1
        self.model.verify_state=self
    def save(self,layer,name,value):
        self.buffers[layer][name].copy_(value)
    def restore(self,hidden):
        m=self.model
        m.release_native_epoch()
        for layer,values in self.buffers.items():
            for name,value in values.items():m.states[layer][name].copy_(value)
        m.position=self.position
        m.last_hidden=hidden
    def end(self):
        self.model.verify_state=None
        self.model.verify_graph_owner=None


def compute_pair_cpu(cpu, x, payloads, masks, limit):
    t=cpu.torch
    if x.device.type!='cpu' or x.dtype!=t.bfloat16 or x.ndim!=2 or len(x)!=2 or not x.is_contiguous():
        raise ValueError('GLM paired verification requires contiguous CPU BF16 [2,H]')
    if len(payloads)!=len(masks) or not 1<=len(payloads)<=16 or any(mask not in (1,2,3) for mask in masks):
        raise ValueError('invalid GLM paired expert masks')
    pointers=[];shape=None
    for payload in payloads:
        from mana_engine.backends.shared.hf_expert_descriptor import CachedExpertPayload
        payload=payload if isinstance(payload,CachedExpertPayload) else CachedExpertPayload(payload)
        gate,up,down=[cpu._cached_projection(payload,name) for name in ('gate_proj','up_proj','down_proj')]
        current=(gate.columns,gate.rows)
        if (gate.bits!=8 or up.bits!=8 or down.bits!=8 or current[0]!=x.shape[1]
                or (up.rows,up.columns)!=(gate.rows,gate.columns)
                or (down.rows,down.columns)!=(gate.columns,gate.rows)
                or (shape is not None and current!=shape)):
            raise ValueError('invalid paired GLM FP8 geometry')
        shape=current
        for projection in (gate,up,down):pointers.extend(projection.pointers)
    fn=cpu.lib.hf_cpu_team_ffn_pair;p=ctypes.c_void_p;i=ctypes.c_int
    fn.argtypes=[p,p,p,p,i,i,i,i,i,ctypes.c_float,i];fn.restype=i
    table=(ctypes.c_uint64*len(pointers))(*pointers);mask_array=(i*len(masks))(*masks)
    out=t.zeros((len(payloads),2,x.shape[1]),dtype=t.bfloat16)
    cpu._check(fn(table,x.data_ptr(),out.data_ptr(),mask_array,len(payloads),shape[0],shape[1],8,2,float(limit),cpu.threads))
    return out


def cpu_batch_moe(model,x,layer,p,routed=None):
    """Original CPU expert weights shared across two independent target rows."""
    t,s,c=model.torch,model.store,model.config
    ids,weights=model._router(x,p) if routed is None else routed
    routes=ids.cpu().tolist();host_x=x.cpu()
    uses={}
    for row,selected in enumerate(routes):
        for rank,expert in enumerate(selected):uses.setdefault(expert,[]).append((row,rank))
    cpu=s.get_cpu_executor()
    result=t.zeros_like(x)
    outputs={}
    with ExitStack() as stack:
        payloads={}
        for expert in sorted(uses):
            if (layer,expert) not in s.gpu.cache.entries:
                payloads[expert]=stack.enter_context(s.host_expert(layer,expert))
        def work():
            values={}
            if payloads and hasattr(cpu.lib,'hf_cpu_team_ffn_pair'):
                ordered=list(payloads)
                masks=[sum(1<<r for r,_ in uses[e]) for e in ordered]
                out=compute_pair_cpu(cpu,host_x,[payloads[e] for e in ordered],masks,float(c['swiglu_limit']))
                return {e:out[i,:len(uses[e])] for i,e in enumerate(ordered)}
            for expert,payload in payloads.items():
                rows=t.tensor([r for r,_ in uses[expert]],dtype=t.long)
                values[expert]=cpu.compute_rows(host_x.index_select(0,rows),payload,'glm5_next',float(c['swiglu_limit']))
            return values
        future=model._verify_pool.submit(work)
        try:
            shared=(model.verify_graph_owner.mlp(layer,x,p+'.shared_experts.')
                    if model.verify_graph_owner is not None else model._mlp(x,p+'.shared_experts.'))
            for expert in sorted(uses):
                if expert not in payloads:
                    with s.expert(layer,expert) as weights_payload:
                        outputs[expert]=t.cat([model._mlp(x[r:r+1],'',weights=weights_payload) for r,_ in uses[expert]])
            for expert,value in future.result().items():outputs[expert]=value.to(x.device)
        except BaseException:
            future.result()  # leases must outlive any outstanding CPU reads
            raise
        for expert in sorted(uses):
            for offset,(row,rank) in enumerate(uses[expert]):
                result[row:row+1].add_((outputs[expert][offset:offset+1]*weights[row,rank]).to(x.dtype))
    return result+shared


class GlmMtpGeneration:
    def __init__(self,model,draft):
        self.model,self.draft=model,draft
        self.previous_capture=model.capture_hidden
        model.capture_hidden=True
        self.state=VerifyState(model)
        model._verify_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='glm-verify')
        self.report={}
    def close(self):
        self.model._verify_pool.shutdown(wait=True)
        self.model._verify_pool=None
        self.state.end()
        for key,owner in list(self.model._decode_graphs.items()):
            if owner.verify_owner is self.state:
                owner.close();del self.model._decode_graphs[key]
        self.model.capture_hidden=self.previous_capture
    def generate(self,logits,max_tokens,eos=(),on_token=None):
        m,d,t=self.model,self.draft,self.model.torch
        if type(max_tokens) is not int or max_tokens < 0 or m.position+max(0,max_tokens-1)>m.context:
            raise ValueError('invalid GLM MTP generation capacity')
        if max_tokens == 0:
            self.report=dict(proposals=0,accepted=0,acceptance=None)
            return dict(token_ids=[],consumed_ids=[],logits=logits)
        generated=[];proposals=accepted=0
        token=int(logits.reshape(-1,logits.shape[-1])[-1].argmax().item())
        while len(generated)<max_tokens:
            generated.append(token)
            if (on_token and on_token(token)) or token in eos or len(generated)==max_tokens:break
            # At most one final input remains: no speculative state is needed.
            if max_tokens-len(generated)==1 or m.position+2>m.context:
                d.forward(m.last_hidden[-1:],[token],logits=False)
                was=m.native_decoder;m.native_decoder=False
                try:logits=m.forward([token])
                finally:m.native_decoder=was
                token=int(logits.argmax().item());continue
            proposal=int(d.forward(m.last_hidden[-1:],[token])[-1].argmax().item())
            proposals+=1
            self.state.begin()
            try:verified=m.forward([token,proposal],all_logits=True)
            finally:self.state.end()
            hidden=m.last_hidden.clone()
            correct=int(verified[0].argmax().item())
            if proposal!=correct:
                self.state.restore(hidden[:1]);logits=verified[0];token=correct
                continue
            accepted+=1
            generated.append(proposal)
            if (on_token and on_token(proposal)) or proposal in eos or len(generated)==max_tokens:
                self.state.restore(hidden[:1]);logits=verified[0];break
            # Advance the draft through the accepted token without a head projection.
            d.forward(hidden[:1],[proposal],logits=False)
            logits=verified[1];token=int(logits.argmax().item())
        self.report=dict(proposals=proposals,accepted=accepted,acceptance=accepted/proposals if proposals else None)
        return dict(token_ids=generated,consumed_ids=generated[:-1],logits=logits)
