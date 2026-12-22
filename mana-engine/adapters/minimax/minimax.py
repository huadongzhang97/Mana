"""MiniMax M2 GGUF text execution with bounded SSD/RAM/CUDA weight residence."""
import hashlib
import os
import time

from mana_engine.core.execution import submit_expert, WeightLease, cuda_context_failed
from mana_engine.adapters.minimax.gguf_weights import MiniMaxIndex
from mana_engine.core.weight_runtime import load_torch
from mana_engine.core.memory import process_memory, inference_capacity
from mana_engine.backends.minimax.minimax_quant import QuantKernels
from mana_engine.backends.minimax.minimax_runtime import MiniMaxWeights, MiniMaxExecutor, MiniMaxBatchExecutor
from mana_engine.adapters.minimax.minimax_tokenizer import MiniMaxTokenizer


_DEFAULT_PINNING = object()


def _host_pin_budget(draft_model, limit):
    # Under WDDM, keep DFlash DMA within the existing two 32 MiB pinned
    # buffers instead of growing driver registrations throughout prefill.
    # An explicit CLI/API limit still opts into direct registered transfers.
    if limit is _DEFAULT_PINNING or limit is None:
        if draft_model is not None and os.name == 'nt':
            return 0
        if limit is _DEFAULT_PINNING:
            return 64
    return limit


def rms_norm(x,weight,eps,torch):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*weight


def apply_rope(x,cos,sin,rotary,torch):
    # GGUF MiniMax uses NeoX pairing in the first rotary dimensions.
    a,b=x[...,:rotary//2],x[...,rotary//2:rotary]
    return torch.cat((a*cos-b*sin,b*cos+a*sin,x[...,rotary:]),dim=-1)


class MiniMaxModel:
    cuda_failed=False
    native_decoder=False
    native_handoff='worker'
    native_copy_engine=False
    native_gqa_broadcast=False
    native_attention=False
    native_fault_group=0
    native_incremental_refresh=True
    native_gpu_placement=False
    native_batch_reuse=True
    native_gpu_interval=16
    native_gpu_copy_mib=1024
    native_transfer_graph=False
    native_deferred_faults=False
    prefill_window=0
    _compiled_decoder=None

    def __init__(self,root,ram_gib=24,vram_gib=12,context=1024,chunk=16,policy='retained',
                 direct=True,reference=False,progress=None,trace=False,execution='optimized',pinned_ram_gib=_DEFAULT_PINNING,gpu_policy=None,
                 draft_model=None,cpu_experts=0,cpu_threads=16,decode_execution='python',
                 native_handoff='worker',native_expert_graph=False,prefill_window=0,native_deferred_faults=False,
                 native_copy_engine=False,native_gqa_broadcast=False,native_attention=False):
        loading_started=time.perf_counter()
        self.index=MiniMaxIndex(root)
        self.config=c=self.index.config
        if execution not in ('optimized','serial'):raise ValueError('invalid execution mode')
        if gpu_policy not in (None,'frequency','retained','reuse'):raise ValueError('invalid GPU cache policy')
        pinned_ram_gib=_host_pin_budget(draft_model,pinned_ram_gib)
        if pinned_ram_gib is not None and pinned_ram_gib<0:raise ValueError('pinned RAM cap must be nonnegative')
        self.execution=execution
        if decode_execution not in ('python','native'):
            raise ValueError('invalid MiniMax decode execution')
        if decode_execution=='native' and (reference or execution=='serial' or draft_model is not None):
            raise ValueError('native MiniMax requires optimized quantized execution without an external draft')
        self.native_decoder=decode_execution=='native'
        if native_handoff not in ('worker','persistent') or ((native_handoff!='worker' or native_expert_graph) and not self.native_decoder):
            raise ValueError('persistent handoff/graphs require native decode')
        if native_expert_graph and native_handoff!='persistent':
            raise ValueError('expert graph requires persistent handoff')
        if native_deferred_faults and native_handoff!='persistent':
            raise ValueError('deferred faults require persistent handoff')
        if native_copy_engine and (not self.native_decoder or native_handoff!='persistent'):
            raise ValueError('copy engine requires native decode and persistent handoff')
        if native_gqa_broadcast and not self.native_decoder:
            raise ValueError('GQA broadcast requires native decode')
        self.native_copy_engine=native_copy_engine
        self.native_gqa_broadcast=native_gqa_broadcast
        if native_attention and not self.native_decoder:
            raise ValueError('native attention requires native decode')
        self.native_attention=bool(native_attention)
        self.native_deferred_faults=native_deferred_faults
        if prefill_window and (type(prefill_window) is not int or not 2<=chunk<=prefill_window<=1024
                              or prefill_window%chunk or reference or execution=='serial' or draft_model):
            raise ValueError('prefill window must be a multiple of optimized chunk size, at most 1024, without an external draft')
        self.native_handoff,self.native_transfer_graph=native_handoff,native_expert_graph
        self.prefill_window,self.prefill_micro=prefill_window,chunk
        self._compiled_decoder=None
        if type(cpu_experts) is not int or not 0<=cpu_experts<=8:
            raise ValueError('MiniMax CPU experts must be in 0..8')
        if type(cpu_threads) is not int or not 1<=cpu_threads<=256:
            raise ValueError('MiniMax CPU threads must be in 1..256')
        if cpu_experts and (execution=='serial' or reference):
            raise ValueError('MiniMax CPU experts require optimized quantized execution')
        self.cpu_experts,self.cpu_threads=cpu_experts,cpu_threads
        self.hybrid=None
        if policy not in ('frequency','retained') or not 1<=chunk<=min(64,context) or not 1<=context<=c['context_length']:
            raise ValueError('invalid MiniMax policy/context/chunk')
        self.context,self.chunk,self.progress,self.trace=context,chunk,progress,trace
        self.routes=[]
        self.torch=torch=load_torch()
        if not torch.cuda.is_available():
            raise ValueError('MiniMax executor currently requires CUDA')
        if cpu_experts:
            # Reject unsupported CPUs or missing kernels before loading weights.
            from mana_engine.backends.minimax.minimax_hybrid import MiniMaxCpu
            MiniMaxCpu(torch,cpu_threads)
        self.store=None
        self.norms={}
        self.kv=None
        self.closed=False
        self.reference=reference
        self.draft=None
        self.feature_layers=()
        self.last_features=None
        torch.backends.cuda.matmul.allow_tf32=False
        torch.set_num_threads(8)
        self.kernels=QuantKernels(torch)
        self.tokenizer=MiniMaxTokenizer(self.index.meta)
        layers,heads,d=c['block_count'],c['attention.head_count_kv'],c['attention.key_length']
        kv_bytes=2*layers*heads*context*d*4
        workspace=max(768*2**20,4*c['attention.head_count']*chunk*context*4)
        try:
            self.capacity_plan={}
            ram,gpu=inference_capacity(torch,ram_gib,vram_gib,receipt=self.capacity_plan)
            # Account for the draft before selecting the automatic target
            # capacity. It never borrows slots from an already full arena.
            if draft_model is not None:
                from mana_engine.adapters.minimax.minimax_dflash import MiniMaxDFlash
                self.draft=MiniMaxDFlash(draft_model,context,torch)
                if vram_gib is None:
                    ram,gpu=inference_capacity(torch,ram_gib,vram_gib,receipt=self.capacity_plan)
                else:
                    gpu-=self.draft.resident_bytes
            self.store=MiniMaxWeights(self.index,torch,self.kernels,ram,gpu,kv_bytes,workspace,policy,direct,execution!='serial',gpu_policy)
            if self.store.uploader and pinned_ram_gib!=0:
                from mana_engine.core.cuda_upload import RegisteredPrefix
                limit=self.store.host.slots*self.store.host.stride if pinned_ram_gib is None else int(pinned_ram_gib*2**30)
                self.store.uploader.registered=RegisteredPrefix(torch,self.store.host,limit)
            self.executor=MiniMaxExecutor(torch,self.kernels,reference,execution!='serial')
            self.batch_executor=MiniMaxBatchExecutor(self.store,self.kernels,torch)
            from mana_engine.core.gpu_decode import DecodePipeline
            self.decode=DecodePipeline(self.store,MiniMaxBatchExecutor(self.store,self.kernels,torch),torch,'minimax')
            if execution=='serial':self.decode.mode='baseline'
            self.kv=torch.empty((layers,2,heads,context,d),device='cuda',dtype=torch.float32)
            for name,t in self.index.dense.items():
                if len(t.shape)==1:
                    if t.qtype!=0:raise ValueError('expected F32 normalization/bias tensors')
                    self.norms[name]=self.store.dense[name].view(torch.float32)
            rotary=c['rope.dimension_count']
            inv=1/(c['rope.freq_base']**(torch.arange(0,rotary,2,device='cuda',dtype=torch.float32)/rotary))
            angles=torch.outer(torch.arange(context,device='cuda',dtype=torch.float32),inv)
            self.cos,self.sin=angles.cos(),angles.sin()
            if self.draft is not None:
                self.draft.bind_target(self._draft_embedding,self._draft_head)
            self.used_context=0
            self._prefix_tokens=()
            self._prefix_configuration=None
            self.load_seconds=time.perf_counter()-loading_started
        except BaseException:
            self.close()
            raise

    def linear(self,x,name):
        t=self.index.dense[name]
        data=self.store.dense[name]
        if self.reference and t.nbytes<128*2**20:
            return self.torch.nn.functional.linear(x,self.kernels.dequant(data,t.shape,t.qtype))
        return self.kernels.linear(x.contiguous(),data,t.shape,t.qtype)

    def _draft_embedding(self,ids):
        t=self.index.dense['token_embd.weight']
        stride=t.nbytes//t.shape[0]
        return self.torch.cat([self.kernels.dequant(self.store.dense[t.name][i*stride:(i+1)*stride],
            (1,t.shape[1]),t.qtype) for i in ids.tolist()]).to(self.torch.bfloat16)

    def _draft_head(self,hidden):
        return self.linear(hidden.float(),'output.weight')

    def norm(self,x,weight,eps):
        if (self.execution!='serial' and not self.reference
                and (x.shape[0]==1 or 1<x.shape[0]<=getattr(self.kernels,'verify_rows',0))):
            return self.kernels.rms_norm(x,weight,eps)
        return rms_norm(x,weight,eps,self.torch)

    def forward(self,ids):
        # Public/manual forwards can overwrite retained rows. A request publishes
        # its token prefix only after all of its forwards have completed safely.
        if self._compiled_decoder is not None and self._compiled_decoder.active:
            raise RuntimeError('cannot reenter an active native decoder')
        self._check_device()
        self._invalidate_prefix()
        try:
            return self._forward(ids)
        except RuntimeError as error:
            if cuda_context_failed(error):
                self.cuda_failed=True
            raise

    def _check_device(self):
        if self.cuda_failed:
            raise RuntimeError('MiniMax CUDA context failed. Restart the inference process.')

    def _invalidate_prefix(self):
        self._prefix_tokens=()
        self._prefix_configuration=None

    def reset(self):
        """Forget retained request state without reallocating weights or KV."""
        if self._compiled_decoder is not None and self._compiled_decoder.active:
            raise RuntimeError('cannot reset an active native decoder')
        self._invalidate_prefix()
        self.used_context=0

    def _prefix_signature(self):
        return (self.chunk,self.execution,self.reference,self.decode.mode,id(self.kv),getattr(self,'cpu_experts',0),self.prefill_window)

    def _hybrid(self):
        if self.hybrid is None:
            from mana_engine.backends.minimax.minimax_hybrid import MiniMaxHybrid
            self.hybrid=MiniMaxHybrid(self)
        return self.hybrid

    def _begin_prompt(self,ids,enabled):
        saved=self._prefix_tokens
        start=0
        reason='disabled' if not enabled else 'empty-cache'
        if enabled and saved:
            if self._prefix_configuration!=self._prefix_signature():
                reason='configuration-changed'
            else:
                # Keep the cold request's chunk boundaries and replay its final
                # chunk to obtain logits. Decode rows are never published: their
                # single-token kernels need not match a batched prefill's math.
                limit=min(len(saved),len(ids)-1,self.used_context)
                common=0
                while common<limit and saved[common]==ids[common]:common+=1
                start=common//self.chunk*self.chunk
                reason='hit' if start else ('token-prefix-mismatch' if common<limit else 'no-complete-chunk')
        # KV is a full context tensor, not an overwriting ring. Causal attention
        # reads only through used_context, so divergent suffix rows stay hidden.
        self._invalidate_prefix()
        self.used_context=start
        return dict(enabled=bool(enabled),hit=bool(start),reason=reason,
                    reused_tokens=start,prefilled_tokens=len(ids)-start,
                    retained_tokens=0,snapshot_bytes=0)

    def _forward(self,ids,all_logits=False):
        if getattr(self,'prefill_window',0) and len(ids)>getattr(self,'prefill_micro',self.chunk):
            from mana_engine.core.prefill_reuse import forward_window
            return forward_window(self,ids,0,all_logits)
        torch,c=self.torch,self.config
        n,pos=len(ids),self.used_context
        if not n or pos+n>self.context:
            raise ValueError('MiniMax context capacity exceeded')
        if self.native_decoder and n==1:
            from mana_engine.backends.shared.compiled_decoder import CompiledDecoder
            if self._compiled_decoder is None:
                self._compiled_decoder=CompiledDecoder(self,0)
            return self._compiled_decoder.consume(int(ids[0]))
        t=self.index.dense['token_embd.weight']
        stride=t.nbytes//t.shape[0]
        x=torch.cat([self.kernels.dequant(self.store.dense[t.name][i*stride:(i+1)*stride],(1,t.shape[1]),t.qtype) for i in ids])
        qh,kh,d=c['attention.head_count'],c['attention.head_count_kv'],c['attention.key_length']
        eps=c['attention.layer_norm_rms_epsilon']
        mask=torch.arange(pos+n,device='cuda')[None,:]<=torch.arange(pos,pos+n,device='cuda')[:,None]
        cos,sin=self.cos[pos:pos+n,None,:],self.sin[pos:pos+n,None,:]
        features=[]
        feature_layers=getattr(self,'feature_layers',())
        for layer in range(c['block_count']):
            base='blk.%d.' % layer
            a=self.norm(x,self.norms[base+'attn_norm.weight'],eps)
            q=self.linear(a,base+'attn_q.weight')
            k=self.linear(a,base+'attn_k.weight')
            v=self.linear(a,base+'attn_v.weight').reshape(n,kh,d)
            q=self.norm(q,self.norms[base+'attn_q_norm.weight'],eps).reshape(n,qh,d)
            k=self.norm(k,self.norms[base+'attn_k_norm.weight'],eps).reshape(n,kh,d)
            if (self.execution!='serial' and not self.reference
                    and (n==1 or 1<n<=getattr(self.kernels,'verify_rows',0))):
                q=self.kernels.rope(q,cos,sin,c['rope.dimension_count'])
                k=self.kernels.rope(k,cos,sin,c['rope.dimension_count'])
            else:
                q=apply_rope(q,cos,sin,c['rope.dimension_count'],torch)
                k=apply_rope(k,cos,sin,c['rope.dimension_count'],torch)
            self.kv[layer,0,:,pos:pos+n]=k.transpose(0,1)
            self.kv[layer,1,:,pos:pos+n]=v.transpose(0,1)
            keys=self.kv[layer,0,:,:pos+n].repeat_interleave(qh//kh,dim=0)
            vals=self.kv[layer,1,:,:pos+n].repeat_interleave(qh//kh,dim=0)
            a=torch.nn.functional.scaled_dot_product_attention(q.transpose(0,1).unsqueeze(0),keys.unsqueeze(0),
                vals.unsqueeze(0),attn_mask=mask,dropout_p=0.).squeeze(0).transpose(0,1).reshape(n,qh*d)
            x=x+self.linear(a,base+'attn_output.weight')
            a=self.norm(x,self.norms[base+'ffn_norm.weight'],eps)
            scores=self.linear(a,base+'ffn_gate_inp.weight').sigmoid()
            chosen=(scores+self.norms[base+'exp_probs_b.bias']).topk(c['expert_used_count'],dim=-1,sorted=True).indices
            weights=scores.gather(1,chosen)
            weights=weights/weights.sum(-1,keepdim=True).clamp_min(6.103515625e-5)
            use_cpu=(n==1 and self.cpu_experts>0 and self.execution!='serial' and not self.reference)
            host_ids=self._hybrid().route(chosen,a) if use_cpu else chosen.cpu().tolist()
            if hasattr(self.store.gpu.cache,'observe_routes'):self.store.gpu.cache.observe_routes(layer,host_ids)
            # One expert read serves all positions in the current prefill chunk.
            positions={}
            for row,experts in enumerate(host_ids):
                for rank,expert in enumerate(experts):positions.setdefault(expert,[]).append((row,rank))
            outputs=torch.empty((n,c['expert_used_count'],c['embedding_length']),device='cuda',dtype=torch.float32)
            first_block=self.index.groups[layer].block(host_ids[0][0])
            if use_cpu and self.batch_executor.supports(first_block,'cuda'):
                outputs[0]=self._hybrid().run(layer,host_ids[0],first_block,a.contiguous())
            elif (2<=n<=8 and getattr(self.kernels,'verify_rows',0)>=n and not self.reference
                    and len(positions)<=self.store.gpu.slots
                    and self.batch_executor.supports(first_block,'cuda')):
                # One fused launch covers every verified token's selected
                # experts. Shared experts hold one lease and appear in several
                # input rows; all leases survive until GPU consumption finishes.
                self.decode.drain()
                leases={}
                try:
                    for expert in positions:
                        _,leases[expert]=self.store.acquire(layer,expert)
                    ordered=[leases[expert] for row in host_ids for expert in row]
                    owned=list(leases.values())
                    owner=WeightLease(ordered,lambda held=owned:[lease.close() for lease in held])
                    self.decode.executor.asynchronous=True
                    ticket=submit_expert(self.decode.executor,first_block,owner,a.contiguous(),'cuda')
                    self.decode.pending.append(ticket)
                    outputs=ticket.completion.value
                except BaseException:
                    torch.cuda.current_stream().synchronize()
                    for lease in leases.values():lease.close()
                    raise
            elif (n==1 and not self.reference and self.decode.mode!='baseline'
                    and self.batch_executor.supports(first_block,'cuda')):
                outputs[0]=self.decode.run(layer,host_ids[0],first_block,a.contiguous())
            elif n==1 and not self.reference and self.batch_executor.supports(first_block,'cuda'):
                leases=[];finished=False
                try:
                    # ABBA tests found no reliable benefit from splitting GPU
                    # residents from uploads. Keep one fused expert batch.
                    for expert in host_ids[0]:
                        _,lease=self.store.acquire(layer,expert);leases.append(lease)
                    group_lease=WeightLease(leases,lambda:[lease.close() for lease in leases])
                    with submit_expert(self.batch_executor,first_block,group_lease,a.contiguous(),'cuda') as ticket:
                        outputs[0]=ticket.result()
                    finished=True
                finally:
                    if not finished:torch.cuda.current_stream().synchronize()
                    for lease in leases:lease.close()
            else:
                uses=[p for expert_uses in positions.values() for p in expert_uses]
                metadata=torch.tensor([[p[0] for p in uses],
                    [p[0]*c['expert_used_count']+p[1] for p in uses]],device=a.device,dtype=torch.int64)
                from mana_engine.core.prefill_loan import routed_inputs
                with routed_inputs(self.store, layer, a, max(map(len, positions.values()))) as gather:
                    cursor=0;pending=[]
                    try:
                        for expert,uses in positions.items():
                            # At most two experts may still consume arena slots.
                            # Upload the next while the previous one computes.
                            if len(pending)>=2:pending[0].close();pending.pop(0)
                            count=len(uses);rows=metadata[0,cursor:cursor+count]
                            destinations=metadata[1,cursor:cursor+count]
                            block,lease=self.store.acquire(layer,expert)
                            try:
                                ticket=submit_expert(self.executor,block,lease,gather(rows),'cuda')
                            except BaseException:
                                lease.close();raise
                            pending.append(ticket)
                            if self.executor.asynchronous:value=ticket.completion.value
                            else:value=ticket.result()
                            outputs.view(-1,c['embedding_length']).index_copy_(0,destinations,value)
                            cursor+=count
                        for ticket in pending:ticket.close()
                    except BaseException as error:
                        if cuda_context_failed(error):
                            self.cuda_failed=True
                            raise RuntimeError(
                                f'MiniMax expert execution failed at layer {layer+1}, '
                                f'position {pos}, {n} input tokens, {len(pending)} outstanding. '
                                f'Restart the inference process. {error}') from error
                        for ticket in pending:ticket.close()
                        raise
            x=x+(outputs*weights.unsqueeze(-1)).sum(1)
            if layer in feature_layers:features.append(x.to(torch.bfloat16))
            if self.trace:self.routes.append(dict(position=pos,tokens=n,layer=layer,experts=host_ids))
            if self.progress:self.progress(dict(position=pos,tokens=n,layer=layer+1,layers=c['block_count']))
        self.used_context=pos+n
        self.store.retain()
        self.last_features=torch.cat(features,dim=-1) if features else None
        x=self.norm(x if all_logits else x[-1:],self.norms['output_norm.weight'],eps)
        logits=self.linear(x,'output.weight')
        torch.cuda.synchronize()
        self.decode.drain()
        return logits

    def generate(self,prompt,tokens=64,raw=False,on_token=None,messages=None,reuse_prefix=False,speculative_tokens=0,tools=None):
        """Generate with exact-token reuse of complete prior prefill chunks."""
        self._check_device()
        if self._compiled_decoder is not None and self._compiled_decoder.active:
            raise RuntimeError('cannot reenter an active native decoder')
        if speculative_tokens not in (0,1,3,7):raise ValueError('speculative tokens must be 0, 1, 3 or 7')
        if speculative_tokens and getattr(self,'draft',None) is None:
            raise ValueError('MiniMax speculative decoding requires a separately loaded DFlash draft')
        if speculative_tokens and reuse_prefix:
            raise ValueError('DFlash feature-prefix reuse is not implemented; disable prefix cache')
        self.feature_layers=self.draft.layer_ids if speculative_tokens else ()
        try:
            result=self._generate(prompt,tokens,raw,on_token,messages,reuse_prefix,speculative_tokens,tools)
            if reuse_prefix:
                ids=result['prompt_ids']
                retained=len(ids)//self.chunk*self.chunk
                self._prefix_tokens=tuple(ids[:retained])
                self._prefix_configuration=self._prefix_signature()
                result['prefix_cache']['retained_tokens']=retained
            return result
        except BaseException as error:
            if cuda_context_failed(error):
                self.cuda_failed=True
            # A partially executed layer/chunk must never become a cache hit.
            self._invalidate_prefix()
            raise
        finally:
            self.feature_layers=()
            self.last_features=None

    def _generate(self,prompt,tokens,raw,on_token,messages,reuse_prefix,speculative_tokens=0,tools=None):
        torch=self.torch
        ids,rendered=self.tokenizer.encode(prompt,raw,messages,tools=tools)
        if tokens<1 or not ids or len(ids)+tokens>self.context:
            raise ValueError('prompt plus requested generation exceeds context, or empty input')
        self.routes=[]
        before=self.store.stats()
        generated=[]
        first_stats=None
        first_time=None
        started=time.perf_counter()
        prefix_cache=self._begin_prompt(ids,reuse_prefix)
        spec=dict(enabled=bool(speculative_tokens),method='external-dflash' if speculative_tokens else 'none',
            draft_tokens=speculative_tokens,rounds=0,proposed_tokens=0,accepted_tokens=0,
            draft_seconds=0.,verify_seconds=0.,observe_seconds=0.)
        if speculative_tokens:self.draft.reset()
        with torch.inference_mode():
            prefill_step=getattr(self,'prefill_window',0) or self.chunk
            for pos in range(self.used_context,len(ids),prefill_step):
                logits=self.forward(ids[pos:pos+prefill_step])
                if speculative_tokens:
                    observed=time.perf_counter()
                    self.draft.observe(self.last_features,pos)
                    torch.cuda.synchronize()
                    spec['observe_seconds']+=time.perf_counter()-observed
            if self.native_decoder:
                if speculative_tokens:
                    raise ValueError('native MiniMax does not yet support external DFlash verification')
                from mana_engine.backends.shared.compiled_decoder import CompiledDecoder
                if self._compiled_decoder is None:
                    self._compiled_decoder=CompiledDecoder(self,0)
                def emit(token):
                    nonlocal first_time,first_stats
                    generated.append(token)
                    if first_time is None:
                        first_time=time.perf_counter()
                        first_stats=self.store.stats()
                    if on_token:
                        return on_token(generated,self.tokenizer.decode(generated))
                self._compiled_decoder.generate(logits,tokens,[self.tokenizer.eos],emit)
            else:
                token=int(logits.argmax(-1).item())
                generated.append(token)
                first_time=time.perf_counter()
                first_stats=self.store.stats()
                if on_token:on_token(generated,self.tokenizer.decode(generated))
                if speculative_tokens:
                    from mana_engine.adapters.minimax.minimax_speculative import generate_tail
                    generate_tail(self,generated,tokens,spec,on_token)
                else:
                    while generated[-1]!=self.tokenizer.eos and len(generated)<tokens:
                        logits=self.forward([generated[-1]])
                        generated.append(int(logits.argmax(-1).item()))
                        if on_token:on_token(generated,self.tokenizer.decode(generated))
        end=time.perf_counter()
        after=self.store.stats()
        decode_steps=len(generated)-1
        return dict(backend='mana_engine-minimax-native',quantization='original GGUF mixed types; no weight requantization',
            executor='dequant-F32 reference' if self.reference else 'CUDA quantized GEMV/F32 chunk GEMM',
            execution_mode=self.execution,
            decode_execution='native' if self.native_decoder else 'python',
            native_stats=self._compiled_decoder.stats() if self._compiled_decoder is not None else {},
            native_options=dict(cpu_handoff=self.native_handoff,expert_graph=self.native_transfer_graph,
                gpu_placement='online' if self.native_gpu_placement else 'fixed',batch_reuse=self.native_batch_reuse,
                                deferred_faults=self.native_deferred_faults,fault_group=self.native_fault_group,copy_engine=self.native_copy_engine,
                                gqa_broadcast=self.native_gqa_broadcast,attention=self.native_attention),
            prefill_window=self.prefill_window,prefill_reuse_stats=dict(getattr(self,'prefill_reuse_stats',{})),
            cpu_experts_per_layer=getattr(self,'cpu_experts',0),
            hybrid_cumulative_stats=self.hybrid.stats() if getattr(self,'hybrid',None) else None,
            host_registration=self.store.uploader.registration_stats() if self.store.uploader else None,
            upload_timing=('bounded expert pipeline; host staging/enqueue/reuse waits overlap GPU work; device copy time reported separately'
                           if self.store.uploader else 'synchronous staging/H2D/fence wall time'),
            policy=self.store.host.policy,gpu_policy=self.store.gpu.policy,decode_schedule=self.decode.mode,
            model=self.index.summary(),model_files=self.index.files,
            prompt=prompt,prompt_tokens=len(ids),prompt_ids=ids,generated_ids=generated,
            generated_ids_sha256=hashlib.sha256(bytes(str(generated),'ascii')).hexdigest(),
            text=self.tokenizer.decode(generated),output_tokens=len(generated),finish_reason='stop' if generated[-1]==self.tokenizer.eos else 'length',
            ttft_ms=(first_time-started)*1000,decode_tokens_per_second=decode_steps/(end-first_time) if decode_steps else None,
            model_load_seconds=self.load_seconds,
            request_seconds=end-started,decode_steps=decode_steps,
            request_stats={k:after[k]-before[k] for k in after},decode_stats={k:after[k]-first_stats[k] for k in after},
            managed_budget=self.store.budget.snapshot(),capacity_plan=self.capacity_plan,process_memory=process_memory(),
            cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated(),cuda_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
            direct_io=self.store.reader.direct,context=self.context,prefill_chunk=self.chunk,
            prefix_cache=prefix_cache,
            speculative=spec,
            draft_residency=(dict(path=self.draft.root,weight_bytes=self.draft.weight_bytes,
                cache_bytes=self.draft.cache_bytes,persistent_bytes=self.draft.resident_bytes,
                included_in_automatic_capacity=True) if getattr(self,'draft',None) is not None else None),
            expert_residency_upper_bound_bytes=(self.store.host.slots+self.store.gpu.slots)*self.store.host.stride,
            host_arena_committed_bytes=self.store.host.virtual.committed if self.store.host.virtual else self.store.host.slots*self.store.host.stride,
            host_cache_slot_bytes=self.store.host.cache.used,
            limitations=['single-request text and greedy decoding; no native MTP head; tool orchestration is handled by the caller',
                'external DFlash is opt-in; batched floating-point verification is not a universal bitwise parity guarantee',
                'FP32 accumulation differs from other kernels; no complete task-quality evaluation',
                'file read bytes are direct application requests, not physical NAND counters'],routes=self.routes)

    def close(self):
        if getattr(self,'closed',True):return
        if self._compiled_decoder is not None and self._compiled_decoder.active:
            raise RuntimeError('cannot close an active native decoder')
        self.closed=True
        self._invalidate_prefix()
        if self.cuda_failed:
            # After a fatal asynchronous error CUDA cannot release registrations
            # safely in-process. The dedicated worker must terminate.
            return
        self.torch.cuda.synchronize()
        if getattr(self,'_compiled_decoder',None) is not None:
            self._compiled_decoder.close()
            self._compiled_decoder=None
        if getattr(self,'hybrid',None) is not None:
            self.hybrid.close()
            self.hybrid=None
        if hasattr(self,'decode'):self.decode.close()
        self.norms.clear()
        self.kv=None
        self.last_features=None
        if getattr(self,'draft',None) is not None:self.draft.close()
        self.draft=None
        if self.store:self.store.close()
        self.store=None
        self.cos=self.sin=None
        self.torch.cuda.empty_cache()
