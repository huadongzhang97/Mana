"""Single-request DeepSeek V4 with bounded SSD/RAM/GPU expert residence."""
import hashlib
import time
from contextlib import nullcontext
from pathlib import Path

from mana_engine.adapters.deepseek.deepseek_weights import DeepSeekIndex
from mana_engine.core.execution import submit_expert, WeightLease
from mana_engine.core.weight_runtime import load_torch
from mana_engine.core.memory import process_memory, inference_capacity


class DeepSeekTokenizer:
    def __init__(self,root,thinking=False):
        from tokenizers import Tokenizer
        self.tokenizer=Tokenizer.from_file(str(Path(root)/'tokenizer.json'))
        self.thinking=thinking;self.eos=1

    def encode(self,prompt,raw=False,messages=None,tools=None,reasoning_effort=None):
        from mana_engine.adapters.deepseek.deepseek_encoding import encode_messages
        import copy,json
        rows=copy.deepcopy(messages or [dict(role='user',content=prompt)])
        if tools:
            if rows[0]['role']!='system':rows.insert(0,dict(role='system',content=''))
            rows[0]['tools']=tools
        for row in rows:
            for call in row.get('tool_calls',[]):
                f=call['function']
                if isinstance(f['arguments'],dict):f['arguments']=json.dumps(f['arguments'],ensure_ascii=False)
        text=prompt if raw else encode_messages(rows,
                                               thinking_mode='thinking' if (self.thinking if reasoning_effort is None else reasoning_effort!='off') else 'chat',
                                               reasoning_effort=None if reasoning_effort=='off' else reasoning_effort)
        return self.tokenizer.encode(text,add_special_tokens=False).ids,text

    def decode(self,ids):return self.tokenizer.decode(ids,skip_special_tokens=False)


class DeepSeekModel:
    def __init__(self,root,ram_gib=30,vram_gib=12,context=1024,chunk=64,policy='retained',
                 direct=True,reference=False,progress=None,trace=False,thinking=False,execution='optimized',pinned_ram_gib=64,gpu_policy=None,
                 decode_schedule='compact',decode_graphs=True,cpu_threads=16):
        if type(cpu_threads) is not int or not 1<=cpu_threads<=256:raise ValueError('invalid CPU thread count')
        started=time.perf_counter()
        self.index=DeepSeekIndex(root);self.config=c=self.index.config
        if execution not in ('optimized','serial'):raise ValueError('invalid execution mode')
        if decode_schedule not in ('async','compact','device'):raise ValueError('invalid decode schedule')
        if decode_schedule=='device' and (execution!='optimized' or reference or not decode_graphs):
            raise ValueError('device schedule requires optimized execution and decode graphs')
        if gpu_policy not in (None,'frequency','retained','reuse'):raise ValueError('invalid GPU cache policy')
        if pinned_ram_gib is not None and pinned_ram_gib<0:raise ValueError('pinned RAM cap must be nonnegative')
        self.execution=execution
        if policy not in ('frequency','retained') or not 1<=chunk<=min(256,context) or not 1<=context<=8192:
            raise ValueError('invalid policy/context/chunk (initial adapter context ceiling: 8192)')
        self.context,self.chunk,self.progress,self.trace=context,chunk,progress,trace
        self.used_context=0;self.routes=[];self.store=None;self.model=None;self.closed=False;self.graphs=None;self.device_decode=None
        self.torch=torch=load_torch()
        from mana_engine.adapters.deepseek import _deepseek_arch as arch
        from mana_engine.adapters.deepseek.deepseek_ops import DeepSeekKernels, install
        from mana_engine.backends.deepseek.deepseek_runtime import DeepSeekWeights, DeepSeekExecutor, DeepSeekBatchExecutor
        ram,gpu=inference_capacity(torch,ram_gib,vram_gib)
        if decode_schedule=='device':
            required=max(g.host_bytes for g in self.index.groups.values())*len(self.index.groups)
            if ram<required+128*2**20:
                raise MemoryError('device schedule requires %.2f GiB expert RAM plus workspace; use --ram-gib auto' % (required/2**30))
            if pinned_ram_gib is not None and pinned_ram_gib*2**30<required:
                raise ValueError('device schedule requires full host registration; use --pinned-ram-gib auto')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.set_num_threads(cpu_threads)
        self.kernels=DeepSeekKernels(reference);install(self.kernels)
        self.tokenizer=DeepSeekTokenizer(root,thinking)
        self.args=args=arch.ModelArgs(max_batch_size=1,max_seq_len=context,vocab_size=c['vocab_size'],
            dim=c['hidden_size'],moe_inter_dim=c['moe_intermediate_size'],n_layers=c['num_hidden_layers'],
            n_hash_layers=c['num_hash_layers'],n_mtp_layers=0,n_heads=c['num_attention_heads'],
            n_routed_experts=c['n_routed_experts'],n_shared_experts=c['n_shared_experts'],
            n_activated_experts=c['num_experts_per_tok'],score_func=c['scoring_func'],route_scale=c['routed_scaling_factor'],
            swiglu_limit=c['swiglu_limit'],q_lora_rank=c['q_lora_rank'],head_dim=c['head_dim'],
            rope_head_dim=c['qk_rope_head_dim'],norm_eps=c['rms_norm_eps'],o_groups=c['o_groups'],
            o_lora_rank=c['o_lora_rank'],window_size=c['sliding_window'],compress_ratios=tuple(c['compress_ratios']),
            compress_rope_theta=c['compress_rope_theta'],original_seq_len=c['rope_scaling']['original_max_position_embeddings'],
            rope_theta=c['rope_theta'],rope_factor=c['rope_scaling']['factor'],beta_fast=c['rope_scaling']['beta_fast'],
            beta_slow=c['rope_scaling']['beta_slow'],index_n_heads=c['index_n_heads'],index_head_dim=c['index_head_dim'],
            index_topk=c['index_topk'],hc_mult=c['hc_mult'],hc_sinkhorn_iters=c['hc_sinkhorn_iters'],hc_eps=c['hc_eps'],
            dtype='fp8',expert_dtype='fp4',scale_dtype='fp8')
        try:
            with torch.device('meta'),arch.set_dtype(torch.bfloat16):
                self.model=arch.Transformer(args)
                specs=dict(self.model.named_parameters())
                specs['head.weight']=torch.empty(specs['head.weight'].shape,dtype=torch.bfloat16)
            if set(specs)!=set(self.index.dense):
                raise ValueError('unsupported/missing dense tensors: '+str(sorted(set(specs)^set(self.index.dense))[:12]))
            for k,t in self.index.dense.items():
                if tuple(specs[k].shape)!=t.shape:raise ValueError('invalid dense shape: '+k)
            buffers=dict(self.model.named_buffers(remove_duplicate=False))
            kv_bytes=sum(b.numel()*b.element_size() for b in buffers.values())
            # Quantized GEMM dequantization, FP32 attention tiles, head chunks and allocator slack.
            workspace=max(768*2**20,chunk*(args.window_size+context//4)*args.head_dim*8+256*2**20)
            self.store=DeepSeekWeights(self.index,torch,specs,ram,gpu,kv_bytes,workspace,policy,direct,execution!='serial',gpu_policy)
            if self.store.uploader and pinned_ram_gib!=0:
                from mana_engine.core.cuda_upload import RegisteredPrefix
                limit=self.store.host.slots*self.store.host.stride if pinned_ram_gib is None else int(pinned_ram_gib*2**30)
                self.store.uploader.registered=RegisteredPrefix(torch,self.store.host,limit)
            self.executor=DeepSeekExecutor(torch,self.kernels,args.swiglu_limit,execution!='serial')
            self.batch_executor=DeepSeekBatchExecutor(self.store,self.kernels,torch,args.swiglu_limit)
            from mana_engine.core.gpu_decode import DecodePipeline
            self.decode=DecodePipeline(self.store,DeepSeekBatchExecutor(self.store,self.kernels,torch,args.swiglu_limit),torch,'deepseek')
            if execution=='optimized' and not reference:
                from mana_engine.backends.deepseek.deepseek_decode import DeepSeekDecode
                self.decode=DeepSeekDecode(self.store,self.kernels,torch,self.index.groups[0,0].block(0),args.n_activated_experts,args.swiglu_limit)
                self.decode.mode='compact' if decode_schedule=='device' else decode_schedule
            if execution=='serial':self.decode.mode='baseline'
            for name,value in self.store.dense.items():
                module,key=self._parent(name)
                setattr(module,key,torch.nn.Parameter(value,requires_grad=False))
            for module in self.model.modules():
                if isinstance(module,arch.Linear) and module.scale is not None:module.weight.scale=module.scale
                if isinstance(module,arch.MoE):module.expert_execute=self._experts
                if isinstance(module,arch.Block) and execution=='optimized' and not reference:
                    module.prefill_store=self.store
            arch.precompute_freqs_cis.cache_clear()
            with torch.device('cuda'):
                for name,b in buffers.items():
                    module,key=self._parent(name)
                    if key=='freqs_cis':
                        ratio=module.compress_ratio
                        b=arch.precompute_freqs_cis(args.rope_head_dim,context,args.original_seq_len if ratio else 0,
                            args.compress_rope_theta if ratio else args.rope_theta,args.rope_factor,args.beta_fast,args.beta_slow)
                    else:b=torch.full(b.shape,float('-inf') if key=='score_state' else 0,dtype=b.dtype,device='cuda')
                    setattr(module,key,b)
            if decode_schedule=='device':
                from mana_engine.backends.deepseek.deepseek_device import DeviceFFN
                self.device_decode=DeviceFFN(self);self.device_decode.install()
            elif decode_graphs and execution=='optimized' and not reference:
                from mana_engine.backends.deepseek.deepseek_decode import FFNGraphs
                self.graphs=FFNGraphs(self);self.graphs.install()
            self.load_seconds=time.perf_counter()-started
        except BaseException:
            self.close();raise

    def _parent(self,name):
        path,_,key=name.rpartition('.')
        return (self.model.get_submodule(path) if path else self.model),key

    def _experts(self,layer,x,weights,indices,*,loan=None):
        torch=self.torch;host=indices.cpu().tolist();positions={}
        if hasattr(self.store.gpu.cache,'observe_routes'):self.store.gpu.cache.observe_routes(layer,host)
        if (x.shape[0]==1 and self.execution=='optimized' and not self.kernels.reference
                and self.decode.mode=='compact'):
            pairs=sorted((e,r) for r,e in enumerate(host[0]))
            experts=[e for e,r in pairs];block=self.index.groups[layer,experts[0]].block(0)
            y=self.decode.run(layer,experts,block,x.contiguous(),weights,[r for e,r in pairs])
            if self.trace:self.routes.append(dict(position=self.used_context,tokens=1,layer=layer,experts=host))
            if self.progress:self.progress(dict(position=self.used_context,tokens=1,layer=layer+1,layers=self.args.n_layers))
            return y
        for row,experts in enumerate(host):
            for rank,expert in enumerate(experts):positions.setdefault(expert,[]).append((row,rank))
        # Ascending expert order matches the official reduction order.
        if (x.shape[0]==1 and self.execution=='optimized' and not self.kernels.reference
                and self.decode.mode!='baseline'):
            experts=sorted(positions)
            block=self.index.groups[layer,experts[0]].block(0)
            ordered=torch.cat([weights[:,positions[e][0][1]:positions[e][0][1]+1] for e in experts],dim=1)
            y=self.decode.run(layer,experts,block,x.contiguous(),ordered)
        elif x.shape[0]==1 and self.execution=='optimized' and not self.kernels.reference:
            leases=[];experts=sorted(positions);finished=False
            try:
                for expert in experts:
                    block,lease=self.store.acquire(layer,expert);leases.append(lease)
                combined=WeightLease(leases,lambda:[lease.close() for lease in leases])
                # Slices are views; cat gathers on the GPU without the tiny,
                # blocking index upload caused by a Python advanced index.
                ordered=torch.cat([weights[:,positions[e][0][1]:positions[e][0][1]+1]
                                   for e in experts],dim=1)
                with submit_expert(self.batch_executor,block,combined,(x.contiguous(),ordered),'cuda') as ticket:
                    y=ticket.result()
                finished=True
            finally:
                # A failed allocation must also drain copies targeting earlier leases.
                if not finished:torch.cuda.current_stream().synchronize()
                for lease in leases:lease.close()
        else:
            y=torch.zeros_like(x,dtype=torch.float32)
            # One metadata upload per layer, not several per selected expert.
            uses=[p for e in sorted(positions) for p in positions[e]]
            metadata=torch.tensor([[p[0] for p in uses],
                [p[0]*weights.shape[1]+p[1] for p in uses]],device=x.device,dtype=torch.int64)
            routed_weights=weights.flatten().index_select(0,metadata[1]).unsqueeze(-1)
            from mana_engine.core.prefill_loan import routed_inputs
            with routed_inputs(self.store, layer, x, max(map(len, positions.values())),owner=loan) as gather:
                cursor=0;pending=[]
                try:
                    for expert in sorted(positions):
                        if len(pending)>=2:pending[0].close();pending.pop(0)
                        count=len(positions[expert]);rows=metadata[0,cursor:cursor+count]
                        block,lease=self.store.acquire(layer,expert)
                        try:
                            ticket=submit_expert(self.executor,block,lease,
                                (gather(rows),routed_weights[cursor:cursor+count]),'cuda')
                        except BaseException:lease.close();raise
                        pending.append(ticket)
                        value=ticket.completion.value if self.executor.asynchronous else ticket.result()
                        # Unique row indices per expert; launches remain ordered.
                        y.index_add_(0,rows,value.float())
                        cursor+=count
                finally:
                    for ticket in pending:ticket.close()
        if self.trace:self.routes.append(dict(position=self.used_context,tokens=x.shape[0],layer=layer,experts=host))
        if self.progress:self.progress(dict(position=self.used_context,tokens=x.shape[0],layer=layer+1,layers=self.args.n_layers))
        return y

    def forward(self,ids):
        torch=self.torch
        if not ids or self.used_context+len(ids)>self.context:raise ValueError('context capacity exceeded')
        if self.used_context and len(ids)!=1:raise ValueError('incremental DeepSeek forward consumes one token')
        with torch.inference_mode(),(torch.device('cuda') if self.execution=='serial' else nullcontext()):
            logits=self.model(torch.tensor([ids],dtype=torch.int64,device='cuda'),self.used_context)
        self.used_context+=len(ids)
        if not (self.device_decode and self.device_decode.enabled and self.device_decode.seeded):self.store.retain()
        torch.cuda.synchronize()
        self.decode.drain()
        if self.device_decode and self.device_decode.enabled:self.device_decode.after_forward()
        return logits

    def reset(self):
        if self.device_decode:self.device_decode.begin_request()
        self.used_context=0;self.routes=[]
        for name,b in self.model.named_buffers():
            if name.endswith('freqs_cis'):continue
            b.fill_(float('-inf') if name.endswith('score_state') else 0)
        # Cached attention indices include their device in the cache key.

    def generate(self,prompt,tokens=64,raw=False,on_token=None,messages=None,tools=None,reasoning_effort=None):
        torch=self.torch;ids,rendered=self.tokenizer.encode(prompt,raw,messages,tools=tools,reasoning_effort=reasoning_effort)
        if tokens<1 or not ids or len(ids)+tokens>self.context:raise ValueError('prompt plus output exceeds context')
        self.reset();before=self.store.stats();generated=[];started=time.perf_counter()
        with torch.inference_mode():
            logits=self.forward(ids[:self.chunk])
            for token in ids[self.chunk:]:logits=self.forward([token])
            first_time=None;first_stats=None
            for step in range(tokens):
                token=int(logits.argmax(-1).item());generated.append(token)
                if first_time is None:first_time=time.perf_counter();first_stats=self.store.stats()
                if on_token:on_token(generated,self.tokenizer.decode(generated))
                if token==self.tokenizer.eos or step+1==tokens:break
                logits=self.forward([token])
        end=time.perf_counter();after=self.store.stats();decode_steps=len(generated)-1
        result=dict(backend='mana_engine-deepseek-native',quantization='original MXFP4 experts / FP8 dense; QAT activation simulation',
            executor='BF16 GEMM reference' if self.kernels.reference else 'SM86 encoded GEMV / BF16 prefill GEMM',
            execution_mode=self.execution,
            host_registration=self.store.uploader.registration_stats() if self.store.uploader else None,
            upload_timing=('host staging/enqueue/reuse waits; overlaps GPU work; device copy time reported separately'
                           if self.store.uploader else 'synchronous staging/H2D/fence wall time'),
            policy=self.store.host.policy,gpu_policy=self.store.gpu.policy,decode_schedule=self.decode.mode,
            decode_graphs=bool(self.graphs and self.graphs.saved),
            decode_graph_reserved_bytes=self.graphs.reserved_bytes if self.graphs else 0,
            model=self.index.summary(),model_files=self.index.files,
            prompt=prompt,prompt_tokens=len(ids),prompt_ids=ids,generated_ids=generated,
            generated_ids_sha256=hashlib.sha256(str(generated).encode('ascii')).hexdigest(),text=self.tokenizer.decode(generated),
            output_tokens=len(generated),finish_reason='stop' if generated[-1]==self.tokenizer.eos else 'length',
            thinking=self.tokenizer.thinking if reasoning_effort is None else reasoning_effort!='off',ttft_ms=(first_time-started)*1000,
            decode_tokens_per_second=decode_steps/(end-first_time) if decode_steps else None,decode_steps=decode_steps,
            model_load_seconds=self.load_seconds,request_seconds=end-started,
            request_stats={k:after[k]-before[k] for k in after},decode_stats={k:after[k]-first_stats[k] for k in after},
            managed_budget=self.store.budget.snapshot(),process_memory=process_memory(),
            cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated(),cuda_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
            direct_io=self.store.reader.direct,context=self.context,prefill_chunk=self.chunk,
            expert_residency_upper_bound_bytes=(self.store.host.slots+self.store.gpu.slots)*self.store.host.stride,
            host_arena_committed_bytes=self.store.host.virtual.committed if self.store.host.virtual else self.store.host.slots*self.store.host.stride,
            host_cache_slot_bytes=self.store.host.cache.used,
            limitations=['single-request greedy text; MTP/HTTP not implemented',
                'first prefill chunk is batched; subsequent prompt tokens use incremental execution',
                'same quantized weights and QAT operations, not claimed bitwise identical to TileLang reductions',
                'no full task-quality evaluation; direct read counters are not physical NAND counters'],routes=self.routes)
        if self.device_decode and self.device_decode.enabled:self.device_decode.describe_result(result)
        return result

    def close(self):
        if self.closed:return
        self.closed=True;self.torch.cuda.synchronize()
        if self.device_decode:self.device_decode.close();self.device_decode=None
        if self.graphs:self.graphs.close();self.graphs=None
        self.model=None
        if hasattr(self,'decode'):self.decode.close()
        if self.store:self.store.close()
        self.store=None
        self.torch.cuda.empty_cache()
