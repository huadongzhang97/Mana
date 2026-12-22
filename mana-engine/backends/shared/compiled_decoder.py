"""Generation-owned compiled control for MiniMax, MiMo and GLM.

Python prepares graph/state descriptors and services genuine SSD faults. Token
and layer loops, attention, routing transfers and expert execution run below
Python. Every published weight address has a pinned arena entry behind it.
"""
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
import heapq
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import time


def address(function):
    return ctypes.cast(function, ctypes.c_void_p).value


class CompiledDecodeMixin:
    native_decoder = False
    native_handoff = 'worker'
    native_copy_engine=False
    native_fault_group=0
    native_incremental_refresh=True
    native_gpu_placement=False
    native_batch_reuse=True
    native_gpu_interval=16
    native_gpu_copy_mib=1024
    native_transfer_graph = False
    native_wide_graphs = False
    native_deferred_faults = False
    prefill_window = 0
    prefill_micro = 128
    _compiled_decoder = None

    def check_native_idle(self):
        if self._compiled_decoder is not None and self._compiled_decoder.active:
            raise RuntimeError('cannot mutate model state during native generation')

    def _compiled(self):
        if (self._compiled_decoder is not None and
                getattr(self._compiled_decoder, 'compact_dense_gemv', False) != bool(getattr(self.store, 'compact_dense_gemv', False))):
            self.check_native_idle()
            self.close_compiled_decoder()
        if self._compiled_decoder is None:
            family=1 if self.store.index.architecture in ('mimo_v2','minimax_m2') else 2
            self._compiled_decoder=CompiledDecoder(self,family)
        return self._compiled_decoder

    def prepare_generation(self):
        if self.native_decoder:
            self._compiled()

    def generate_native(self,logits,max_tokens,eos=(),on_token=None):
        if not self.native_decoder:
            raise RuntimeError('compiled decode is not enabled')
        return self._compiled().generate(logits,max_tokens,eos,on_token)

    def forward_compiled(self,token,all_logits=False):
        logits=self._compiled().consume(token)
        return logits.reshape(1,-1) if all_logits else logits.reshape(-1)

    def release_native_epoch(self):
        if self._compiled_decoder is not None:
            self._compiled_decoder.release()
            self._compiled_decoder.detach_state()

    def native_stats(self):
        return self._compiled_decoder.stats() if self._compiled_decoder is not None else {}

    def close_compiled_decoder(self):
        if self._compiled_decoder is not None:
            self._compiled_decoder.close()
            self._compiled_decoder=None


class CompiledDecoder:
    def __init__(self, model, family):
        self.model, self.family = model, family
        self.t, self.store = model.torch, model.store
        self.compact_dense_gemv = bool(getattr(self.store, "compact_dense_gemv", False))
        self.segments, self.handles, self.pins = [], [], {}
        self.loaded_accesses = set()
        self.ctx, self.program = None, None
        self.active, self.closed = False, False
        self.faults = self.setup_seconds = 0
        self.committed_upload_bytes=0
        self.cpu = None
        self.stream = self.t.cuda.Stream()
        self.pool = self.t.cuda.graph_pool_handle()
        library=native_artifact_path('build/hf/decode_runtime.dll')
        manifest_path=project_path('build/hf/decode_runtime_manifest.json')
        if not library.exists() or not manifest_path.exists():
            raise RuntimeError('build the native decoder with python scripts/build_decode_runtime.py')
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if (manifest['source_sha256']!=hashlib.sha256((project_path('native/hf/decode_runtime.cpp')).read_bytes()).hexdigest()
                or manifest['dll_sha256']!=hashlib.sha256(library.read_bytes()).hexdigest()
                or any(hashlib.sha256((project_path(p)).read_bytes()).hexdigest()!=h for p,h in manifest.get('dependencies',{}).items())
                or manifest.get('device_dll_sha256')!=hashlib.sha256((native_artifact_path('build/hf/decode_device.dll')).read_bytes()).hexdigest()):
            raise RuntimeError('native decoder build is stale; run python scripts/build_decode_runtime.py')
        self.t.ops.load_library(str(library))
        self.ops = self.t.ops.mana_engine_decode
        self.device_kernels=ctypes.CDLL(str(native_artifact_path('build/hf/decode_device.dll')))
        self._spec = None
        try:
            with self.t.inference_mode():
                self._create_experts()
                self._capture()
        except BaseException:
            self.close()
            raise

    def _descriptor(self, value, key):
        if self.family == 0:
            base = value['data'].data_ptr()
            block = self.model.index.groups[key[0]].block(key[1])
            gate, up, down = block.tensors
            return [base,0,0,base+gate.nbytes,0,0,base+gate.nbytes+up.nbytes,0,0,base]
        group = self.store.index.groups[key]
        payload = self.store._expert_views(SimpleNamespace(value=value), group)
        from mana_engine.backends.shared.hf_expert_descriptor import CachedExpertPayload
        if not isinstance(payload,CachedExpertPayload):
            payload=CachedExpertPayload(payload)
        backend = self.cpu if value['data'].device.type == 'cpu' else self.store.kernels
        pointers = []
        for name in ('gate_proj','up_proj','down_proj'):
            pointers.extend(backend._cached_projection(payload,name).pointers)
        return list(pointers)+[value['data'].data_ptr()]

    def _create_experts(self):
        t,m,s,c = self.t,self.model,self.store,self.model.config
        if self.family == 0:
            from mana_engine.backends.minimax.minimax_hybrid import MiniMaxCpu
            self.cpu = MiniMaxCpu(t,m.cpu_threads)
            layers,experts,hidden,middle,topk = (c[k] for k in
                ('block_count','expert_count','embedding_length','expert_feed_forward_length','expert_used_count'))
            quota,threads = m.cpu_experts,m.cpu_threads
            functions=[address(self.cpu.dll.tm_cpu_ffn),0,0,0,address(m.kernels.gpu.tm_cuda_moe_pointers)]
        else:
            self.cpu=s.get_cpu_executor()
            layers,experts,hidden,middle,topk=(c[k] for k in
                ('num_hidden_layers','n_routed_experts','hidden_size','moe_intermediate_size','num_experts_per_tok'))
            quota,threads=s.cpu_experts,s.cpu_threads
            if quota<0:
                raise ValueError('compiled MiMo/GLM requires an explicit CPU expert quota')
            functions=[address(self.cpu.lib.hf_cpu_ffn)]+[address(getattr(s.kernels.dll,n)) for n in
                ('hf_grouped_gated','hf_grouped_gemv','hf_ordered_sum')]+[0]
        self.expert_bits=8 if self.family==2 or (self.family==1 and s.index.architecture=="minimax_m2") else 4
        self.layers,self.experts,self.topk=layers,experts,topk
        self.hidden,self.middle=hidden,middle
        if s.host.slots<topk:
            raise ValueError('native decode needs RAM capacity for at least one selected expert set')
        stride=s.host.stride
        offsets=t.full((layers,9),-1,dtype=t.int64)
        sizes=t.zeros(layers,dtype=t.int64)
        down=t.zeros(layers,dtype=t.int64)
        # Metadata views over one temporary block; no weights are loaded.
        dummy=t.empty(stride,dtype=t.uint8)
        for layer in range(layers):
            key=layer,0
            if self.family==0:
                block=m.index.groups[layer].block(0)
                sizes[layer]=block.encoded_bytes
                down[layer]=int(block.tensors[2].quantization.storage_dtype)
            elif key not in s.index.groups:
                continue
            else:
                sizes[layer]=sum(v.nbytes for v in s.index.groups[key].values())
            pointers=self._descriptor({'data':dummy},key)
            offsets[layer]=t.tensor([p-dummy.data_ptr() if p else -1 for p in pointers[:9]])
        self.ctx=self.ops.create([self.family,layers,experts,hidden,middle,topk,quota,threads,
            t.cuda.current_device(),stride,int(float(c.get('swiglu_limit',7))*1000000),self.expert_bits,2 if c.get('expert_accumulation')=='bf16_step' else self.family],
            functions,offsets,sizes,down)
        self.ops.configure_handoff(self.ctx,[address(m.kernels.gpu.tm_cuda_moe_device) if self.family==0 else
            address(getattr(s.kernels.dll,'hf_device_ffn_fp8_silu' if self.family==1 and self.expert_bits==8 else 'hf_device_ffn')),address(self.device_kernels.tm_decode_select),
            address(self.device_kernels.tm_decode_join),address(self.device_kernels.tm_decode_select_only)])

    def _graph(self, function, inputs, states=()):
        from mana_engine.backends.shared.hf_decode_graph import CudaGraphSegment
        from mana_engine.backends.shared.stateful_decode_graph import StatefulCudaGraphSegment
        cls=StatefulCudaGraphSegment if states else CudaGraphSegment
        args=(self.t,function,states) if states else (self.t,function)
        state_options=dict(commit_first_replay=False) if states else {}
        segment=cls(*args,stream=self.stream,pool=self.pool,keep_graph=True,**state_options)
        self.segments.append(segment)
        result=segment(*inputs)
        outputs=list(result) if isinstance(result,(tuple,list)) else [result]
        if any(not isinstance(v,self.t.Tensor) for v in outputs):
            raise TypeError('compiled graph outputs must all be tensors')
        handle=self.ops.graph_create(segment.graph.raw_cuda_graph(),list(segment.static_inputs),outputs)
        self.handles.append(handle)
        return handle,outputs

    def _capture(self):
        t,m,s,c=self.t,self.model,self.store,self.model.config
        started=time.perf_counter()
        before=t.cuda.memory_allocated()
        empty=t.empty(0,device='cuda')
        spec=dict(family=self.family,layer_count=self.layers,context=m.context,ctx=self.ctx,
            pool_size=1,index_topk=1,index_dim=1,dequant_fn=0,gemv_fn=0,
            latent_store_fn=0,latent_gather_fn=0,
            embedding=0,head=0,phase0=0,phase1=0,checkpoint=0,rollback=0,graphs=[],geometry=[],sparse=[],
            kv=empty,cos=empty,sin=empty,empty=empty)
        for name in ('keys','values','sinks','latents','index_keys','index_gates','pooled','apes','kv_weights','kv_scales'):
            spec[name]=[empty for _ in range(self.layers)]
        token=t.zeros(1,device='cuda',dtype=t.int64)
        dtype=t.float32 if self.family==0 else t.bfloat16
        hidden=t.zeros((1,self.hidden),device='cuda',dtype=dtype)
        if self.family==0:
            item=m.index.dense['token_embd.weight']
            stride=item.nbytes//item.shape[0]
            def embedding(ids):
                data=s.dense[item.name].view(item.shape[0],stride).index_select(0,ids).flatten()
                return m.kernels.dequant(data,(1,self.hidden),item.qtype)
            spec['kv'],spec['cos'],spec['sin']=m.kv,m.cos,m.sin
            spec['attention_fn']=address(self.device_kernels.tm_f32_attention)
        else:
            prefix='model' if self.family==1 else 'model.language_model'
            def embedding(ids):
                value=s.tensor(prefix+'.embed_tokens.weight').index_select(0,ids)
                return value if self.family==1 else value.unsqueeze(1).expand(-1,c['hc_mult'],-1).contiguous()
        spec['embedding'],_=self._graph(embedding,(token,))
        if self.family==1:
            phases={}
            for name,swa in (('phase0',False),('phase1',True)):
                # Full-attention-only checkpoints have no sliding-window
                # frequency table. Bind the unused slot to an existing graph;
                # never manufacture an absent attention mode or its parameters.
                mode=swa if swa in m._inv_freq else next(iter(m._inv_freq))
                if mode not in phases:
                    phases[mode],_=self._graph(lambda p,mode=mode:m._rope_phase(p,mode,dtype),(token,))
                spec[name]=phases[mode]
        if self.family==2:
            spec.update(pool_size=m.pool_size,index_topk=c['index_topk'],index_dim=m.index_dim,
                dequant_fn=address(s.kernels.dll.hf_dequant),gemv_fn=address(s.kernels.dll.hf_gemv))
        if self.family==2 and getattr(m,'latent_kernels',None) is not None:
            spec['latent_store_fn']=address(m.latent_kernels.dll.glm_latent_store)
            spec['latent_gather_fn']=address(m.latent_kernels.dll.glm_latent_gather)
        for layer in range(self.layers):
            if self.family==0:
                geometry,graphs,sparse=self._mini_layer(layer,hidden)
            elif self.family==1:
                geometry,graphs,sparse=self._mimo_layer(layer,hidden,spec)
            else:
                geometry,graphs,sparse=self._glm_layer(layer,hidden,spec)
            spec['geometry'].append(geometry)
            spec['graphs'].append(graphs if len(graphs)==7 else graphs+[0])
            spec['sparse'].append(sparse)
        if self.family==0:
            def head(x):
                return m.linear(m.norm(x,m.norms['output_norm.weight'],c['attention.layer_norm_rms_epsilon']),'output.weight')
        elif self.family==1:
            def head(x):
                h=m._norm(x,s.tensor('model.norm.weight'))
                return s.linear(h,'model.embed_tokens' if c.get('tie_word_embeddings',False) else 'lm_head').float(),h
        else:
            def head(x):
                h=m._norm(x.mean(1),'model.language_model.norm.weight')
                return s.linear(h,'lm_head').float(),h
        head_input=hidden if self.family!=2 else hidden.unsqueeze(1).expand(-1,c['hc_mult'],-1).contiguous()
        spec['head'],_=self._graph(head,(head_input,))
        if self.family==2:
            live=[value for state in m.states.values() for name,value in state.items() if name in ('conv','recurrent')]
            saved=[value.clone() for value in live]
            def checkpoint(ids):
                for target,value in zip(saved,live):target.copy_(value)
                return ids
            def rollback(ids):
                for target,value in zip(live,saved):target.copy_(value)
                return ids
            spec['checkpoint'],_=self._graph(checkpoint,(token,))
            spec['rollback'],_=self._graph(rollback,(token,),tuple(live))
        from mana_engine.backends.shared.compiled_decode_program import DecodeProgram
        self.program=t.jit.script(DecodeProgram(spec))
        if 'prim::PythonOp' in str(self.program.forward_token.graph)+str(self.program.run.graph):
            raise RuntimeError('compiled decoder unexpectedly contains Python callbacks')
        t.cuda.synchronize()
        self.graph_bytes=max(0,t.cuda.memory_allocated()-before)
        if self.graph_bytes>512*2**20:
            raise MemoryError('compiled graph workspace exceeded 512 MiB')
        self._spec={name:spec[name] for name in ('geometry','sparse')}
        self.setup_seconds=time.perf_counter()-started

    def _mini_layer(self,layer,hidden):
        m,t,c=self.model,self.t,self.model.config
        base='blk.%d.'%layer
        qh,kh,d=(c[k] for k in ('attention.head_count','attention.head_count_kv','attention.key_length'))
        eps=c['attention.layer_norm_rms_epsilon']
        def pre(x,cos,sin):
            a=m.norm(x,m.norms[base+'attn_norm.weight'],eps)
            q=m.norm(m.linear(a,base+'attn_q.weight'),m.norms[base+'attn_q_norm.weight'],eps).reshape(1,qh,d)
            k=m.norm(m.linear(a,base+'attn_k.weight'),m.norms[base+'attn_k_norm.weight'],eps).reshape(1,kh,d)
            v=m.linear(a,base+'attn_v.weight').reshape(1,kh,d)
            return m.kernels.rope(q,cos,sin,c['rope.dimension_count']),m.kernels.rope(k,cos,sin,c['rope.dimension_count']),v
        def post(residual,attention):
            x=residual+m.linear(attention,base+'attn_output.weight')
            h=m.norm(x,m.norms[base+'ffn_norm.weight'],eps)
            scores=m.linear(h,base+'ffn_gate_inp.weight').sigmoid()
            ids=(scores+m.norms[base+'exp_probs_b.bias']).topk(c['expert_used_count'],dim=-1,sorted=True).indices
            weights=scores.gather(1,ids)
            return x,h,ids,weights/weights.sum(-1,keepdim=True).clamp_min(6.103515625e-5)
        a,_=self._graph(pre,(hidden,m.cos[:1,None,:],m.sin[:1,None,:]))
        b,_=self._graph(post,(hidden,t.zeros((1,qh*d),device='cuda')))
        return [qh,kh,d,d,0],[a,b,0,0,0,0],True

    def _mimo_layer(self,layer,hidden,spec):
        from mana_engine.adapters.mimo.mimo import _attention_geometry
        from mana_engine.backends.shared.hf_decode_graph import mimo_pre_attention, mimo_post_attention
        m,t,c,s=self.model,self.t,self.model.config,self.store
        swa,h,kh,d,vd=_attention_geometry(c,layer)
        window=c['sliding_window'] if swa else 0
        if m.keys[layer] is None:
            m.keys[layer]=t.empty((kh,0 if swa else m.context,d),device=m.device,dtype=hidden.dtype)
            m.values[layer]=t.empty((kh,0 if swa else m.context,vd),device=m.device,dtype=hidden.dtype)
        spec['keys'][layer],spec['values'][layer]=m.keys[layer],m.values[layer]
        if c.get('add_swa_attention_sink_bias' if swa else 'add_full_attention_sink_bias',False):
            spec['sinks'][layer]=s.tensor('model.layers.%d.self_attn.attention_sink_bias'%layer)
        phase=m._rope_phase(t.zeros(1,device=m.device,dtype=t.int64),swa,hidden.dtype)
        a,_=self._graph(lambda x,co,si:mimo_pre_attention(m,layer,x,co,si),(hidden,*phase))
        sparse=bool(c.get('n_routed_experts') and c['moe_layer_freq'][layer])
        def post(x,attn):
            values=mimo_post_attention(m,layer,x,attn)
            return values if sparse else (values[0],)
        b,_=self._graph(post,(hidden,t.zeros((1,h*vd),device=m.device,dtype=hidden.dtype)))
        return [h,kh,d,vd,window],[a,b,0,0,0,0],sparse

    def _glm_layer(self,layer,hidden,spec):
        from mana_engine.backends.shared.hf_glm_decode_graph import glm_pre_attention, glm_post_attention, glm_post_ffn
        m,t,c,s=self.model,self.t,self.model.config,self.store
        p='model.language_model.layers.%d'%layer
        streams=hidden.unsqueeze(1).expand(-1,c['hc_mult'],-1).contiguous()
        state=m.states[layer]
        wide=0
        if c['layer_types'][layer]=='linear_attention':
            def combined(x):
                pre=glm_pre_attention(m,layer,x)
                value=m._kda(pre[0],layer,p+'.self_attn')
                return glm_post_attention(m,layer,x,value,pre[1],pre[2])
            # These outputs remain live across the shared/expert MLP and the
            # post-FFN graph. Allocate them before capturing those consumers:
            # otherwise a shared pool may place them in an earlier graph's
            # freed FP8 expansion workspace, which that graph overwrites.
            wide,_=self._graph(combined,(streams,),(state['conv'],state['recurrent']))
        a,pre=self._graph(lambda x:glm_pre_attention(m,layer,x),(streams,))
        b,post=self._graph(lambda x,v,po,co:glm_post_attention(m,layer,x,v,po,co),(streams,hidden,pre[1],pre[2]))
        after,_=self._graph(lambda x,v,po,co:glm_post_ffn(m,x,v,po,co),(streams,hidden,post[2],post[3]))
        sparse=c['mlp_layer_types'][layer]=='sparse'
        mlp,_=self._graph(lambda x:m._mlp(x,p+('.mlp.shared_experts.' if sparse else '.mlp.')),(hidden,))
        h,qd,vd=c['num_attention_heads'],c['qk_nope_head_dim'],c['v_head_dim']
        if c['layer_types'][layer]=='linear_attention':
            attn,_=self._graph(lambda x:m._kda(x,layer,p+'.self_attn'),(hidden,),(state['conv'],state['recurrent']))
            return [h,1,qd,vd,-1],[a,b,after,attn,mlp,0,wide],sparse
        ap=p+'.self_attn'
        def dsa_pre(x):
            qr=m._norm(s.linear(x,ap+'.q_a_proj'),ap+'.q_a_layernorm.weight')
            query=s.linear(qr,ap+'.q_b_proj').reshape(-1,h,qd)
            latent=m._norm(s.linear(x,ap+'.kv_a_proj_with_mqa'),ap+'.kv_a_layernorm.weight')
            ip=ap+'.indexer'
            iq=s.linear(qr,ip+'.wq_b').reshape(-1,c['index_n_heads'],m.index_dim)
            ik=t.nn.functional.layer_norm(s.linear(x,ip+'.wk'),(m.index_dim,),
                s.tensor(ip+'.k_norm.weight'),s.tensor(ip+'.k_norm.bias'),eps=1e-6)
            gate=t.nn.functional.linear(x,s.tensor(ip+'.index_kpool_compress_gate'))
            weights=s.linear(x,ip+'.weights_proj').float()*c['index_n_heads']**-0.5
            return query,latent,iq,ik,gate,weights
        attn,_=self._graph(dsa_pre,(hidden,))
        out,_=self._graph(lambda x:s.linear(x,ap+'.o_proj'),(t.zeros((1,h*vd),device=m.device,dtype=hidden.dtype),))
        for dst,src in (('latents','latent'),('index_keys','keys'),('index_gates','gates'),('pooled','pooled')):
            spec[dst][layer]=state[src]
        spec['apes'][layer]=s.tensor(ap+'.indexer.index_kpool_compress_ape').float()
        name=ap+'.kv_b_proj.weight'
        if name in s._compact_specs:
            spec['kv_weights'][layer],spec['kv_scales'][layer]=s._load_compact_dense(name)
        else:
            spec['kv_weights'][layer]=s.tensor(name)
        return [h,1,qd,vd,0],[a,b,after,attn,mlp,out],sparse

    def _drain(self):
        s=self.store
        if self.family==0:
            self.model.decode.drain()
        else:
            s.reap(force=True)
            if s._hybrid is not None:
                s._hybrid._wait_output_dma()
        if s.uploader is not None:
            s.uploader.flush()
        self.t.cuda.synchronize()

    def release(self):
        if self.active:
            raise RuntimeError('cannot release active compiled decoder')
        for raw,entry in reversed(tuple(self.pins.values())):
            raw.release(entry)
        self.pins.clear()
        self.loaded_accesses = set()

    def detach_state(self):
        if self.active:
            raise RuntimeError('cannot detach active decoder state')
        if self.family==1 and self.program is not None:
            # SWA replaces window tensors while prefill advances. Holding the
            # old windows here would double their residence on later requests.
            self.program.keys=[]
            self.program.values=[]

    def _publish(self):
        self.release()
        tables=[]
        try:
            for tier,arena in enumerate((self.store.host,self.store.gpu)):
                table=[[[0]*10 for _ in range(self.experts)] for _ in range(self.layers)]
                raw=arena.cache.cache
                with raw.lock:
                    for key,original in tuple(raw.entries.items()):
                        if not original.ready:
                            raise RuntimeError('unfinished expert load at native boundary')
                        used=original.used
                        entry=raw.acquire(key)
                        entry.used=used
                        self.pins[tier,key]=(raw,entry)
                        if key[0]<self.layers:
                            table[key[0]][key[1]]=self._descriptor(entry.value,key)
                tables.append(self.t.tensor(table,dtype=self.t.int64))
            self.ops.publish(self.ctx,*tables)
        except BaseException:
            self.release()
            raise

    def _resolve(self):
        program=getattr(self,'program',None)
        if program is not None and program.transactional:
            # After one rollback, replay the failed group with per-layer faults.
            # This guarantees progress even when RAM cannot hold its working set.
            # The following group may re-enable deferral; group=0 retains the
            # conservative whole-request fallback.
            program.transactional=False
            self.ops.set_deferred(self.ctx,False)
        layer,*experts=self.ops.fault(self.ctx)
        if layer<0 or len(experts)!=self.topk:
            raise RuntimeError('invalid native SSD fault')
        host=self.store.host
        raw=host.cache.cache
        required={(layer,e) for e in experts}
        missing=[key for key in required if key not in raw.entries and key not in self.store.gpu.cache.entries]
        if not missing:
            raise RuntimeError('native fault does not identify an absent expert')
        host.cache.flush_retention()
        need=max(0,len(missing)-len(host.free))
        victims=heapq.nsmallest(need,(e for e in raw.entries.values()
            if e.key not in required and e.ready and e.pins==1 and (0,e.key) in self.pins),
            key=lambda e:(raw.score(e.key),e.generation))
        if len(victims)!=need:
            raise MemoryError('native SSD fault cannot evict leased weights')
        changed={}
        for entry in victims:
            self.pins.pop((0,entry.key))
            raw.release(entry)
            changed[entry.key]=[0]*10
        # Only selected victims may be evicted. Every other exported address
        # remains pinned while the missing original bytes enter the host arena.
        with ExitStack() as stack:
            for key in missing:
                lease=(self.store.acquire_host(*key)[1] if self.family==0 else self.store._acquire_host(key))
                stack.callback(lease.close)
                # The ordinary loader has already recorded this demand. The
                # resumed expert must not count the same miss again as a hit.
                self.loaded_accesses.add(key)
                original=raw.entries[key]
                used=original.used
                entry=raw.acquire(key)
                entry.used=used
                self.pins[0,key]=(raw,entry)
                changed[key]=self._descriptor(lease.value,key)
            # A free slot may leave an unpinned candidate unevicted.
            for victim in victims:
                if raw.entries.get(victim.key) is victim:
                    used=victim.used
                    raw.acquire(victim.key)
                    victim.used=used
                    self.pins[0,victim.key]=(raw,victim)
                    changed[victim.key]=self._descriptor(victim.value,victim.key)
            changed={key:value for key,value in changed.items() if key[0]<self.layers}
            slots=self.t.tensor([layer*self.experts+expert for layer,expert in changed],dtype=self.t.int64)
            descriptors=self.t.tensor(list(changed.values()),dtype=self.t.int64)
            self.ops.update_host(self.ctx,slots,descriptors)
        self.faults+=1

    def _commit(self):
        """Feed causal native accesses back into the existing retention policy."""
        if not hasattr(self.store,'host'):  # Independent dense test adapters.
            return
        trace=self.ops.trace(self.ctx)
        if getattr(self,'placement',None) is not None:self.placement.observe(trace)
        last=max(i for i,sparse in enumerate(self._spec['sparse']) if sparse)
        from mana_engine.core.weight_runtime import BoundedCache
        arenas=(self.store.host,self.store.gpu)
        from mana_engine.core.gpu_cache import ReuseRetention
        policies=(BoundedCache,ReuseRetention) if getattr(getattr(self,'model',None),'native_batch_reuse',True) else (BoundedCache,)
        if all(type(arena.cache) in policies and arena.cache.adaptive
               and not getattr(arena.cache,'observations',{}) for arena in arenas):
            steps=[[],[]]
            pending=[[],[]]
            for offset in range(0,len(trace),self.topk+1):
                layer=trace[offset]
                for expert in trace[offset+1:offset+1+self.topk]:
                    key=layer,expert
                    tier=int(key in self.store.gpu.cache.entries)
                    if tier==0 and key in self.loaded_accesses:
                        self.loaded_accesses.remove(key)
                        continue
                    pending[tier].append(arenas[tier].cache.entries[key])
                if layer==last:
                    for tier in (0,1):
                        steps[tier].append(pending[tier])
                        pending[tier]=[]
            for tier,arena in enumerate(arenas):
                # The existing fixed-resident API advances each token's demand
                # window exactly, rebuilding derived retention ordering once.
                arena.cache.record_fixed_resident_steps(steps[tier])
                for entry in pending[tier]:
                    self._record_access(arena.cache,entry)
            trace=[]  # Only nonstandard policies use tokenwise selection below.
        for offset in range(0,len(trace),self.topk+1):
            layer=trace[offset]
            for expert in trace[offset+1:offset+1+self.topk]:
                key=layer,expert
                arena=self.store.gpu if key in self.store.gpu.cache.entries else self.store.host
                if arena is self.store.host and key in self.loaded_accesses:
                    self.loaded_accesses.remove(key)
                    continue
                cache=arena.cache
                entry=cache.entries[key]
                self._record_access(cache,entry)
            if layer==last:
                for arena in (self.store.host,self.store.gpu):
                    arena.cache._retention_dirty=False
                    arena.retain()
        uploaded=self.ops.stats(self.ctx)[3]
        self.store.upload_bytes+=uploaded-self.committed_upload_bytes
        self.committed_upload_bytes=uploaded

    @staticmethod
    def _record_access(cache,entry):
        key=entry.key
        cache.max_entry_bytes=max(cache.max_entry_bytes,entry.size)
        cache.sizes[key]=entry.size
        cache.history[key]=cache.history.get(key,0)+1
        cache.clock+=1
        cache.last[key]=cache.clock
        cache.hits+=1
        entry.used=True
        if cache.adaptive:
            cache.step_counts[key]+=1
            # As with ordinary acquire(), demand updates do not advance the
            # retained set in the middle of a token. Every entry is leased;
            # final release or the token boundary rebuilds its eviction index.

    def _sync_state(self):
        if self.family==0:
            self.model.used_context=self.program.position
        else:
            self.model.position=self.program.position
            if self.family==2 and self.program.last_hidden.numel():
                self.model.last_hidden=self.program.last_hidden
            if self.family==1:
                self.model.keys=list(self.program.keys)
                self.model.values=list(self.program.values)
                if self.program.last_hidden.numel():
                    self.model.last_hidden=self.program.last_hidden

    def _prepare_state(self,logits):
        m,t=self.model,self.t
        self._drain()
        self.ops.configure_cpu(self.ctx,m.cpu_experts if self.family==0 else self.store.cpu_experts,
            address(self.cpu.dll.tm_cpu_ffn) if self.family==0 else address(self.cpu.lib.hf_cpu_ffn))
        self.ops.set_handoff(self.ctx,getattr(m,'native_handoff','worker')=='persistent')
        self.ops.set_copy_engine(self.ctx,bool(getattr(m,'native_copy_engine',False)))
        self.ops.set_incremental_refresh(self.ctx,bool(getattr(m,'native_incremental_refresh',False)))
        self.ops.set_transfer_graph(self.ctx,bool(getattr(m,'native_transfer_graph',False)))
        self.ops.set_deferred(self.ctx,bool(getattr(m,'native_deferred_faults',False)))
        registration=getattr(getattr(self.store,'uploader',None),'registered',None)
        self.ops.set_registration(self.ctx,list(registration.regions) if registration else [],
                                  list(registration.ends) if registration else [])
        if self.family==1:
            for layer,geometry in enumerate(self._spec['geometry']):
                if m.keys[layer] is None:
                    _,kh,d,vd,window=geometry
                    m.keys[layer]=t.empty((kh,0 if window else m.context,d),device=m.device,dtype=t.bfloat16)
                    m.values[layer]=t.empty((kh,0 if window else m.context,vd),device=m.device,dtype=t.bfloat16)
            self.program.keys=list(m.keys)
            self.program.values=list(m.values)
        self.program.start(logits,m.used_context if self.family==0 else m.position)
        self.program.window_stop=0
        self.program.wide_graphs=bool(getattr(m,'native_wide_graphs',False))
        self.program.transactional=bool(getattr(m,'native_deferred_faults',False))
        group=getattr(m,'native_fault_group',0)
        if type(group) is not int or not 0<=group<=128:
            raise ValueError('native fault group must be in 0..128')
        self.program.fault_group=group if self.program.transactional else 0
        self.program.resume_group=-1
        self.program.gqa_broadcast=bool(getattr(m,'native_gqa_broadcast',False))
        self.program.native_attention=bool(getattr(m,'native_attention',False))
        self._publish()

    def consume(self,token):
        with self.t.inference_mode():
            return self._consume(token)

    def _consume(self,token):
        if self.closed or self.active:
            raise RuntimeError('compiled decoder is closed or busy')
        vocab=(self.model.index.dense['token_embd.weight'].shape[0] if self.family==0
               else self.model.config['vocab_size'])
        if type(token) is not int or not 0<=token<vocab:
            raise ValueError('invalid token ID')
        self.placement=None
        self._prepare_state(self.t.empty(0,device='cuda'))
        try:
            while True:
                self.ops.begin(self.ctx,0)
                self.active=True
                try:
                    complete=self.program.forward_token(token)
                finally:
                    try:
                        self.ops.end(self.ctx)
                    finally:
                        self.active=False
                self._commit()
                if complete:
                    break
                self._resolve()
            self._sync_state()
            return self.program.logits
        finally:
            self.release()
            self.detach_state()
            if self.program.pending>=0:
                self.program.pending=-1
                self.program.stage=[]

    def generate(self,logits,max_tokens,eos=(),on_token=None):
        with self.t.inference_mode():
            return self._generate(logits,max_tokens,eos,on_token)

    def _generate(self,logits,max_tokens,eos=(),on_token=None):
        if self.closed or self.active:
            raise RuntimeError('compiled decoder is closed or busy')
        m,t=self.model,self.t
        position=m.used_context if self.family==0 else m.position
        if max_tokens<0 or position+max(0,max_tokens-1)>m.context:
            raise ValueError('generation exceeds context capacity')
        self.placement=None
        self._prepare_state(logits)
        if max_tokens and getattr(m,'native_gpu_placement',False):
            from mana_engine.backends.shared.online_placement import NativeOnlinePlacement
            if m.native_gpu_interval not in (8,16,32):raise ValueError('native GPU interval must be 8, 16 or 32')
            self.placement=NativeOnlinePlacement(self,max_tokens)
            self.program.window_stop=m.native_gpu_interval
        errors=[]
        def emit(token):
            try:
                return int(bool(on_token(int(token)))) if on_token else 0
            except BaseException as error:
                errors.append(error)
                return 1
        callback=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.c_int64)(emit)
        try:
            while True:
                self.ops.begin(self.ctx,address(callback))
                self.active=True
                try:
                    status=self.program.run(max_tokens,list(eos))
                finally:
                    try:
                        self.ops.end(self.ctx)
                    finally:
                        self.active=False
                self._commit()
                if status==0:
                    break
                if status==2:
                    remaining=max_tokens-len(self.program.output_ids)
                    interval=self.placement.boundary(remaining)
                    self.program.window_stop=len(self.program.output_ids)+interval
                    continue
                self._resolve()
            self._sync_state()
            if errors:
                raise errors[0]
            ids=list(self.program.output_ids)
            return dict(token_ids=ids,consumed_ids=ids[:-1],logits=self.program.logits,retention_committed=True)
        finally:
            self.release()
            self.detach_state()
            if self.program.pending>=0:
                # Caller resets/discards recurrent history after a failed request.
                self.program.pending=-1
                self.program.stage=[]
                self.program.need_consume=False

    def stats(self):
        values=self.ops.stats(self.ctx) if self.ctx is not None else [0]*8
        result=dict(zip(('native_jobs','native_cpu_experts','native_gpu_experts','native_upload_bytes',
            'native_cpu_ns','native_cpu_wait_ns','native_emitted_tokens','native_scratch_bytes'),values))
        result.update(native_faults=self.faults,native_setup_seconds=self.setup_seconds,
                      native_graph_bytes=getattr(self,'graph_bytes',0),
                      native_fault_group_layers=int(self.program.fault_group) if self.program is not None else 0)
        if self.ctx is not None:
            result.update(zip(('native_service_jobs','native_route_fences','native_transfer_graph_replays',
                'native_staged_expert_bytes','native_token_rollbacks','native_token_fences','native_capture_drains','native_empty_dma_completions'),self.ops.handoff_stats(self.ctx)))
        if getattr(self,'placement',None) is not None:result.update(self.placement.stats())
        return result

    def close(self):
        if self.closed:
            return
        if self.active:
            raise RuntimeError('cannot close active compiled decoder')
        self.t.cuda.synchronize()
        self.release()
        if self.ctx is not None:
            self.ops.close(self.ctx)
            self.ctx=None
        for handle in reversed(self.handles):
            self.ops.close(handle)
        self.handles.clear()
        self.program=None
        self.placement=None
        for segment in self.segments:
            segment.close(synchronize=False)
        self.segments.clear()
        self.closed=True
