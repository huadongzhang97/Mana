"""Experimental GPU-owned RAM/GPU expert cache for single-stream decode.

Original expert bytes are leased and mapped for the full lifetime. The GPU owns
lookup, replacement and consumption during incremental execution. At a request
boundary we discard GPU cache metadata before returning ownership to prefill.
This mode requires the entire expert pool in RAM; it does not service SSD misses.
"""
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes as C
import sys
import time
from pathlib import Path


class DeviceExperts:
    """Fixed workspace; returned output is borrowed until the next submission."""
    def __init__(self, torch, arena, block, sources, per_layer, count=6, limit=10.,
                 trace_capacity=8192, blocks=32):
        t = torch
        self.t, self.arena = t, arena
        self.count, self.limit, self.per_layer, self.blocks = count, limit, per_layer, blocks
        if (arena.dtype != t.uint8 or arena.ndim != 2 or not arena.is_cuda
                or not arena.is_contiguous() or arena.shape[0] < count
                or arena.shape[1] % 16 or not 1 <= count <= 8
                or per_layer < count or not sources or len(sources) % per_layer
                or trace_capacity < 1 or not 1 <= blocks <= 256):
            raise ValueError('invalid device expert arena or routing geometry')
        offsets, shapes, pos = {}, {}, 0
        for tensor in block.tensors:
            offsets[tensor.role], shapes[tensor.role] = pos, tensor.shape
            pos += tensor.nbytes
        self.f, self.h = shapes['w1.weight']
        if (self.h % 128 or self.f % 128 or self.h < 128 or self.f < 128
                or shapes['w3.weight'] != (self.f, self.h)
                or shapes['w2.weight'] != (self.h, self.f) or pos > arena.shape[1]
                or any(shapes[r+'.scale'] != (shapes[r+'.weight'][0], shapes[r+'.weight'][1]//32)
                       for r in ('w1', 'w3', 'w2'))):
            raise ValueError('unsupported device expert encoding')
        dll_path = native_artifact_path('build/deepseek/device_cuda.dll')
        if not dll_path.exists():
            raise RuntimeError('Build GPU cache kernels: python scripts/build_deepseek.py --device-cache')
        self.dll = C.CDLL(str(dll_path))
        p, i = C.c_void_p, C.c_int
        self.dll.ds_host_alias.argtypes = [p, C.POINTER(p)]
        self.dll.ds_host_alias.restype = i
        self.dll.ds_device_experts.argtypes = [p,p,p,p,i,i,p,p,p,i,p,i,i,p,C.c_int64,
            p,p,p,p,p,i,i,i,C.c_float,p,i,p]
        self.dll.ds_device_experts.restype = i
        self.offsets = (C.c_int64*6)(*[offsets[r+s] for r in ('w1','w3','w2') for s in ('.weight','.scale')])
        device = arena.device
        self.sources = t.tensor(sources, device=device, dtype=t.int64)
        self.lookup = t.full((len(sources),), -1, device=device, dtype=t.int32)
        self.owner = t.full((arena.shape[0],), -1, device=device, dtype=t.int32)
        self.ages = t.zeros(arena.shape[0], device=device, dtype=t.int64)
        self.plan = t.empty(256, device=device, dtype=t.uint8)
        self.stats = t.zeros(4, device=device, dtype=t.int64)
        self.trace = t.empty((trace_capacity,count), device=device, dtype=t.int64)
        self.scratch = t.empty(self.h+4*count*self.f, device=device, dtype=t.bfloat16)
        self.parts = t.empty((count,self.h), device=device, dtype=t.bfloat16)
        self.output = t.empty((1,self.h), device=device, dtype=t.float32)

    def alias(self, address):
        value = C.c_void_p()
        code = self.dll.ds_host_alias(address, C.byref(value))
        if code: raise RuntimeError('mapped host alias failed: %s' % code)
        return value.value

    def reset(self):
        self.lookup.fill_(-1)
        self.owner.fill_(-1)
        self.ages.zero_()
        self.stats.zero_()

    def run(self, layer, x, weights, routes):
        t = self.t
        if (not 0 <= layer < self.lookup.numel()//self.per_layer
                or x.shape != (1,self.h) or x.dtype != t.bfloat16
                or weights.dtype != t.float32 or weights.numel() != self.count
                or routes.dtype not in (t.int32,t.int64) or routes.numel() != self.count
                or any(v.device != self.arena.device or not v.is_contiguous() for v in (x,weights,routes))):
            raise ValueError('invalid device expert submission')
        # Hash gates use int32; scored top-k uses int64. Conversion stays on GPU.
        routes = routes.to(dtype=t.int64)
        code = self.dll.ds_device_experts(self.sources.data_ptr(), self.lookup.data_ptr(),
            self.owner.data_ptr(), self.ages.data_ptr(), self.arena.shape[0], self.lookup.numel(),
            self.plan.data_ptr(), self.stats.data_ptr(), self.trace.data_ptr(), self.trace.shape[0],
            routes.data_ptr(), layer, self.per_layer, self.arena.data_ptr(), self.arena.shape[1],
            x.data_ptr(), weights.data_ptr(), self.scratch.data_ptr(), self.parts.data_ptr(),
            self.output.data_ptr(), self.h, self.f, self.count, self.limit, self.offsets,
            self.blocks, t.cuda.current_stream().cuda_stream)
        if code: raise RuntimeError('device expert submission failed: %s' % code)
        return self.output

    def counters(self):
        v = self.stats.cpu().tolist()
        if v[3]: raise RuntimeError('device expert cache rejected request: %s' % v[3])
        return dict(calls=v[0], hits=v[1], misses=v[2])

    def close(self):
        self.t.cuda.synchronize()
        for k in ('arena','sources','lookup','owner','ages','plan','stats','trace','scratch','parts','output'):
            setattr(self,k,None)


class DeviceFFN:
    """Full FFN graphs with GPU cache ownership; attention remains eager."""
    def __init__(self, model):
        self.model, self.t, self.store = model, model.torch, model.store
        self.runtime = None
        self.leases, self.data, self.states, self.saved = [], [], [], []
        self.enabled = self.seeded = False
        self.logged = 0
        self.original_stats = self.store.stats
        self.stream = self.t.cuda.current_stream().cuda_stream
        total = len(model.index.groups)
        registered = self.store.uploader and self.store.uploader.registered
        size = total*self.store.host.stride
        if self.store.host.slots < total:
            raise MemoryError('device schedule requires %.2f GiB of expert RAM plus workspace' % (size/2**30))
        if not registered or registered.limit < size:
            raise ValueError('device schedule requires full host registration; use --pinned-ram-gib auto')
        try:
            from mana_engine.core.memory import available_memory
            started = time.perf_counter()
            for i, ((layer,expert), group) in enumerate(sorted(model.index.groups.items())):
                if layer*model.args.n_routed_experts+expert != i:
                    raise ValueError('device source table requires contiguous expert IDs')
                if i % 512 == 0:
                    if min(available_memory().values()) < 6*2**30:
                        raise MemoryError('insufficient system headroom for full expert RAM pool')
                    print('Mapping expert RAM pool: %d/%d' % (i,total), file=sys.stderr, flush=True)
                _, lease = self.store.acquire_host(layer,expert)
                self.leases.append(lease)
                self.data.append(lease.value['data'])
            registered.grow()
            if registered.bytes < size: raise RuntimeError('expert RAM pool is not fully registered')
            self.runtime = DeviceExperts(self.t, self.store.gpu.data, model.index.groups[0,0].block(0),
                [0]*total, model.args.n_routed_experts, model.args.n_activated_experts,
                model.args.swiglu_limit, model.context*model.args.n_layers if model.trace else 1)
            for i, address in enumerate(registered.regions[:-1]):
                if (self.runtime.alias(address)+registered.ends[i]-address
                        != self.runtime.alias(registered.regions[i+1])):
                    raise RuntimeError('discontinuous GPU aliases across host registration boundaries')
            pointers = [self.runtime.alias(v.data_ptr()) for v in self.data]
            self.runtime.sources.copy_(self.t.tensor(pointers,device=self.store.gpu.data.device,dtype=self.t.int64))
            self.preload_seconds = time.perf_counter()-started
            self.source_bytes = size
            self._capture()
        except BaseException:
            self.close()
            raise

    def _capture(self):
        m, t = self.model, self.t
        before = t.cuda.memory_reserved()
        self.pool = t.cuda.graph_pool_handle()
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.inference_mode(), t.cuda.stream(stream):
            for layer in m.model.layers:
                state = dict(residual=t.zeros((1,1,m.args.hc_mult,m.args.dim),dtype=t.bfloat16,device='cuda'),
                             ids=t.zeros((1,1),dtype=t.int64,device='cuda'))
                def ffn(layer=layer,state=state):
                    x, post, comb = layer.hc_pre(state['residual'],layer.hc_ffn_fn,layer.hc_ffn_scale,layer.hc_ffn_base)
                    x = layer.ffn_norm(x)
                    flat = x.view(1,m.args.dim)
                    weights, indices = layer.ffn.gate(flat,state['ids'].flatten())
                    y = self.runtime.run(layer.layer_id,flat,weights,indices)
                    y = (y+layer.ffn.shared_experts(flat)).to(flat.dtype).view(1,1,m.args.dim)
                    return layer.hc_post(y,state['residual'],post,comb)
                for _ in range(2): ffn()
                state['graph'] = t.cuda.CUDAGraph()
                with t.cuda.graph(state['graph'],stream=stream,pool=self.pool):
                    state['output'] = ffn()
                self.states.append(state)
        t.cuda.current_stream().wait_stream(stream)
        t.cuda.synchronize()
        self.runtime.counters()
        self.runtime.reset()
        self.reserved_bytes = t.cuda.memory_reserved()-before

    def _clear_gpu(self):
        # Host metadata is stale after device replacement. Dispose it only after
        # all consumers finish; prefill must never reuse a stale key->slot map.
        from mana_engine.core.weight_runtime import BoundedCache
        from mana_engine.core.gpu_cache import ReuseRetention
        self.model.decode.drain()
        self.store.uploader.flush()
        self.t.cuda.synchronize()
        arena = self.store.gpu
        arena.cache.close()
        cls = ReuseRetention if arena.policy == 'reuse' else BoundedCache
        arena.cache = cls(self.store.budget,'gpu',arena.slots*arena.stride,'gpu encoded experts',
            dispose=arena.dispose,adaptive=arena.policy in ('retained','reuse'),
            external_capacity=True,fill_resident=True)

    def _commit_counts(self):
        v = self.runtime.counters()
        self.store.gpu_hits += v['hits']
        self.store.gpu_misses += v['misses']
        self.store.host_hits += v['misses']
        size = v['misses']*self.store.gpu.stride
        self.store.upload_bytes += size
        self.store.uploader.direct_bytes += size
        self.runtime.stats.zero_()

    def begin_request(self):
        if not self.enabled: return
        self._commit_counts()
        self._clear_gpu()
        self.runtime.reset()
        self.seeded = False
        self.logged = 0

    def _seed(self):
        if self.seeded: return
        m, t, r = self.model, self.t, self.runtime
        m.decode.drain()
        self.store.uploader.flush()
        t.cuda.synchronize()
        entries = sorted(self.store.gpu.cache.entries.items(),key=lambda kv:self.store.gpu.cache.last.get(kv[0],0))
        mapping = [-1]*r.lookup.numel()
        owners = [-1]*r.owner.numel()
        ages = [-len(entries)-1]*r.owner.numel()
        for i,(key,entry) in enumerate(entries):
            slot = entry.value['slot']
            eid = key[0]*r.per_layer+key[1]
            mapping[eid], owners[slot], ages[slot] = slot, eid, i-len(entries)
        for dst,values in ((r.lookup,mapping),(r.owner,owners),(r.ages,ages)):
            dst.copy_(t.tensor(values,dtype=dst.dtype,device=dst.device))
        self.first_position = m.used_context
        self.seeded = True

    def install(self):
        if self.enabled: return
        if self.model.graphs: self.model.graphs.uninstall()
        self.enabled = True
        self.store.stats = self.stats
        for layer,state in zip(self.model.model.layers,self.states):
            original = layer.forward
            self.saved.append((layer,original))
            def forward(x,start_pos,input_ids,layer=layer,state=state,original=original):
                if x.shape[1] != 1: return original(x,start_pos,input_ids)
                if self.t.cuda.current_stream().cuda_stream != self.stream:
                    raise ValueError('device FFN requires its original CUDA stream')
                self._seed()
                residual = x
                x,post,comb = layer.hc_pre(x,layer.hc_attn_fn,layer.hc_attn_scale,layer.hc_attn_base)
                x = layer.attn(layer.attn_norm(x),start_pos)
                x = layer.hc_post(x,residual,post,comb)
                state['residual'].copy_(x)
                state['ids'].copy_(input_ids)
                state['graph'].replay()
                return state['output']
            layer.forward = forward

    def after_forward(self):
        if not self.seeded: return
        # One status read per complete token, after the model's existing fence.
        # Errors are checked before an output token can be emitted.
        count = self.runtime.counters()['calls']
        if self.model.trace:
            trace = self.runtime.trace[self.logged:count].cpu().tolist()
            for i,experts in enumerate(trace,self.logged):
                self.model.routes.append(dict(position=self.first_position+i//self.model.args.n_layers,
                    tokens=1,layer=i%self.model.args.n_layers,experts=[experts]))
        self.logged = count

    def stats(self):
        s, v = self.original_stats(), self.runtime.counters()
        s['gpu_hits'] += v['hits']
        s['gpu_misses'] += v['misses']
        s['host_hits'] += v['misses']
        size = v['misses']*self.store.gpu.stride
        s['upload_bytes'] += size
        s['direct_upload_bytes'] += size
        return s

    def describe_result(self,result):
        result.update(decode_schedule='device',decode_graphs=True,
            decode_graph_reserved_bytes=self.reserved_bytes,gpu_policy='device-lru after prefill',
            device_cache=dict(full_host_pool_bytes=self.source_bytes,preload_seconds=self.preload_seconds,
                request_boundary='GPU expert cache discarded before each request'),
            upload_timing='device-initiated mapped RAM reads: byte counts only; no isolated transfer timing')
        for key in ('request_stats','decode_stats'):
            result[key]['upload_device_seconds'] = None
            result[key]['upload_seconds'] = None
        result['limitations'].append('experimental device cache requires full expert RAM pool; attention remains host scheduled')

    def uninstall(self):
        if not self.enabled: return
        self.t.cuda.synchronize()
        try:
            self._commit_counts()
        finally:
            self._clear_gpu()
            for layer,original in self.saved: layer.forward = original
            self.saved = []
            self.store.stats = self.original_stats
            self.enabled = False

    def close(self):
        try:
            self.uninstall()
        finally:
            self.t.cuda.synchronize()
            self.states = []
            if self.runtime:
                self.runtime.close()
                self.runtime = None
            self.data = []
            for lease in self.leases: lease.close()
            self.leases = []
