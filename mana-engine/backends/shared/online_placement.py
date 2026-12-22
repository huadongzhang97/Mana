"""Causal GPU replacement at completed native decode windows.

Keep CPU ownership and graph addresses alive; copy only ready RAM payloads.
Every victim retains a RAM fallback. No file reads or per-layer Python calls.
"""
from dataclasses import replace
import time
from mana_engine.backends.gpt_oss.hf_gpt_online import GptOnlinePlacement
from mana_engine.backends.gpt_oss.hf_gpt_placement import GpuPlacementResult


class NativeOnlinePlacement:
    def __init__(self, decoder, tokens):
        self.decoder = decoder
        self.layers = [i for i,sparse in enumerate(decoder._spec['sparse']) if sparse]
        self.index = {layer:i for i,layer in enumerate(self.layers)}
        if getattr(decoder,'family',2)==0:
            self.sizes = {(l,e):decoder.store.index.groups[l].block(e).encoded_bytes
                          for l in self.layers for e in range(decoder.experts)}
        else:
            self.sizes = {key:sum(t.nbytes for t in value.values())
                          for key,value in decoder.store.index.groups.items() if key[0] in self.index}
        compact = {(self.index[l],e):size for (l,e),size in self.sizes.items()}
        self.policy = GptOnlinePlacement(len(self.layers),decoder.experts,decoder.topk,compact,
            cpu_seconds_per_expert=.00075,gpu_seconds_per_expert=.00004,
            copy_bytes_per_second=10*2**30,cpu_critical_fraction=.5,
            boundary_seconds=.004,prediction_horizon_tokens=16)
        self.policy.begin_request(tokens,int(decoder.model.native_gpu_copy_mib*2**20))
        self.pending = {}
        self.boundaries = self.admitted = 0
        self.seconds = 0.
        self.cost_sample = decoder.ops.stats(decoder.ctx) if hasattr(decoder,'ops') else None
        self.observed_cpu_seconds_per_expert = None

    def observe(self, flat):
        stride = self.decoder.topk+1
        if len(flat)%stride: raise RuntimeError('malformed native routing trace')
        for offset in range(0,len(flat),stride):
            layer = flat[offset]
            if layer not in self.index or layer in self.pending:
                raise RuntimeError('duplicate or unexpected committed sparse layer')
            self.pending[layer] = flat[offset+1:offset+stride]
            if layer==self.layers[-1]:
                if set(self.pending)!=set(self.layers):
                    raise RuntimeError('incomplete committed sparse token')
                self.policy.observe_successful([[self.pending[i] for i in self.layers]])
                self.pending.clear()

    def boundary(self, remaining):
        d,p = self.decoder,self.policy
        started = time.perf_counter()
        if self.cost_sample is not None:
            current=d.ops.stats(d.ctx)
            count=current[1]-self.cost_sample[1]
            elapsed=current[4]-self.cost_sample[4]
            if count>0 and elapsed>=0:
                self.observed_cpu_seconds_per_expert=elapsed*1e-9/count
                # CPU service overlaps GPU execution. Credit only half of the
                # measured service saving, not the entire CPU duration.
                p.saved_seconds_per_use=max(0.,(self.observed_cpu_seconds_per_expert-.00004)*.5)
                p._last_rejected_snapshot=None
            self.cost_sample=current
        gpu,host = d.store.gpu.cache.entries,d.store.host.cache.entries
        if any(k[0] not in self.index for k in gpu):
            raise ValueError('online placement requires a target-only expert cache')
        def small(k): return self.index[k[0]],k[1]
        def real(k): return self.layers[k[0]],k[1]
        plan = p.boundary_plan([small(k) for k in gpu],
            [small(k) for k,e in host.items() if e.ready and k[0] in self.index],
            d.store.gpu.slots,remaining)
        result = None
        if plan.admissions:
            translated = replace(plan,resident_keys=frozenset(real(k) for k in plan.resident_keys),
                admissions=tuple(replace(a,key=real(a.key),victim=None if a.victim is None else real(a.victim))
                                 for a in plan.admissions))
            result = self.apply(translated)
            p.commit(result,plan)
            self.admitted += len(result.admitted)
        elapsed = time.perf_counter()-started
        p.record_boundary_cost(elapsed,plan,result)
        self.boundaries += 1
        self.seconds += elapsed
        return p.next_window_tokens(remaining,d.model.native_gpu_interval)

    def apply(self, plan):
        d,s = self.decoder,self.decoder.store
        if d.active: raise RuntimeError('cannot replace live native experts')
        d._drain()
        gpu,host = s.gpu.cache.cache,s.host.cache.cache
        incoming = tuple(a.key for a in plan.admissions)
        victims = plan.evictions
        with gpu.lock,host.lock:
            if frozenset(gpu.entries)!=plan.resident_keys:
                raise ValueError('stale native placement plan')
            if (len(set(incoming))!=len(incoming) or len(set(victims))!=len(victims)
                    or set(incoming)&set(gpu.entries)
                    or len(gpu.entries)-len(victims)+len(incoming)>s.gpu.slots
                    or any(a.encoded_bytes!=self.sizes[a.key] for a in plan.admissions)
                    or plan.copy_bytes!=sum(self.sizes[k] for k in incoming)):
                raise ValueError('invalid native bounded replacement')
            for key in incoming+victims:
                entry = host.entries.get(key)
                if entry is None or not entry.ready or d.pins.get((0,key))!=(host,entry):
                    raise ValueError('native replacement needs an owned RAM fallback')
            for key in victims:
                entry = gpu.entries.get(key)
                if entry is None or entry.pins!=1 or d.pins.get((1,key))!=(gpu,entry):
                    raise ValueError('native victim has another consumer')
        before,reads = s.upload_bytes,s.expert_read_bytes
        started = time.perf_counter()
        changed = {}
        try:
            for key in victims:
                raw,entry = d.pins.pop((1,key))
                raw.release(entry)
                raw.abort(entry)
                changed[key] = [0]*10
            for key in incoming:
                # Survivors and all RAM sources remain owned by the epoch.
                if d.family==0:
                    _,lease = s.acquire(*key)
                    lease.close()
                else:
                    with s.expert(*key): pass
                original = gpu.entries[key]
                used = original.used
                entry = gpu.acquire(key)
                entry.used = used
                d.pins[1,key] = (gpu,entry)
                changed[key] = d._descriptor(entry.value,key)
            # One completion fence for the batch, not one per expert.
            d._drain()
            if s.expert_read_bytes!=reads or s.upload_bytes-before!=plan.copy_bytes:
                raise RuntimeError('replacement must copy only the planned ready RAM bytes')
            slots = d.t.tensor([l*d.experts+e for l,e in changed],dtype=d.t.int64)
            descriptors = d.t.tensor(list(changed.values()),dtype=d.t.int64)
            d.ops.update_gpu(d.ctx,slots,descriptors)
            d.t.cuda.current_stream().synchronize()
        except BaseException:
            # The caller exits generation; never resume stale descriptors.
            d._drain()
            raise
        return GpuPlacementResult(incoming,victims,s.upload_bytes-before,time.perf_counter()-started)

    def stats(self):
        return dict(placement_boundaries=self.boundaries,placement_admitted=self.admitted,
                    placement_copy_bytes=self.policy.copied_bytes,placement_seconds=self.seconds,
                    placement_observed_tokens=self.policy.successful_decode_tokens,
                    placement_cpu_seconds_per_expert=self.observed_cpu_seconds_per_expert)
