"""GPT-OSS native expert service with generation-owned resident snapshots.

An epoch pins existing encoded slots; it neither loads nor copies weights.
The model must release its epoch before eager cache mutation, prefill, reset,
or teardown. Native callbacks receive raw pointers only while those pins live.
"""
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
from contextlib import ExitStack

from mana_engine.backends.shared.hf_expert_descriptor import CachedExpertPayload


class GptNativeReport(ctypes.Structure):
    _fields_ = [('status', ctypes.c_int32), ('fault_layer', ctypes.c_int32),
                ('fault_expert', ctypes.c_int32), ('reserved', ctypes.c_int32),
                ('jobs', ctypes.c_uint64), ('cpu_experts', ctypes.c_uint64),
                ('gpu_experts', ctypes.c_uint64), ('cpu_ns', ctypes.c_uint64)]


class ResidentEpoch:
    """Pins a quiescent store's ready entries without counting cache accesses.

    Caller serialization is required: the surrounding model owns the store for
    the epoch. Cache generation checks reject mutations at token boundaries;
    pins protect every exported address throughout native execution.
    """
    def __init__(self, store, cpu_backend):
        self.store, self.cpu = store, cpu_backend
        self.closed = False
        self._admission_failed = False
        self._pins = []
        self._entries = {'cpu': {}, 'gpu': {}}
        self._versions = {}
        c = store.index.text_config
        self.layers, self.experts = c['num_hidden_layers'], c['num_local_experts']
        self.hidden, self.intermediate = c['hidden_size'], c['intermediate_size']
        self.topk = c['num_experts_per_tok']
        if getattr(store.index, 'architecture', 'gpt_oss') != 'gpt_oss':
            raise ValueError('native resident epochs require GPT-OSS')
        if any(type(v) is not int or v <= 0 for v in
               (self.layers, self.experts, self.hidden, self.intermediate, self.topk)):
            raise ValueError('invalid GPT native geometry')
        count = self.layers*self.experts*9
        self.cpu_table = (ctypes.c_uint64*count)()
        self.gpu_table = (ctypes.c_uint64*count)()
        self.cpu_keys, self.gpu_keys = set(), set()
        store.reap(force=True)
        store.uploader.flush()
        hybrid = getattr(store, '_hybrid', None)
        if hybrid is not None:
            hybrid._wait_output_dma()
        try:
            for tier, arena, backend, table, keys in (
                    ('cpu', store.host, cpu_backend, self.cpu_table, self.cpu_keys),
                    ('gpu', store.gpu, store.kernels, self.gpu_table, self.gpu_keys)):
                raw = arena.cache.cache
                with raw.lock:
                    for key, original in tuple(raw.entries.items()):
                        if not original.ready:
                            raise RuntimeError('resident snapshot contains an unfinished load')
                        if (not isinstance(key, tuple) or len(key) != 2
                                or any(type(v) is not int for v in key)
                                or not 0 <= key[0] < self.layers or not 0 <= key[1] < self.experts
                                or key not in store.index.groups):
                            raise ValueError('resident snapshot contains an invalid expert key')
                        used, generation = original.used, original.generation
                        entry = raw.acquire(key)
                        if entry is not None:
                            entry.used = used  # Snapshot ownership is not demand.
                            self._pins.append((raw, entry))
                        if entry is not original or entry.generation != generation:
                            raise RuntimeError('resident generation changed while pinning')
                        self._entries[tier][key] = (entry, entry.generation, entry.value)
                        payload = store._expert_views(SimpleNamespace(value=entry.value),
                                                      store.index.groups[key])
                        if not isinstance(payload, CachedExpertPayload):
                            payload = CachedExpertPayload(payload)
                        gate = backend._cached_projection(payload, 'gate_up_proj')
                        down = backend._cached_projection(payload, 'down_proj')
                        if ((gate.rows, gate.columns, gate.bits) != (2*self.intermediate, self.hidden, 4)
                                or (down.rows, down.columns, down.bits) != (self.hidden, self.intermediate, 4)
                                or gate.device != down.device
                                or gate.device.type != ('cuda' if tier == 'gpu' else 'cpu')):
                            raise ValueError('incompatible resident GPT expert projection')
                        pointers = tuple(gate.pointers)*2+tuple(down.pointers)
                        if (len(pointers) != 9 or any(type(p) is not int or not 0 <= p < 2**64 for p in pointers)
                                or any(not pointers[i] for i in (0, 1, 3, 4, 6, 7))):
                            raise ValueError('invalid resident expert pointers')
                        offset = (key[0]*self.experts+key[1])*9
                        table[offset:offset+9] = pointers
                        keys.add(key)
                    self._versions[tier] = (raw.generation, len(raw.entries))
        except BaseException:
            self.close()
            raise

    def validate(self):
        if self.closed:
            raise RuntimeError('resident epoch is closed')
        if self._admission_failed:
            raise RuntimeError('incremental host admission failed; release the resident epoch before reuse')
        for tier, arena in (('cpu', self.store.host), ('gpu', self.store.gpu)):
            raw = arena.cache.cache
            with raw.lock:
                if (raw.generation, len(raw.entries)) != self._versions[tier]:
                    raise RuntimeError('expert cache mutated during a resident epoch')
                for key, (entry, generation, value) in self._entries[tier].items():
                    if (raw.entries.get(key) is not entry or entry.generation != generation
                            or entry.value is not value or not entry.ready or entry.pins <= 0):
                        raise RuntimeError('resident expert lease/generation is no longer valid')

    def extend_host(self, keys, publish):
        """Add absent RAM slots to this epoch without releasing old leases.

        This operation is restricted to a drained native NEED_HOST boundary.
        Only free arena slots may be used: no old descriptor can be invalidated.
        A publication/load failure marks the epoch unusable until close/reset,
        retaining every newly exported address for a safe subsequent drain.
        """
        self.validate()
        keys = tuple(keys)
        if (not keys or len(keys) > self.topk or len(set(keys)) != len(keys)
                or any(not isinstance(key, tuple) or len(key) != 2
                       or any(type(v) is not int for v in key)
                       or key not in self.store.index.groups or key in self.cpu_keys or key in self.gpu_keys
                       for key in keys)):
            raise ValueError('incremental host admission requires distinct absent routed experts')
        host = self.store.host
        raw = host.cache.cache
        with raw.lock:
            if (raw.budget-raw.bytes < len(keys)*host.stride
                    or len(host.free) < len(keys)):
                return False
        # Allocate Python metadata before native publication. Old entry values,
        # pointers and pins remain unchanged throughout the operation.
        entries = dict(self._entries['cpu'])
        cpu_keys = self.cpu_keys | set(keys)
        slots = (ctypes.c_int32*len(keys))(*(key[0]*self.experts+key[1] for key in keys))
        descriptors = (ctypes.c_uint64*(len(keys)*9))()
        old_version = self._versions['cpu']
        self._admission_failed = True
        with ExitStack() as stack:
            for index, key in enumerate(keys):
                lease = self.store._acquire_host(key)
                stack.callback(lease.close)
                with raw.lock:
                    original = raw.entries.get(key)
                    if original is None or not original.ready or original.value is not lease.value or original.pins <= 0:
                        raise RuntimeError('incremental host load did not publish its leased entry')
                    used = original.used
                    entry = raw.acquire(key)
                    entry.used = used
                    if entry is not original:
                        if entry is not None:
                            raw.release(entry)
                        raise RuntimeError('incremental host generation changed while pinning')
                    try:
                        self._pins.append((raw, entry))
                    except BaseException:
                        raw.release(entry)
                        raise
                entries[key] = (entry, entry.generation, entry.value)
                payload = self.store._expert_views(lease, self.store.index.groups[key])
                if not isinstance(payload, CachedExpertPayload):
                    payload = CachedExpertPayload(payload)
                gate = self.cpu._cached_projection(payload, 'gate_up_proj')
                down = self.cpu._cached_projection(payload, 'down_proj')
                if ((gate.rows, gate.columns, gate.bits) != (2*self.intermediate, self.hidden, 4)
                        or (down.rows, down.columns, down.bits) != (self.hidden, self.intermediate, 4)
                        or gate.device != down.device or gate.device.type != 'cpu'):
                    raise ValueError('incompatible incremental CPU expert projection')
                pointers = tuple(gate.pointers)*2+tuple(down.pointers)
                if (len(pointers) != 9 or any(type(p) is not int or not 0 <= p < 2**64 for p in pointers)
                        or any(not pointers[i] for i in (0, 1, 3, 4, 6, 7))):
                    raise ValueError('invalid incremental CPU expert pointers')
                descriptors[index*9:index*9+9] = pointers
            # Assert every old identity, generation, value and pin remains
            # valid; only exactly these newly reserved CPU slots may differ.
            for tier, arena in (('cpu', host), ('gpu', self.store.gpu)):
                cache = arena.cache.cache
                with cache.lock:
                    expected = ((old_version[0]+len(keys), old_version[1]+len(keys))
                                if tier == 'cpu' else self._versions[tier])
                    if (cache.generation, len(cache.entries)) != expected:
                        raise RuntimeError('unexpected cache mutation during incremental host load')
                    for key, (entry, generation, value) in self._entries[tier].items():
                        if (cache.entries.get(key) is not entry or entry.generation != generation
                                or entry.value is not value or not entry.ready or entry.pins <= 0):
                            raise RuntimeError('an old resident changed during incremental host load')
            # The epoch takes ownership BEFORE publishing any native pointer.
            # If publication fails or is interrupted, close() still owns all
            # addresses; validate() prevents reuse until a full reset/rebuild.
            for index, slot in enumerate(slots):
                ctypes.memmove(ctypes.addressof(self.cpu_table)+int(slot)*9*8,
                               ctypes.addressof(descriptors)+index*9*8, 9*8)
            self._entries['cpu'] = entries
            self.cpu_keys = cpu_keys
            self._versions['cpu'] = (raw.generation, len(raw.entries))
            publish(slots, descriptors, len(keys))
        self._admission_failed = False
        return True

    def record_success(self, routes):
        """Commit only actual successful routes, preserving per-tier ordering."""
        self.record_successes([routes])

    def record_successes(self, traces, after_token=None):
        """Commit a completed native batch after one lease validation.

        Every trace is checked before any history mutation, including tokens
        preceding a recoverable SSD miss. The native decoder keeps these same
        leases throughout a call and returns only at a drained token boundary.
        """
        self._record_ranges([(routes, 0, self.layers, ()) for routes in traces], after_token)

    def record_partial_success(self, routes, begin, end, already_recorded=()):
        """Record completed layers before a resumable fault, exactly once.

        Explicit host demand loads have already updated cache history. Such
        keys are omitted here when their successfully resumed layer commits.
        """
        self._record_ranges([(routes, begin, end, already_recorded)])

    def record_retained_batch(self, traces):
        """Commit completed tokens with equivalent deferred derived ordering.

        Only the standard retained policy enters this fixed-epoch operation.
        Other policies and arbitrary after_token callbacks keep the ordinary
        tokenwise path. Each tier's history/window advances for every token;
        selection and heap rebuilding occur once before this method returns.
        """
        from mana_engine.core.weight_runtime import BoundedCache
        arenas = (self.store.host, self.store.gpu)
        if any(getattr(arena, 'policy', None) != 'retained'
               or type(arena.cache) is not BoundedCache or not arena.cache.adaptive
               for arena in arenas):
            return False
        batches = self._validated_batches([(routes, 0, self.layers, ()) for routes in traces])
        # Native completion has drained consumers. Retire any remaining Python
        # execution leases once before committing this fixed residency batch.
        self.store.reap()
        per_tier = {'cpu': [], 'gpu': []}
        for accesses in batches:
            steps = {'cpu': [], 'gpu': []}
            for tier, key in accesses:
                steps[tier].append(self._entries[tier][key][0])
            for tier in per_tier:
                per_tier[tier].append(steps[tier])
        for tier, arena in zip(('cpu', 'gpu'), arenas):
            arena.cache.record_fixed_resident_steps(per_tier[tier])
        return True

    def completed_host_sizes(self, end):
        """Snapshot metadata at a drained EAGLE layer boundary, without leases."""
        self.validate()
        return {key: row[0].size for key, row in self._entries['cpu'].items()
                if key[0] < end and key not in self.gpu_keys}

    def record_cross_epoch(self, traces, completed_host, after_token):
        """Accept retired host keys only from layers resident before a demand."""
        self._record_ranges([(routes, 0, self.layers, ()) for routes in traces],
                            after_token, completed_host)

    def _validated_batches(self, ranges, completed_host=None):
        self.validate()
        batches = []
        for routes, begin, end, already_recorded in ranges:
            accesses = []
            if (len(routes) != self.layers or type(begin) is not int or type(end) is not int
                    or not 0 <= begin <= end <= self.layers):
                raise ValueError('native route trace has invalid layer bounds')
            omitted = set(already_recorded)
            for layer in range(begin, end):
                ids = routes[layer]
                if (len(ids) != self.topk or any(type(e) is not int or not 0 <= e < self.experts for e in ids)
                        or len(set(ids)) != len(ids)):
                    raise ValueError('native route trace has invalid expert IDs')
                for expert in ids:
                    key = layer, expert
                    tier = 'gpu' if key in self.gpu_keys else 'cpu'
                    if key not in self._entries[tier] and not (
                            tier == 'cpu' and completed_host and key in completed_host):
                        raise RuntimeError('successful native route references a missing expert')
                    if key not in omitted:
                        accesses.append((tier, key))
            batches.append(accesses)
        return batches

    def _record_ranges(self, ranges, after_token=None, completed_host=None):
        batches = self._validated_batches(ranges, completed_host)
        for accesses in batches:
            for tier, key in accesses:
                bounded = (self.store.gpu if tier == 'gpu' else self.store.host).cache
                raw = bounded.cache
                row = self._entries[tier].get(key)
                entry = row[0] if row else None
                size = entry.size if entry else completed_host[key]
                with raw.lock:
                    bounded.max_entry_bytes = max(bounded.max_entry_bytes, size)
                    bounded.sizes[key] = size
                    bounded.history[key] = bounded.history.get(key, 0)+1
                    if bounded.adaptive:
                        bounded.step_counts[key] += 1
                    bounded.clock += 1
                    bounded.last[key] = bounded.clock
                    bounded.hits += 1
                    if entry is not None:
                        entry.used = True
                        if bounded.adaptive:
                            raw.touch(entry)
            if after_token is not None:
                after_token()

    def close(self):
        if self.closed:
            return
        # A failed batch materialization keeps its ordering dirty. Repair it
        # before releasing any slot; failed repair retains the complete epoch.
        for arena in (self.store.host, self.store.gpu):
            flush = getattr(arena.cache, 'flush_retention', None)
            if flush is not None:
                flush()
        while self._pins:
            raw, entry = self._pins[-1]
            raw.release(entry)
            self._pins.pop()
        self._entries = {'cpu': {}, 'gpu': {}}
        self.cpu_keys.clear()
        self.gpu_keys.clear()
        self.cpu_table = self.gpu_table = None
        self.closed = True


class GptNativePipeline:
    """One native token at a time; outputs are borrowed until the next token.

    Scratch fits within the store's already-reserved compute workspace. The
    reported allocations are actual logical bytes, not a second budget charge.
    """
    def __init__(self, model):
        self.model, self.store, self.torch = model, model.store, model.torch
        self.closed = self.active = False
        self.ctx = self.dll = self.epoch = None
        self.cpu = None
        self.scratch = []
        self.stream = None
        self._next_layer = 0
        self._signature = None
        self._counters = dict(native_tokens=0, native_fault_tokens=0, native_jobs=0,
            native_cpu_experts=0, native_gpu_experts=0, native_cpu_seconds=0.,
            native_cpu_ns=0, native_cpu_hits=0, native_gpu_hits=0, native_fallback_tokens=0,
            native_epoch_builds=0, native_epoch_build_seconds=0.,
            native_prepare_seconds=0., native_finish_seconds=0.,
            native_host_bytes=0, native_device_bytes=0, native_scratch_bytes=0,
            native_mapped_bytes=0, native_descriptor_bytes=0)
        self._counters.update(native_incremental_host_publishes=0,
            native_incremental_host_experts=0, native_incremental_host_seconds=0.,
            native_incremental_host_failures=0)

    def _configuration(self):
        c, s = self.model.config, self.store
        if (s.index.architecture != 'gpt_oss' or s.expert_backend != 'hybrid'
                or s.cpu_experts != -1):
            raise ValueError('native GPT pipeline requires GPT-OSS hybridall dispatch')
        device = self.model.device
        if device.type != 'cuda':
            raise ValueError('native GPT pipeline requires CUDA')
        index = device.index if device.index is not None else self.torch.cuda.current_device()
        values = (c['num_hidden_layers'], c['num_local_experts'], c['hidden_size'],
                  c['intermediate_size'], c['num_experts_per_tok'], s.cpu_threads,
                  float(c.get('swiglu_limit', 7.0)), index)
        if (any(type(v) is not int or v <= 0 for v in values[:6])
                or values[4] > min(16, values[1]) or values[2] % 32 or values[3] % 32
                or values[5] > 256 or not math.isfinite(values[6]) or values[6] <= 0):
            raise ValueError('invalid native GPT geometry or CPU configuration')
        return values

    def _error(self, operation, code):
        detail = self.dll.gpt_native_last_error()
        detail = detail.decode('utf-8', errors='replace') if detail else ''
        return RuntimeError('%s failed (%s): %s' % (operation, code, detail))

    def _check(self, code, operation):
        if code:
            raise self._error(operation, code)

    def _load(self):
        path = project_path('build/hf')/('gpt_native.dll' if os.name == 'nt' else 'libgpt_native.so')
        if not path.exists():
            raise RuntimeError('native GPT library is missing; run scripts/build_hf_native.py first')
        dll = ctypes.CDLL(str(path))
        p, i, u = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)
        signatures = {
            'abi': ([], i), 'last_error': ([], ctypes.c_char_p),
            'create': ([p, i, i, i, i, i, i, ctypes.c_float, i], p),
            'set_tables': ([p, u, u, p], i), 'begin': ([p], i),
            'patch_cpu': ([p, ctypes.POINTER(ctypes.c_int32), u, i], i),
            'invalidate_gpu': ([p], i),
            'patch_gpu': ([p, ctypes.POINTER(ctypes.c_int32), i,
                           ctypes.POINTER(ctypes.c_int32), u, i, p], i),
            'fault_status': ([p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)], i),
            'enqueue': ([p, i, p, p, p, p, p, p], i),
            'end': ([p, p, ctypes.POINTER(GptNativeReport)], i),
            'abort': ([p, p], i), 'get_routes': ([p, ctypes.POINTER(ctypes.c_int64)], i),
            'bytes': ([p, u, u], i), 'destroy': ([p], i)}
        for name, (args, result) in signatures.items():
            function = getattr(dll, 'gpt_native_'+name)
            function.argtypes, function.restype = args, result
        if dll.gpt_native_abi() != 1 or ctypes.sizeof(GptNativeReport) != 48:
            raise RuntimeError('unsupported native GPT ABI')
        # Additive service experiments remain compatible with older ABI-1 DLLs
        # in the ordinary worker mode. An explicitly requested missing mode is
        # rejected rather than silently timing the old path.
        for name, args in (
                ('set_cpu_handoff', [p, i]), ('cpu_handoff_stats', [p, u]),
                ('persistent_stats', [p, u])):
            function = getattr(dll, 'gpt_native_'+name, None)
            if function is not None:
                function.argtypes, function.restype = args, i
        self.dll = dll

    def _configure_cpu_handoff(self):
        if self.closed or self.active or self.ctx is None:
            raise RuntimeError('CPU handoff requires a prepared idle pipeline')
        name = getattr(self.model, 'native_cpu_handoff', 'worker')
        if name not in ('worker', 'direct', 'persistent'):
            raise ValueError('native CPU handoff must be worker, direct or persistent')
        mode = {'worker': 0, 'direct': 1, 'persistent': 2}[name]
        if getattr(self, '_cpu_handoff_mode', None) == mode:
            return
        setter = getattr(self.dll, 'gpt_native_set_cpu_handoff', None)
        if setter is None:
            if mode:
                raise RuntimeError(name+' CPU handoff requires rebuilding gpt_native.dll')
        else:
            self._check(setter(self.ctx, mode), 'gpt_native_set_cpu_handoff')
        self._cpu_handoff_mode = mode

    def handoff_stats(self):
        getter = getattr(self.dll, 'gpt_native_cpu_handoff_stats', None)
        if self.ctx is None or getter is None:
            return {}
        values = (ctypes.c_uint64*3)()
        self._check(getter(self.ctx, values), 'gpt_native_cpu_handoff_stats')
        result = dict(mode=int(values[0]), worker_callbacks=int(values[1]),
                      direct_callbacks=int(values[2]))
        persistent = getattr(self.dll, 'gpt_native_persistent_stats', None)
        if persistent is not None:
            extra = (ctypes.c_uint64*2)()
            self._check(persistent(self.ctx, extra), 'gpt_native_persistent_stats')
            result.update(persistent_jobs=int(extra[0]), topology_locked=int(extra[1]))
        return result

    def prepare(self):
        if self.closed or self.active:
            raise RuntimeError('native prepare requires an idle live pipeline')
        started = time.perf_counter()
        signature = self._configuration()
        if self._signature is not None and self._signature != signature:
            raise RuntimeError('native GPT configuration changed; close and rebuild the pipeline')
        self.stream = self.torch.cuda.current_stream(self.model.device)
        if self.ctx is None:
            self._load()
            hybrid = getattr(self.store, '_hybrid', None)
            if hybrid is not None:
                self.cpu = hybrid.cpu
            else:
                from mana_engine.backends.shared.hf_cpu import borrow_cpu_executor
                self.cpu = borrow_cpu_executor(self.store, self.torch)
            self.cpu_borrowed = hybrid is not None or callable(getattr(self.store, 'get_cpu_executor', None))
            self._signature = signature
            cpu_function = ctypes.cast(self.cpu.lib.hf_cpu_ffn, ctypes.c_void_p)
            self.ctx = self.dll.gpt_native_create(cpu_function, *signature)
            if not self.ctx:
                raise self._error('gpt_native_create', 'null')
            try:
                layers, _, hidden, intermediate, topk = signature[:5]
                self.scratch = [tuple(self.torch.empty(shape, dtype=self.torch.bfloat16,
                    device=self.model.device) for shape in ((topk, intermediate), (topk, hidden), (topk, hidden)))
                    for _ in range(layers)]
                host, device = ctypes.c_uint64(), ctypes.c_uint64()
                self._check(self.dll.gpt_native_bytes(self.ctx, ctypes.byref(host), ctypes.byref(device)), 'gpt_native_bytes')
                self._counters['native_host_bytes'] = host.value
                self._counters['native_device_bytes'] = device.value
                self._counters['native_scratch_bytes'] = layers*topk*(intermediate+2*hidden)*2
                self._counters['native_mapped_bytes'] = layers*(hidden*2+topk*8+topk*hidden*2)
                self._counters['native_descriptor_bytes'] = layers*signature[1]*9*8*2
            except BaseException:
                self.close()
                raise
        self._configure_cpu_handoff()
        if self.epoch is None:
            epoch_started = time.perf_counter()
            epoch = ResidentEpoch(self.store, self.cpu)
            try:
                self._check(self.dll.gpt_native_set_tables(self.ctx, epoch.cpu_table,
                    epoch.gpu_table, self.stream.cuda_stream), 'gpt_native_set_tables')
            except BaseException:
                # set_tables synchronizes its transfer. Abort retains the epoch
                # on a failed fence rather than releasing potentially live data.
                self.epoch = epoch
                self.abort()
                self.release_epoch()
                raise
            self.epoch = epoch
            self._counters['native_epoch_builds'] += 1
            self._counters['native_epoch_build_seconds'] += time.perf_counter()-epoch_started
        else:
            self.epoch.validate()
        self._counters['native_prepare_seconds'] += time.perf_counter()-started

    def begin(self):
        if self.closed or self.active or self.epoch is None:
            raise RuntimeError('native begin requires a prepared idle pipeline')
        self.epoch.validate()
        self.stream = self.torch.cuda.current_stream(self.model.device)
        self._check(self.dll.gpt_native_begin(self.ctx), 'gpt_native_begin')
        self.active = True
        self._next_layer = 0

    def try_extend_host(self, keys):
        """Patch new CPU descriptors while retaining the existing epoch.

        False requests the ordinary release/load/rebuild path when the host
        arena is full. Native patch validates the already-drained service; no
        abort discards or changes the decoder's suspended layer checkpoint.
        """
        if self.closed or self.active or self.ctx is None or self.epoch is None:
            raise RuntimeError('incremental CPU publication requires a prepared idle pipeline')
        keys = tuple(keys)
        started = time.perf_counter()
        try:
            changed = self.epoch.extend_host(keys, lambda slots, rows, count:
                self._check(self.dll.gpt_native_patch_cpu(self.ctx, slots, rows, count),
                            'gpt_native_patch_cpu'))
        except BaseException:
            self._counters['native_incremental_host_failures'] += 1
            raise
        finally:
            self._counters['native_incremental_host_seconds'] += time.perf_counter()-started
        if changed:
            self._counters['native_incremental_host_publishes'] += 1
            self._counters['native_incremental_host_experts'] += len(keys)
        return changed

    def replace_gpu(self, plan):
        """Publish only GPU delta rows without releasing/rebuilding CPU leases."""
        if self.closed or self.active or self.ctx is None or self.epoch is None:
            raise RuntimeError('GPU replacement requires a prepared idle native pipeline')
        from mana_engine.backends.gpt_oss.hf_gpt_gpu_epoch import replace_gpu
        return replace_gpu(self.epoch, plan,
            lambda: self._check(self.dll.gpt_native_invalidate_gpu(self.ctx), 'gpt_native_invalidate_gpu'),
            lambda clear, nc, slots, rows, ns: self._check(self.dll.gpt_native_patch_gpu(
                self.ctx, clear, nc, slots, rows, ns, self.stream.cuda_stream), 'gpt_native_patch_gpu'))

    def enqueue(self, hidden, layer, indices):
        if not self.active or type(layer) is not int or layer != self._next_layer:
            raise RuntimeError('native experts must enqueue each layer once in order')
        layers, _, width, _, topk = self._signature[:5]
        t = self.torch
        current = t.cuda.current_stream(self.model.device)
        if (not 0 <= layer < layers or current.cuda_stream != self.stream.cuda_stream
                or hidden.device != self.model.device or indices.device != hidden.device
                or hidden.dtype != t.bfloat16 or indices.dtype != t.int64
                or tuple(hidden.shape) != (1, width) or tuple(indices.shape) != (1, topk)
                or not hidden.is_contiguous() or not indices.is_contiguous()):
            raise ValueError('native experts require fixed CUDA BF16 hidden and int64 route rows on one stream')
        output = self._submit_native(hidden, layer, indices, self.stream.cuda_stream)
        self._next_layer += 1
        return output

    def _submit_native(self, hidden, layer, indices, stream):
        activated, gpu_output, output = self.scratch[layer]
        self._check(self.dll.gpt_native_enqueue(self.ctx, layer, hidden.data_ptr(), indices.data_ptr(),
            activated.data_ptr(), gpu_output.data_ptr(), output.data_ptr(), stream), 'gpt_native_enqueue')
        return output

    def finish(self):
        if not self.active:
            raise RuntimeError('native finish requires an active token')
        started = time.perf_counter()
        report = GptNativeReport()
        self._check(self.dll.gpt_native_end(self.ctx, self.stream.cuda_stream, ctypes.byref(report)), 'gpt_native_end')
        self.active = False
        layers, _, _, _, topk = self._signature[:5]
        trace = (ctypes.c_int64*(layers*topk))()
        self._check(self.dll.gpt_native_get_routes(self.ctx, trace), 'gpt_native_get_routes')
        result = {name: getattr(report, name) for name, _ in GptNativeReport._fields_}
        result['routes'] = [[int(trace[layer*topk+rank]) for rank in range(topk)] for layer in range(layers)]
        if report.status == 0:
            if self._next_layer != layers:
                raise RuntimeError('native successful token did not execute every layer')
            self.epoch.record_success(result['routes'])
            self._counters['native_tokens'] += 1
            # Storage hits cover committed routes; attempted fault/retry
            # work remains in the separate execution counters below.
            gpu_hits = sum((layer, expert) in self.epoch.gpu_keys
                           for layer, ids in enumerate(result['routes']) for expert in ids)
            self._counters['native_cpu_hits'] += layers*topk-gpu_hits
            self._counters['native_gpu_hits'] += gpu_hits
        else:
            self._counters['native_fault_tokens'] += 1
            self._counters['native_fallback_tokens'] += int(report.status == 1)
        self._counters['native_jobs'] += report.jobs
        self._counters['native_cpu_experts'] += report.cpu_experts
        self._counters['native_gpu_experts'] += report.gpu_experts
        self._counters['native_cpu_seconds'] += report.cpu_ns/1e9
        self._counters['native_cpu_ns'] += report.cpu_ns
        self._counters['native_finish_seconds'] += time.perf_counter()-started
        return result

    def abort(self):
        if self.ctx is not None:
            stream = self.stream or self.torch.cuda.current_stream(self.model.device)
            self._check(self.dll.gpt_native_abort(self.ctx, stream.cuda_stream), 'gpt_native_abort')
            self.active = False

    def release_epoch(self):
        if self.epoch is not None:
            self.abort()  # Also drains idle work submitted after the last end.
            self.epoch.close()
            self.epoch = None

    def close(self):
        if self.closed:
            return
        self.abort()
        self.release_epoch()
        if self.ctx is not None:
            code = self.dll.gpt_native_destroy(self.ctx)
            if code == -2:
                # The native ABI distinguishes failed drain (ctx retained) from
                # errors after delete. Never retry a deleted opaque pointer.
                self.ctx = None
                self._check(code, 'gpt_native_destroy')
            self._check(code, 'gpt_native_destroy')
            self.ctx = None
        self.scratch.clear()
        self.cpu = None
        self.closed = True

    def graph_stats(self):
        return dict(capture_count=0, replay_count=0, capture_seconds=0., allocated_increment_bytes=0)

    def stats(self):
        return dict(self._counters, native_active=self.active,
                    native_epoch_live=self.epoch is not None,
                    native_capture_count=0, native_replay_count=0,
                    native_capture_seconds=0., native_graph_bytes=0,
                    native_total_device_bytes=(self._counters['native_device_bytes']
                        +self._counters['native_scratch_bytes']),
                    native_cpu_resident_experts=len(self.epoch.cpu_keys) if self.epoch else 0,
                    native_gpu_resident_experts=len(self.epoch.gpu_keys) if self.epoch else 0)
