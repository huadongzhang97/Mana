"""Complete GPT-OSS decode orchestration in the native host loop.

Python owns tensors, cache leases and one-time stateless graph capture. Native
code owns every steady-state layer, token, greedy selection and EOS decision.
Delivery callbacks may display a token; they never execute model operations.
"""
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
from contextlib import ExitStack
import os
from pathlib import Path
import time

from mana_engine.backends.gpt_oss.hf_gpt_native import GptNativePipeline


class GptDecoderConfig(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int32) for name in (
        'layers', 'experts', 'hidden', 'intermediate', 'topk', 'heads',
        'kv_heads', 'head_dim', 'vocab', 'context', 'device', 'sliding_window')]
    _fields_ += [('epsilon', ctypes.c_float), ('reserved', ctypes.c_int32)]


class GptDecoderReport(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int32) for name in (
        'status', 'fault_layer', 'fault_expert', 'emitted', 'completed',
        'fault_input', 'position', 'reserved')]
    _fields_ += [(name, ctypes.c_uint64) for name in (
        'jobs', 'cpu_experts', 'gpu_experts', 'cpu_ns', 'elapsed_ns', 'sampling_ns')]


EmitCallback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
                              ctypes.c_uint64, ctypes.c_void_p)


class GptNativeDecoder:
    """Single-sequence, non-reentrant owner of the native decode context.

    Returned logits borrow decoder storage until its next invocation. Closing
    releases native executables before their graph/tensor owners. An uncertain
    drain keeps every referenced owner alive so cleanup can safely be retried.
    """
    def __init__(self, model):
        self.model, self.store, self.torch = model, model.store, model.torch
        self.ctx = self.dll = self.graphs = self.logits = None
        self.pipeline = None
        self.closed = self.active = False
        self._owners = []
        self._signature = None
        self._stream = None
        self._cancel_requested = False
        self._placement = None
        self._token_graph_driver = None
        self._placement_failure = None
        self._counters = dict(decoder_calls=0, decoder_forward_calls=0,
            decoder_generate_calls=0, decoder_tokens=0, decoder_emitted_tokens=0,
            decoder_faults=0, decoder_cpu_experts=0, decoder_gpu_experts=0,
            decoder_jobs=0, decoder_cpu_seconds=0., decoder_native_seconds=0.,
            decoder_sampling_seconds=0., decoder_setup_seconds=0.,
            decoder_graph_replays=0, decoder_cancellations=0,
            decoder_fault_load_seconds=0., decoder_logit_bytes=0,
            decoder_placement_plans=0, decoder_placement_admissions=0,
            decoder_placement_evictions=0, decoder_placement_copy_bytes=0,
            decoder_placement_seconds=0., decoder_placement_estimated_net_seconds=0.,
            decoder_fault_incremental_updates=0, decoder_fault_full_rebuilds=0)

    def _placement_controller(self):
        mode = getattr(self.model, 'gpu_placement', 'fixed')
        if mode not in ('fixed', 'history', 'online'):
            raise ValueError('unknown GPT GPU placement mode: '+str(mode))
        if mode == 'fixed':
            return None
        if (self._placement is None
                or getattr(self._placement, '_online_mode', False) != (mode == 'online')):
            from mana_engine.backends.gpt_oss.hf_gpt_placement import GptGpuPlacement
            c = self.model.config
            sizes = {key: sum(spec.nbytes for spec in group.values())
                     for key, group in self.store.index.groups.items()}
            placement, options = GptGpuPlacement, {}
            if mode == 'online':
                from mana_engine.backends.gpt_oss.hf_gpt_online import GptOnlinePlacement
                placement = GptOnlinePlacement
                options = dict(cpu_critical_fraction=getattr(self.model, 'gpu_placement_cpu_fraction', .5),
                    boundary_seconds=getattr(self.model, 'gpu_placement_boundary_seconds', .002))
                options.update(getattr(self.model, 'gpu_placement_options', {}))
            self._placement = placement(c['num_hidden_layers'],
                c['num_local_experts'], c['num_experts_per_tok'], sizes, **options)
            self._placement._online_mode = mode == 'online'
        return self._placement

    def plan_generation(self, max_tokens):
        """Replan between requests using past routes and the actual output budget.

        No resident pointer may change while a decoder epoch is published.
        Migration uses the existing bounded arenas, and its full wall time is
        charged before the request's first delivery. It does not run per token.
        """
        self._check_idle()
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError('GPU placement requires a positive output budget')
        controller = self._placement_controller()
        if controller is None:
            return
        if self._placement_failure is not None:
            raise RuntimeError('a failed GPU placement must be resolved before model reuse')
        copy_mib = getattr(self.model, 'gpu_placement_copy_mib', 1024)
        if type(copy_mib) is not int or copy_mib < 0:
            raise ValueError('GPU placement copy budget must be nonnegative MiB')
        if getattr(self.model, 'gpu_placement', 'fixed') == 'online':
            interval = getattr(self.model, 'gpu_placement_interval', 16)
            if type(interval) is not int or interval not in (8, 16, 32):
                raise ValueError('online GPU placement interval must be 8, 16 or 32')
            from mana_engine.backends.gpt_oss.hf_gpt_online import prompt_tail_traces
            c = self.model.config
            prior = (prompt_tail_traces(self.model.last_routes, c['num_hidden_layers'],
                c['num_experts_per_tok'], c['num_local_experts'])
                if getattr(self.model, 'last_routes_position', None) == self.model.position else [])
            controller.begin_request(max_tokens, copy_mib*2**20, prior)
            self._placement_windows = []
            self._online_generation_budget = max_tokens
            return  # Preserve prefill residency; first plan uses committed decode evidence.
        gpu, host = self.store.gpu.cache.cache, self.store.host.cache.cache
        with gpu.lock, host.lock:
            resident = {key for key, entry in gpu.entries.items() if entry.ready}
            ready = {key for key, entry in host.entries.items() if entry.ready}
        plan = controller.plan(resident, ready, self.store.gpu.slots,
                               max(0, max_tokens-1), copy_mib*2**20)
        self._counters['decoder_placement_plans'] += 1
        if not plan.admissions:
            return
        self.model.release_native_epoch()
        from mana_engine.backends.gpt_oss.hf_gpt_placement import GpuPlacementError
        try:
            result = controller.apply(self.store, plan)
        except GpuPlacementError as exc:
            # Keep uncertain DMA ownership reachable; never free or republish
            # slots whose previous consumers could still be in flight.
            self._placement_failure = exc
            raise
        self._counters['decoder_placement_admissions'] += len(result.admitted)
        self._counters['decoder_placement_evictions'] += len(result.evicted)
        self._counters['decoder_placement_copy_bytes'] += result.copy_bytes
        self._counters['decoder_placement_seconds'] += result.seconds
        self._counters['decoder_placement_estimated_net_seconds'] += plan.estimated_net_seconds

    def _online_boundary(self, remaining_tokens):
        """Causal migration at a drained native window, charged to decode wall."""
        controller = self._placement_controller()
        if controller is None or not getattr(controller, '_online_mode', False):
            return
        started = time.perf_counter()
        gpu, host = self.store.gpu.cache.cache, self.store.host.cache.cache
        with gpu.lock, host.lock:
            resident = {k for k, e in gpu.entries.items() if e.ready}
            ready = {k for k, e in host.entries.items() if e.ready}
        plan = controller.boundary_plan(resident, ready, self.store.gpu.slots, remaining_tokens)
        self._counters['decoder_placement_plans'] += 1
        event = dict(successful_decode_tokens=controller.successful_decode_tokens,
            prompt_prior_tokens=controller.prompt_tokens, remaining_tokens=remaining_tokens,
            planned_admissions=len(plan.admissions), reason=plan.reason,
            copy_bytes=0, admitted=0, evicted=0, seconds=0., status='no_migration',
            estimated_net_seconds=plan.estimated_net_seconds,
            copy_budget_remaining_before=controller.copy_budget_bytes-controller.copied_bytes)
        self._placement_windows.append(event)
        if not plan.admissions:
            event['seconds'] = time.perf_counter()-started
            self._counters['decoder_placement_seconds'] += event['seconds']
            observer = getattr(controller, 'record_boundary_cost', None)
            if observer is not None:
                observer(event['seconds'], plan, None)
            return
        from mana_engine.backends.gpt_oss.hf_gpt_placement import GpuPlacementError, GpuPlacementResult
        try:
            result = self.pipeline.replace_gpu(plan)
            controller.commit(result, plan)
        except BaseException as exc:
            # The epoch itself owns all old/new addresses. Native begin and
            # epoch validation remain disabled until close/reset after failure.
            self._placement_failure = (exc if isinstance(exc, GpuPlacementError) else
                GpuPlacementError(str(exc), GpuPlacementResult((), (), 0, time.perf_counter()-started)))
            event.update(status='failed', seconds=time.perf_counter()-started,
                copy_bytes=self._placement_failure.result.copy_bytes)
            raise
        event.update(status='committed', admitted=len(result.admitted),
            evicted=len(result.evicted), copy_bytes=result.copy_bytes, seconds=time.perf_counter()-started)
        self._counters['decoder_placement_admissions'] += len(result.admitted)
        self._counters['decoder_placement_evictions'] += len(result.evicted)
        self._counters['decoder_placement_copy_bytes'] += result.copy_bytes
        self._counters['decoder_placement_seconds'] += event['seconds']
        self._counters['decoder_placement_estimated_net_seconds'] += plan.estimated_net_seconds
        observer = getattr(controller, 'record_boundary_cost', None)
        if observer is not None:
            observer(event['seconds'], plan, result)

    def _consume_window_tail(self, token):
        """Consume an already-delivered tail exactly once, without redelivery."""
        c, position = self.model.config, self.model.position
        routes = (ctypes.c_int64*(c['num_hidden_layers']*c['num_experts_per_tok']))()
        report = GptDecoderReport()
        self._counters['decoder_forward_calls'] += 1
        self._check(self.dll.gpt_decoder_forward(self.ctx, token, position,
            self.logits.data_ptr(), routes, self._stream.cuda_stream,
            ctypes.byref(report)), 'gpt_decoder_forward window tail')
        self._account(report, routes, position, retain=True)
        if report.status == 1:
            return self._resolve_fault(report, retain=True)
        if report.status or report.completed != 1:
            self._fatal(report)
        return self.logits

    def _check_idle(self):
        if self.closed or self.active or getattr(self.model, 'closed', False):
            raise RuntimeError('native decoder requires a live idle model')
        if self._placement_failure is not None:
            raise RuntimeError('a failed GPU placement must be resolved before model reuse')

    def _error(self, operation, code):
        detail = self.dll.gpt_decoder_last_error()
        detail = detail.decode('utf-8', errors='replace') if detail else ''
        return RuntimeError('%s failed (%s): %s' % (operation, code, detail))

    def _check(self, code, operation):
        if code:
            raise self._error(operation, code)

    def _load(self):
        path = project_path('build/hf')/(
            'gpt_decoder.dll' if os.name == 'nt' else 'libgpt_decoder.so')
        if not path.is_file():
            raise RuntimeError('native GPT decoder library is missing; run scripts/build_hf_decoder.py')
        dll = ctypes.CDLL(str(path))
        p, i = ctypes.c_void_p, ctypes.c_int32
        u = ctypes.POINTER(ctypes.c_uint64)
        ids = ctypes.POINTER(ctypes.c_int64)
        report = ctypes.POINTER(GptDecoderReport)
        signatures = {
            'abi': ([], i), 'last_error': ([], ctypes.c_char_p),
            'create': ([ctypes.POINTER(GptDecoderConfig), p, u, u, p, p, p,
                        ctypes.POINTER(ctypes.c_int32), u], p),
            'forward': ([p, ctypes.c_int64, i, p, ids, p, report], i),
            'generate': ([p, p, i, i, ids, i, p, ids, u, ids, p,
                          EmitCallback, p, report], i),
            'sample': ([p, p, ids, p], i), 'cancel': ([p], i),
            'set_fault_poll': ([p, ctypes.c_uint64], i),
            'get_fault_routes': ([p, ids, ctypes.POINTER(ctypes.c_int32)], i),
            'resume': ([p, p, ids, p, report], i),
            'discard_fault': ([p], i),
            'destroy': ([p], i)}
        for name, (args, result) in signatures.items():
            function = getattr(dll, 'gpt_decoder_'+name)
            function.argtypes, function.restype = args, result
        if (dll.gpt_decoder_abi() != 1 or ctypes.sizeof(GptDecoderConfig) != 56
                or ctypes.sizeof(GptDecoderReport) != 80):
            raise RuntimeError('unsupported native GPT decoder ABI')
        self.dll = dll

    def _configure_fault_poll(self):
        epoch = self.pipeline.epoch
        c = self.model.config
        incomplete = len(epoch.cpu_keys | epoch.gpu_keys) < c['num_hidden_layers']*c['num_local_experts']
        enabled = incomplete and getattr(self.model, 'native_fault_poll', True)
        address = (ctypes.cast(self.pipeline.dll.gpt_native_fault_status, ctypes.c_void_p).value
                   if enabled else 0)
        self._check(self.dll.gpt_decoder_set_fault_poll(self.ctx, address), 'gpt_decoder_set_fault_poll')

    def _configure_token_graph(self):
        mode = getattr(self.model, 'native_token_graph', False)
        if not mode and self._token_graph_driver is None:
            return
        if self._token_graph_driver is None:
            from mana_engine.backends.gpt_oss.hf_gpt_token_graph import GptTokenGraph
            self._token_graph_driver = GptTokenGraph(self)
        self._token_graph_driver.configure(mode)

    def _tensor(self, tensor, shape, name, dtype=None):
        dtype = self.torch.bfloat16 if dtype is None else dtype
        if (tensor.device != self.model.device or tensor.dtype != dtype
                or tuple(tensor.shape) != tuple(shape) or not tensor.is_contiguous()):
            raise ValueError('invalid native decoder tensor: '+name)
        self._owners.append(tensor)
        return tensor.data_ptr()

    def _dense_table(self):
        c, m = self.model.config, self.model
        h, d, q, k, e, v = (c[name] for name in ('hidden_size', 'head_dim',
            'num_attention_heads', 'num_key_value_heads', 'num_local_experts', 'vocab_size'))
        pointers = [self._tensor(m.embedding, (v, h), 'embedding')]
        for name, shape in (('model.norm.weight', (h,)), ('lm_head.weight', (v, h))):
            pointers.append(self._tensor(self.store.tensor(name), shape, name))
        for layer in range(c['num_hidden_layers']):
            base = 'model.layers.%d.' % layer
            specs = [('input_layernorm.weight', (h,)), ('post_attention_layernorm.weight', (h,)),
                     ('self_attn.sinks', (q,)), ('mlp.router.weight', (e, h)), ('mlp.router.bias', (e,))]
            for projection, width in (('q', q*d), ('k', k*d), ('v', k*d), ('o', h)):
                columns = q*d if projection == 'o' else h
                specs.extend([('self_attn.'+projection+'_proj.weight', (width, columns)),
                              ('self_attn.'+projection+'_proj.bias', (width,))])
            for suffix, shape in specs:
                pointers.append(self._tensor(self.store.tensor(base+suffix), shape, base+suffix))
        return (ctypes.c_uint64*len(pointers))(*pointers)

    def _graph_table(self):
        from mana_engine.backends.shared.hf_decode_graph import GptOssDecodeGraphs
        m, t, c = self.model, self.torch, self.model.config
        self.graphs = GptOssDecodeGraphs(m, exportable=True)
        pointers = []
        with t.inference_mode():
            hidden = t.zeros((1, c['hidden_size']), device=m.device, dtype=t.bfloat16)
            attention = t.zeros((1, c['num_attention_heads']*c['head_dim']),
                                device=m.device, dtype=t.bfloat16)
            for layer in range(c['num_hidden_layers']):
                self.graphs.pre_attention(layer, hidden, m.cos[:1], m.sin[:1])
                self.graphs.post_attention(layer, hidden, attention)
                for segment in (self.graphs.pre[layer], self.graphs.post[layer]):
                    raw = int(segment.graph.raw_cuda_graph())
                    if not raw:
                        raise RuntimeError('native decoder requires exportable CUDA graph handles')
                    pointers.append(raw)
                    tensors = (*segment.static_inputs, *segment.outputs)
                    pointers.extend(tensor.data_ptr() for tensor in tensors)
        self._stream.synchronize()
        if len(pointers) != 14*c['num_hidden_layers']:
            raise RuntimeError('invalid native decoder graph descriptor count')
        return (ctypes.c_uint64*len(pointers))(*pointers)

    def prepare(self):
        self._check_idle()
        started = time.perf_counter()
        m, c = self.model, self.model.config
        # Low-level forward/generate callers can enter without the session's
        # prepare_generation helper. Retire prefill scratch before new graphs.
        prefill = getattr(m, '_prefill_pipeline', None)
        if prefill is not None and getattr(prefill, 'workspace', None) is not None:
            prefill.release_workspace()
        if getattr(m, 'attention_backend', None) != 'efficient':
            raise ValueError('native decoder requires efficient GPT-OSS attention')
        if not getattr(self.store, 'fused_decode_ops', False):
            raise ValueError('native decoder requires fused decode operations')
        if m._native_pipeline is None:
            m._native_pipeline = GptNativePipeline(m)
        if self.pipeline is not None and self.pipeline is not m._native_pipeline:
            raise RuntimeError('native expert context changed while decoder was alive')
        self.pipeline = m._native_pipeline
        self.pipeline.prepare()
        stream = self.torch.cuda.current_stream(m.device)
        signature = (*self.pipeline._configuration(), m.context,
                     c['num_attention_heads'], c['num_key_value_heads'], c['head_dim'],
                     c['vocab_size'], float(c['rms_norm_eps']), c['sliding_window'],
                     tuple(c['layer_types']), m.kv.data_ptr(), m.cos.data_ptr(), m.sin.data_ptr())
        if self._signature is not None and self._signature != signature:
            raise RuntimeError('native decoder geometry/storage changed; close and rebuild it')
        if self.ctx is not None:
            if stream.cuda_stream != self._stream.cuda_stream:
                raise RuntimeError('native decoder must run on its original CUDA stream')
            self._configure_fault_poll()
            self._configure_token_graph()
            return
        self._stream = stream
        try:
            self._load()
            dense = self._dense_table()
            kv = self._tensor(m.kv, (c['num_hidden_layers'], 2, m.context,
                c['num_key_value_heads'], c['head_dim']), 'KV')
            cos = self._tensor(m.cos, (m.context, c['head_dim']//2), 'cos')
            sin = self._tensor(m.sin, (m.context, c['head_dim']//2), 'sin')
            graphs = self._graph_table()
            names = ('gpt_native_begin', 'gpt_native_enqueue', 'gpt_native_end',
                     'gpt_native_get_routes', 'gpt_native_abort', 'gpt_native_last_error',
                     'hf_rms_squared', 'hf_rms_apply', 'hf_rotary')
            functions = (ctypes.c_uint64*len(names))(*(
                ctypes.cast(getattr(self.pipeline.dll, name), ctypes.c_void_p).value for name in names))
            sliding = (ctypes.c_int32*c['num_hidden_layers'])(*(
                int(kind == 'sliding_attention') for kind in c['layer_types']))
            device = m.device.index if m.device.index is not None else self.torch.cuda.current_device()
            config = GptDecoderConfig(c['num_hidden_layers'], c['num_local_experts'],
                c['hidden_size'], c['intermediate_size'], c['num_experts_per_tok'],
                c['num_attention_heads'], c['num_key_value_heads'], c['head_dim'],
                c['vocab_size'], m.context, device, c['sliding_window'], c['rms_norm_eps'], 0)
            self.ctx = self.dll.gpt_decoder_create(ctypes.byref(config), self.pipeline.ctx,
                functions, dense, kv, cos, sin, sliding, graphs)
            if not self.ctx:
                raise self._error('gpt_decoder_create', 'null')
            self.logits = self.torch.empty((1, c['vocab_size']), device=m.device,
                                          dtype=self.torch.bfloat16)
            self._signature = signature
            self._counters['decoder_logit_bytes'] = 2*c['vocab_size']
            self._configure_fault_poll()
            self._configure_token_graph()
        except BaseException:
            self.close()
            raise
        finally:
            self._counters['decoder_setup_seconds'] += time.perf_counter()-started

    def _trace(self, raw, completed):
        c = self.model.config
        layers, topk = c['num_hidden_layers'], c['num_experts_per_tok']
        return [[[int(raw[(step*layers+layer)*topk+rank]) for rank in range(topk)]
                  for layer in range(layers)] for step in range(completed)]

    def _record_hits(self, trace, begin, end, already_recorded=()):
        counters = self.pipeline._counters
        omitted = set(already_recorded)
        for layer in range(begin, end):
            for expert in trace[layer]:
                if (layer, expert) not in omitted:
                    counters['native_gpu_hits' if (layer, expert) in self.pipeline.epoch.gpu_keys
                             else 'native_cpu_hits'] += 1

    def _retain(self):
        self.store.host.retain()
        self.store.gpu.retain()

    def _account(self, report, routes, position, partial_start=None, already_recorded=(), retain=False):
        if report.completed < 0 or report.position != position+report.completed:
            raise RuntimeError('native decoder returned an invalid committed position')
        traces = self._trace(routes, report.completed)
        if traces:
            if partial_start is None:
                batch = getattr(self.pipeline.epoch, 'record_retained_batch', None)
                if not (retain and batch is not None and batch(traces)):
                    self.pipeline.epoch.record_successes(traces, after_token=self._retain if retain else None)
            elif len(traces) == 1:
                self.pipeline.epoch.record_partial_success(traces[0], partial_start,
                    self.model.config['num_hidden_layers'], already_recorded)
                if retain:
                    self._retain()
            else:
                raise RuntimeError('native continuation committed more than one input')
            self.model.last_routes = [dict(layer=layer, experts=[ids])
                                      for layer, ids in enumerate(traces[-1])]
            self.model.last_routes_position = report.position
            controller = self._placement_controller()
            if controller is not None:
                controller.observe_successful(traces)
        self.model.position = report.position
        p = self.pipeline._counters
        p['native_tokens'] += report.completed
        p['native_fault_tokens'] += int(report.status == 1)
        p['native_jobs'] += report.jobs
        p['native_cpu_experts'] += report.cpu_experts
        p['native_gpu_experts'] += report.gpu_experts
        p['native_cpu_ns'] += report.cpu_ns
        p['native_cpu_seconds'] += report.cpu_ns/1e9
        # Successful route accounting already distinguishes actual tiers. The
        # service's aggregate expert counters may also include a fault attempt.
        for trace in traces:
            self._record_hits(trace, 0 if partial_start is None else partial_start,
                              self.model.config['num_hidden_layers'], already_recorded)
        own = self._counters
        own['decoder_calls'] += 1
        own['decoder_tokens'] += report.completed
        own['decoder_emitted_tokens'] += report.emitted
        own['decoder_faults'] += int(report.status == 1)
        own['decoder_jobs'] += report.jobs
        own['decoder_cpu_experts'] += report.cpu_experts
        own['decoder_gpu_experts'] += report.gpu_experts
        own['decoder_cpu_seconds'] += report.cpu_ns/1e9
        own['decoder_native_seconds'] += report.elapsed_ns/1e9
        own['decoder_sampling_seconds'] += report.sampling_ns/1e9
        own['decoder_graph_replays'] += 2*self.model.config['num_hidden_layers']*report.completed

    def _fatal(self, report):
        raise RuntimeError('native GPT decoder failed: status=%s layer=%s expert=%s' %
                           (report.status, report.fault_layer, report.fault_expert))

    def _load_fault_layer(self, layer, ids):
        """Keep this layer feasible while replacing the prior resident epoch.

        Pin existing selected slots before releasing the broad epoch. Only
        absent CPU experts go through normal bounded SSD demand loading. The
        new epoch is published while these temporary leases still protect the
        complete selected working set, then takes over their ownership.
        """
        started = time.perf_counter()
        epoch = self.pipeline.epoch
        missing = []
        with ExitStack() as stack:
            for expert in ids:
                key = layer, expert
                tier = 'gpu' if key in epoch.gpu_keys else 'cpu'
                existing = epoch._entries[tier].get(key)
                if existing is None:
                    missing.append(key)
                    continue
                raw = (self.store.gpu if tier == 'gpu' else self.store.host).cache.cache
                with raw.lock:
                    used = existing[0].used
                    entry = raw.acquire(key)
                    if entry is not existing[0]:
                        if entry is not None:
                            raw.release(entry)
                        raise RuntimeError('fault working-set resident changed before pinning')
                    entry.used = used
                    stack.callback(raw.release, entry)
            if not missing:
                raise RuntimeError('native SSD fault has no missing expert; refusing a non-progressing retry')
            extend = getattr(self.pipeline, 'try_extend_host', None)
            if (getattr(self.model, 'native_incremental_faults', True)
                    and callable(extend) and extend(missing)):
                self._counters['decoder_fault_incremental_updates'] += 1
                self._counters['decoder_fault_load_seconds'] += time.perf_counter()-started
                return set(missing)
            self._counters['decoder_fault_full_rebuilds'] += 1
            self.pipeline.release_epoch()
            for key in missing:
                stack.enter_context(self.store.host_expert(*key))
            self.pipeline.prepare()
        self._counters['decoder_fault_load_seconds'] += time.perf_counter()-started
        return set(missing)

    def _resolve_fault(self, report, retain=False):
        """Resume a suspended token without rerunning Python model operations."""
        c = self.model.config
        layers, width = c['num_hidden_layers'], c['num_hidden_layers']*c['num_experts_per_tok']
        raw = (ctypes.c_int64*width)()
        begin, already_recorded = 0, set()
        while report.status == 1:
            layer = ctypes.c_int32(-1)
            self._check(self.dll.gpt_decoder_get_fault_routes(self.ctx, raw,
                ctypes.byref(layer)), 'gpt_decoder_get_fault_routes')
            if layer.value != report.fault_layer or not begin <= layer.value < layers:
                raise RuntimeError('native fault continuation moved backwards or outside the model')
            trace = self._trace(raw, 1)[0]
            ids = trace[layer.value]
            if (len(ids) != c['num_experts_per_tok'] or len(set(ids)) != len(ids)
                    or any(not 0 <= expert < c['num_local_experts'] for expert in ids)):
                raise RuntimeError('native fault layer returned invalid expert IDs')
            self.pipeline.epoch.record_partial_success(trace, begin, layer.value, already_recorded)
            self._record_hits(trace, begin, layer.value, already_recorded)
            begin = layer.value
            already_recorded = self._load_fault_layer(begin, ids)
            position = self.model.position
            report = GptDecoderReport()
            self._check(self.dll.gpt_decoder_resume(self.ctx, self.logits.data_ptr(), raw,
                self._stream.cuda_stream, ctypes.byref(report)), 'gpt_decoder_resume')
            self._account(report, raw, position, partial_start=begin,
                          already_recorded=already_recorded, retain=retain)
        if report.status or report.completed != 1:
            self._fatal(report)
        return self.logits

    def forward(self, token):
        self._check_idle()
        if (type(token) is not int or not 0 <= token < self.model.config['vocab_size']
                or self.model.position >= self.model.context):
            raise ValueError('invalid native decoder token or context capacity')
        self.prepare()
        count = self.model.config['num_hidden_layers']*self.model.config['num_experts_per_tok']
        routes = (ctypes.c_int64*count)()
        self.active = True
        self._cancel_requested = False
        self._counters['decoder_forward_calls'] += 1
        try:
            position = self.model.position
            report = GptDecoderReport()
            self._check(self.dll.gpt_decoder_forward(self.ctx, token, position,
                self.logits.data_ptr(), routes, self._stream.cuda_stream,
                ctypes.byref(report)), 'gpt_decoder_forward')
            self._account(report, routes, position)
            if report.status == 1:
                return self._resolve_fault(report)
            if report.status or report.completed != 1:
                self._fatal(report)
            return self.logits
        except BaseException:
            self.pipeline.abort()
            raise
        finally:
            self.active = False

    def generate_from_logits(self, logits, max_tokens, eos=(), on_token=None):
        self._check_idle()
        c, m = self.model.config, self.model
        if (type(max_tokens) is not int or max_tokens < 1
                or m.position+max_tokens-1 > m.context):
            raise ValueError('invalid native generation budget or context capacity')
        if on_token is not None and not callable(on_token):
            raise ValueError('native token callback must be callable')
        eos = tuple(eos)
        if any(type(token) is not int or not 0 <= token < c['vocab_size'] for token in eos):
            raise ValueError('invalid native EOS token ID')
        # Prefill may return a flat cached final row or its original [1,V] row.
        if (logits.device != m.device or logits.dtype != self.torch.bfloat16
                or tuple(logits.shape) not in ((c['vocab_size'],), (1, c['vocab_size']))
                or not logits.is_contiguous()):
            raise ValueError('native generation requires one contiguous CUDA BF16 logit row')
        online = getattr(m, 'gpu_placement', 'fixed') == 'online'
        if online and getattr(self, '_online_generation_budget', None) != max_tokens:
            self.plan_generation(max_tokens)
        self._online_generation_budget = None
        interval = getattr(m, 'gpu_placement_interval', 16) if online else max_tokens
        if online and (type(interval) is not int or interval not in (8, 16, 32)):
            raise ValueError('online GPU placement interval must be 8, 16 or 32')
        self.prepare()
        eos_array = (ctypes.c_int64*len(eos))(*eos)
        trace_width = c['num_hidden_layers']*c['num_experts_per_tok']
        outputs, delivered_times, consumed = [], [], []
        callback_error = []
        stopped = False
        self._cancel_requested = False
        self.active = True
        self._counters['decoder_generate_calls'] += 1
        started = time.perf_counter()
        try:
            while len(outputs) < max_tokens:
                remaining = min(max_tokens-len(outputs), interval)
                if online:
                    controller = self._placement_controller()
                    selector = getattr(controller, 'next_window_tokens', None)
                    if selector is not None:
                        remaining = selector(max_tokens-len(outputs), interval)
                        if (type(remaining) is not int
                                or not 1 <= remaining <= max_tokens-len(outputs)):
                            raise RuntimeError('online placement returned an invalid native window')
                ids = (ctypes.c_int64*remaining)()
                times = (ctypes.c_uint64*remaining)()
                routes = (ctypes.c_int64*(remaining*trace_width))()
                report = GptDecoderReport()
                delivered = []
                segment_times = []
                position = m.position

                @EmitCallback
                def emit(token, ordinal, elapsed_ns, user):
                    nonlocal stopped
                    try:
                        if ordinal != len(delivered) or not 0 <= token < c['vocab_size']:
                            raise RuntimeError('native delivery callback returned an invalid token ordinal')
                        delivered.append(int(token))
                        segment_times.append(time.perf_counter()-started)
                        stopped = bool(on_token(int(token))) if on_token is not None else False
                        return int(stopped or self._cancel_requested)
                    except BaseException as exc:
                        callback_error.append(exc)
                        return 1

                self._check(self.dll.gpt_decoder_generate(self.ctx, logits.data_ptr(),
                    position, remaining, eos_array, len(eos), self.logits.data_ptr(),
                    ids, times, routes, self._stream.cuda_stream, emit, None,
                    ctypes.byref(report)), 'gpt_decoder_generate')
                if callback_error:
                    raise callback_error[0]
                if (not 0 <= report.emitted <= remaining
                        or report.completed != max(0, report.emitted-1)
                        or delivered != list(ids[:report.emitted])):
                    raise RuntimeError('native decoder returned inconsistent emitted/consumed tokens')
                self._account(report, routes, position, retain=True)
                outputs.extend(delivered)
                delivered_times.extend(segment_times)
                consumed.extend(delivered[:report.completed])
                logits = self.logits
                if report.status == 1:
                    if not delivered or report.fault_input != delivered[-1]:
                        raise RuntimeError('native fault does not match the pending emitted token')
                    logits = self._resolve_fault(report, retain=True)
                    consumed.append(report.fault_input)
                    # Continue sampling from the resumed input's logits. The
                    # previously emitted fault token is never delivered twice.
                    continue
                if report.status not in (0, 4):
                    self._fatal(report)
                stopped = stopped or self._cancel_requested or report.status == 4
                if stopped:
                    self._counters['decoder_cancellations'] += 1
                if stopped or len(outputs) == max_tokens or (delivered and delivered[-1] in eos):
                    break
                if not online:
                    break
                if len(delivered) != remaining:
                    raise RuntimeError('native online window ended without EOS, cancellation or its budget')
                # A segment emits W but consumes W-1. Before sampling the next
                # unseen output, consume its already-emitted tail once. The
                # remaining output count is the true remaining forward horizon.
                self._online_boundary(max_tokens-len(outputs))
                if self._cancel_requested:
                    stopped = True
                    self._counters['decoder_cancellations'] += 1
                    break
                logits = self._consume_window_tail(delivered[-1])
                consumed.append(delivered[-1])
            if consumed != outputs[:-1]:
                raise RuntimeError('native generation left an inconsistent consumed prefix')
            return dict(token_ids=outputs, consumed_ids=consumed,
                        token_offsets_seconds=delivered_times, logits=logits,
                        cancelled=stopped, elapsed_seconds=time.perf_counter()-started,
                        retention_committed=True)
        except BaseException:
            self.pipeline.abort()
            raise
        finally:
            self.active = False

    def cancel(self):
        """Request a stop at the next native token boundary; never frees owners."""
        self._cancel_requested = True
        if self.active and self.ctx is not None:
            self._check(self.dll.gpt_decoder_cancel(self.ctx), 'gpt_decoder_cancel')

    def discard_fault(self):
        self._check_idle()
        if self.ctx is not None:
            self._check(self.dll.gpt_decoder_discard_fault(self.ctx), 'gpt_decoder_discard_fault')

    def close(self):
        if self.closed:
            return
        if self.active:
            raise RuntimeError('cannot close an active native decoder; cancel it first')
        if self.ctx is not None:
            code = self.dll.gpt_decoder_destroy(self.ctx)
            if code == -2:
                self.ctx = None
                self._check(code, 'gpt_decoder_destroy')
            self._check(code, 'gpt_decoder_destroy')
            self.ctx = None
        failure = self._placement_failure
        if failure is not None and failure.held_pins:
            # A placement error can retain its source/survivor leases when DMA
            # completion was uncertain. Destroying the decoder drains only its
            # own native stream, so confirm the uploader and ordinary leases
            # separately before releasing any of this ownership. A failed
            # drain keeps the complete remaining tuple and all graph owners.
            self.store.reap(force=True)
            self.store.uploader.flush()
            hybrid = getattr(self.store, '_hybrid', None)
            if hybrid is not None:
                hybrid._wait_output_dma()
            while failure.held_pins:
                raw, entry = failure.held_pins[0]
                raw.release(entry)
                # Record each release immediately: a later failure may be
                # retried without decrementing an already released lease.
                failure.held_pins = failure.held_pins[1:]
        if self.graphs is not None:
            self.graphs.close()
            self.graphs = None
        if self._token_graph_driver is not None:
            self._token_graph_driver.close()
            self._token_graph_driver = None
        self._owners.clear()
        self.logits = None
        self._placement_failure = None
        self.closed = True

    def graph_stats(self):
        profile = self.graphs.profile() if self.graphs is not None else {}
        whole = (self._token_graph_driver.snapshot()
                 if self._token_graph_driver is not None else {})
        result = dict(capture_count=profile.get('captures', 0)+whole.get('captures', 0),
            replay_count=self._counters['decoder_graph_replays'],
            capture_seconds=profile.get('capture_seconds', 0.)+whole.get('capture_ns', 0)*1e-9,
            allocated_increment_bytes=profile.get('allocated_increment_bytes', 0)
                +whole.get('capture_reserved_delta_bytes', 0))
        result.update({'token_graph_'+key: value for key, value in whole.items()})
        return result

    def stats(self):
        return dict(self._counters, decoder_placement_windows=list(getattr(self, '_placement_windows', ())),
                    decoder_active=self.active,
                    decoder_context_live=self.ctx is not None,
                    decoder_graph_bytes=self.graph_stats()['allocated_increment_bytes'])
