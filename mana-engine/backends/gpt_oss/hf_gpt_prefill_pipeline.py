"""Bounded original-MXFP4 GPU prefill; decode and cache policy stay independent.

The submit mode moves grouped gather/projection/activation/scatter submission to
C++, retaining the existing uploader and arena leases. The control mode uses the
same native projection (including the same cuBLAS call) with eager Torch glue.
Neither path changes encoding or quantizes activations. cuBLAS selection can
differ from the previous Torch F.linear baseline; callers must measure that
numerical boundary instead of assuming bitwise equivalence to the old path.
"""
from mana_engine.core.prefill_loan import WindowLoan
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
import math
from contextlib import ExitStack
from pathlib import Path
from threading import Lock


class NativeExpert(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in (
        'gate_blocks', 'gate_scales', 'gate_bias', 'down_blocks', 'down_scales',
        'down_bias', 'positions')] + [('count', ctypes.c_int32), ('reserved', ctypes.c_int32)]


def ordered_groups(routes, experts, ordered_uses=None):
    """Validate coverage/order on the CPU; use only this committed prefill chunk."""
    if not routes or not isinstance(routes, (tuple, list)):
        raise ValueError('prefill routes must be a nonempty row list')
    topk = len(routes[0])
    if not 1 <= topk <= 16:
        raise ValueError('prefill topk must be in 1..16')
    uses = {}
    for row, ids in enumerate(routes):
        if len(ids) != topk or len(set(ids)) != topk:
            raise ValueError('prefill routes must have distinct experts at every rank')
        for rank, expert in enumerate(ids):
            if type(expert) is not int or not 0 <= expert < experts:
                raise ValueError('prefill route expert is out of range')
            uses.setdefault(expert, []).append((row, rank))
    if ordered_uses is None:
        return list(uses.items())
    ordered = list(ordered_uses)
    if (len(ordered) != len(uses) or len({item[0] for item in ordered}) != len(uses)
            or any(expert not in uses or list(positions) != uses[expert]
                   for expert, positions in ordered)):
        raise ValueError('ordered prefill groups must preserve every row/rank exactly once')
    return ordered


def batch_capacity(requested, slots, protected=0, scratch=None):
    if type(requested) is not int or not 1 <= requested <= 16:
        raise ValueError('prefill submission batch must be in 1..16')
    if slots < 1 or protected < 0 or protected >= slots:
        raise MemoryError('no GPU scratch slot remains for prefill')
    # Leave room for another submitted batch when tail retention supplies only
    # a small scratch ring. A one-slot ring remains a supported serial fallback.
    usable = slots - protected
    if scratch is not None:
        usable = min(usable, max(1, scratch // 2))
    return max(1, min(requested, usable))


class GptPrefillPipeline:
    """One model owner, bounded workspace, asynchronous current-stream submit.

    ``mode='control'`` uses the same projection C ABI and eager Torch glue.
    ``workspace_limit_bytes`` is a suballocation cap inside the store's existing
    reserved ``compute workspace`` category, not a hidden additional GPU cache.
    The owner must close this object before closing its weight store.
    """
    def __init__(self, model, library_path=None, *, batch_experts=2,
                 workspace_limit_bytes=128 * 2**20, mode='submit'):
        self.model, self.store, self.torch = model, model.store, model.torch
        self.device = self.torch.device(model.device)
        if self.device.type != 'cuda' or model.dtype != self.torch.bfloat16:
            raise ValueError('native GPT prefill requires CUDA BF16')
        if mode not in ('submit', 'control'):
            raise ValueError('native GPT prefill mode must be submit or control')
        batch_capacity(batch_experts, 16)
        if type(workspace_limit_bytes) is not int or workspace_limit_bytes <= 0:
            raise ValueError('prefill workspace cap must be positive integer bytes')
        budget = self.store.budget.snapshot()
        reserved = budget['categories']['gpu'].get('compute workspace', 0)
        if workspace_limit_bytes > reserved:
            raise MemoryError('native prefill cap exceeds pre-reserved compute workspace')
        self.mode, self.batch_experts = mode, batch_experts
        self.workspace_limit_bytes = workspace_limit_bytes
        self.shared_workspace_reserved_bytes = reserved
        self.shared_workspace_peak_bound_bytes = 0
        self.shared_workspace_owners = {}
        self.workspace = self._done = None
        self.context = ctypes.c_void_p()
        self._lock = Lock()
        self.closed = False
        self.calls = self.expert_calls = self.submissions = self.control_calls = 0
        self.routed_rows = self.peak_batch = self.peak_workspace_bytes = 0
        path = (Path(library_path) if library_path else
                native_artifact_path('build/hf/gpt_prefill.dll'))
        if not path.exists():
            raise RuntimeError('Run python scripts/build_hf_prefill.py first')
        self.dll = ctypes.CDLL(str(path))
        p, i, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
        self.dll.hf_gpt_prefill_abi.restype = i
        self.dll.hf_gpt_prefill_create.argtypes = [i, ctypes.POINTER(p)]
        self.dll.hf_gpt_prefill_create.restype = i
        self.dll.hf_gpt_prefill_destroy.argtypes = [p]
        self.dll.hf_gpt_prefill_destroy.restype = i
        self.dll.hf_gpt_prefill_workspace_bytes.argtypes = [i, i, i]
        self.dll.hf_gpt_prefill_workspace_bytes.restype = u64
        self.dll.hf_gpt_prefill_submit.argtypes = [p, p, p, ctypes.POINTER(NativeExpert),
            i, i, i, i, i, ctypes.c_float, p, u64, p]
        self.dll.hf_gpt_prefill_submit.restype = i
        self.dll.hf_gpt_prefill_project.argtypes = [p, p, p, p, p, p, i, i, i, p, u64, p]
        self.dll.hf_gpt_prefill_project.restype = i
        if self.dll.hf_gpt_prefill_abi() != 1:
            raise RuntimeError('unsupported GPT prefill DLL ABI')
        with self.torch.cuda.device(self.device):
            self._check(self.dll.hf_gpt_prefill_create(
                self.torch.cuda.current_device(), ctypes.byref(self.context)))

    @staticmethod
    def _check(code):
        if code:
            raise RuntimeError('native GPT prefill failed: %d' % code)

    def _buffers(self, rows):
        c, t = self.model.config, self.torch
        required = self.dll.hf_gpt_prefill_workspace_bytes(
            rows, c['hidden_size'], c['intermediate_size'])
        if not required or required > self.workspace_limit_bytes:
            raise MemoryError('native GPT prefill needs %d workspace bytes; cap is %d' %
                              (required, self.workspace_limit_bytes))
        # The decoder remains allocated across chat turns even when prefill is
        # the only active execution. Charge those coexisting owners as well.
        native = getattr(self.model, '_native_pipeline', None)
        decoder = getattr(self.model, '_native_decoder', None)
        if ((native is not None and native.active) or
                (decoder is not None and decoder.active)):
            raise RuntimeError('prefill cannot share workspace with an active native decoder')
        owners = dict(prefill=max(required, self.workspace.numel() if self.workspace is not None else 0),
                      attention_bmm_headroom=128 * 2**20)
        if native is not None:
            owners['native_decoder_pipeline'] = native.stats().get('native_total_device_bytes', 0)
        if decoder is not None:
            stats = decoder.stats()
            owners['native_decoder_logits'] = stats.get('decoder_logit_bytes', 0)
            # This field already adds legacy graph logical increments and full
            # token graph capture RESERVED deltas; do not add either again.
            owners['decoder_graphs_conservative'] = stats.get('decoder_graph_bytes', 0)
            # Capture-reserved increments exclude explicitly allocated token
            # graph tensors; their attention workspace is already in this sum.
            owners['native_token_graph_tensors'] = decoder.graph_stats().get(
                'token_graph_owned_tensor_bytes', 0)
        for key, graph in getattr(self.model, '_decode_graphs', {}).items():
            owners['legacy_decode_graph_' + str(key)] = graph.profile().get('allocated_increment_bytes', 0)
        bound = sum(owners.values())
        if bound > self.shared_workspace_reserved_bytes:
            raise MemoryError('shared GPT workspace bound %d exceeds reserved %d bytes: %r' %
                              (bound, self.shared_workspace_reserved_bytes, owners))
        self.shared_workspace_peak_bound_bytes = max(self.shared_workspace_peak_bound_bytes, bound)
        self.shared_workspace_owners = owners
        if self.workspace is None or self.workspace.numel() < required:
            if self._done is not None:
                self._done.synchronize()
            self.workspace = t.empty(required, device=self.device, dtype=t.uint8)
            self.peak_workspace_bytes = max(self.peak_workspace_bytes, required)
        return self.workspace

    def _projection(self, payload, prefix, rows, columns):
        t = self.torch
        blocks, scales = payload[prefix + '_blocks'], payload[prefix + '_scales']
        bias = payload.get(prefix + '_bias')
        if (not blocks.is_cuda or blocks.device != self.device or blocks.dtype not in (t.uint8, t.int8)
                or not blocks.is_contiguous() or blocks.shape[0] != rows
                or math.prod(blocks.shape[1:]) * 2 != columns
                or scales.device != self.device or scales.dtype not in (t.uint8, t.int8)
                or not scales.is_contiguous() or scales.numel() != rows * (columns // 32)):
            raise ValueError('invalid original MXFP4 prefill expert geometry/device/encoding')
        if bias is not None and (bias.device != self.device or bias.dtype != t.bfloat16
                or not bias.is_contiguous() or tuple(bias.shape) != (rows,)):
            raise ValueError('invalid BF16 prefill expert bias')
        return blocks.data_ptr(), scales.data_ptr(), bias.data_ptr() if bias is not None else 0

    def _descriptor(self, payload, positions, topk):
        c = self.model.config
        gate = self._projection(payload, 'gate_up_proj', 2 * c['intermediate_size'], c['hidden_size'])
        down = self._projection(payload, 'down_proj', c['hidden_size'], c['intermediate_size'])
        indices = (ctypes.c_int32 * len(positions))(*(row * topk + rank for row, rank in positions))
        descriptor = NativeExpert(*gate, *down, ctypes.cast(indices, ctypes.c_void_p), len(positions), 0)
        return descriptor, indices

    def project(self, x, payload, prefix):
        """Same-new-math projection for independently composing an eager control."""
        t = self.torch
        outputs = (2 * self.model.config['intermediate_size'] if prefix == 'gate_up_proj'
                   else self.model.config['hidden_size'])
        if prefix not in ('gate_up_proj', 'down_proj'):
            raise ValueError('unknown GPT prefill projection')
        pointers = self._projection(payload, prefix, outputs, x.shape[-1])
        y = t.empty((x.shape[0], outputs), dtype=t.bfloat16, device=self.device)
        self._check(self.dll.hf_gpt_prefill_project(self.context, *pointers, x.data_ptr(), y.data_ptr(),
            x.shape[0], x.shape[-1], outputs, self.workspace.data_ptr(), self.workspace.numel(),
            t.cuda.current_stream().cuda_stream))
        return y

    def _control_batch(self, hidden, payloads, groups, output):
        from mana_engine.adapters.gpt_oss.gpt_oss import interleaved_swiglu
        t, limit = self.torch, self.model.config.get('swiglu_limit', 7.)
        for payload, (_, positions) in zip(payloads, groups):
            selected = t.tensor([row for row, _ in positions], device=self.device, dtype=t.long)
            ranks = t.tensor([rank for _, rank in positions], device=self.device, dtype=t.long)
            x = hidden.index_select(0, selected)
            projected = self.project(x, payload, 'gate_up_proj')
            activated = interleaved_swiglu(projected, t, limit)
            result = self.project(activated, payload, 'down_proj')
            output[selected, ranks] = result
            self.control_calls += 1

    def run(self, hidden, layer, routes, probabilities, ordered_uses=None, planner=None):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('native GPT prefill context cannot be used concurrently')
        try:
            return self._run(hidden, layer, routes, probabilities, ordered_uses, planner)
        finally:
            self._lock.release()

    def _run(self, hidden, layer, routes, probabilities, ordered_uses, planner):
        if self.closed:
            raise RuntimeError('native GPT prefill executor is closed')
        t, c, store = self.torch, self.model.config, self.store
        if (hidden.ndim != 2 or not 1 < hidden.shape[0] <= 1024
                or hidden.shape[1] != c['hidden_size'] or hidden.device != self.device
                or hidden.dtype != t.bfloat16 or not hidden.is_contiguous()
                or probabilities.device != self.device or probabilities.dtype != t.bfloat16
                or tuple(probabilities.shape) != (hidden.shape[0], c['num_experts_per_tok'])
                or len(routes) != hidden.shape[0]):
            raise ValueError('invalid native GPT prefill hidden/probability/route shapes')
        groups = ordered_groups(routes, c['num_local_experts'], ordered_uses)
        if any((layer, expert) not in store.index.groups for expert, _ in groups):
            raise ValueError('unknown GPT prefill expert')
        loan_limit = int(planner is None or planner.scratch > 1)
        with t.cuda.device(self.device), WindowLoan(store,layer,limit=loan_limit) as scratch:
            stream = t.cuda.current_stream()
            if self._done is not None:
                stream.wait_event(self._done)
            workspace = self._buffers(hidden.shape[0])
            output = scratch.empty(t, (hidden.shape[0], c['num_experts_per_tok'], c['hidden_size']),
                                   self.device, t.bfloat16)
            begin = 0
            try:
                while begin < len(groups):
                    protected = len(planner.pins) if planner is not None else 0
                    borrowed = getattr(store.gpu, 'loan_slots', 0)
                    size = batch_capacity(self.batch_experts, store.gpu.slots-borrowed, protected,
                                          planner.scratch-borrowed if planner is not None else None)
                    batch = groups[begin:begin + size]
                    # The old arena threshold assumes one open lease. Before a
                    # grouped acquire, retire only enough old consumers to make
                    # this bounded batch possible; never drain at every group.
                    store.reap()
                    occupied = {entry.value['slot'] for _, entry in planner.pins} if planner else set()
                    occupied.update(lease.value['slot'] for _, lease in store.pending)
                    if store.gpu.slots - getattr(store.gpu,'loan_slots',0) - len(occupied) < len(batch):
                        store.reap(force=True)
                    with ExitStack() as stack:
                        payloads = []
                        for expert, _ in batch:
                            if planner is not None:
                                planner.before_acquire()
                            payloads.append(stack.enter_context(store.expert(layer, expert)))
                        if self.mode == 'control':
                            self._control_batch(hidden, payloads, batch, output)
                        else:
                            descriptions = [self._descriptor(payload, positions, c['num_experts_per_tok'])
                                            for payload, (_, positions) in zip(payloads, batch)]
                            table = (NativeExpert * len(descriptions))(*(item[0] for item in descriptions))
                            # Position arrays remain host-owned through this
                            # call; the DLL copies them into launch arguments.
                            self._check(self.dll.hf_gpt_prefill_submit(self.context, hidden.data_ptr(),
                                output.data_ptr(), table, len(batch), hidden.shape[0],
                                c['num_experts_per_tok'], c['hidden_size'], c['intermediate_size'],
                                c.get('swiglu_limit', 7.), workspace.data_ptr(), workspace.numel(),
                                stream.cuda_stream))
                            self.submissions += 1
                        # Hold before ExitStack closes any weight lease. Each
                        # store lease then records its own compute-stream fence.
                        if planner is not None:
                            for expert, _ in batch:
                                planner.hold(layer, expert)
                    self.peak_batch = max(self.peak_batch, len(batch))
                    self.expert_calls += len(batch)
                    self.routed_rows += sum(len(positions) for _, positions in batch)
                    begin += len(batch)
                self.calls += 1
                # Keep original rank order and Torch's BF16 weighted bmm math.
                return t.bmm(probabilities[:, None, :], output).squeeze(1)
            finally:
                # A failed C ABI may have queued work before reporting an error.
                # Preserve workspace until it is drained, including close/grow.
                if self._done is None:
                    self._done = t.cuda.Event()
                self._done.record(stream)

    def stats(self):
        return dict(prefill_pipeline_mode=self.mode, prefill_pipeline_calls=self.calls,
            prefill_pipeline_experts=self.expert_calls, prefill_pipeline_routed_rows=self.routed_rows,
            prefill_pipeline_submissions=self.submissions, prefill_pipeline_control_calls=self.control_calls,
            prefill_pipeline_requested_batch=self.batch_experts, prefill_pipeline_peak_batch=self.peak_batch,
            prefill_pipeline_workspace_bytes=self.peak_workspace_bytes,
            prefill_pipeline_workspace_current_bytes=self.workspace.numel() if self.workspace is not None else 0,
            prefill_pipeline_workspace_cap_bytes=self.workspace_limit_bytes,
            prefill_pipeline_shared_workspace_reserved_bytes=self.shared_workspace_reserved_bytes,
            prefill_pipeline_shared_workspace_peak_bound_bytes=self.shared_workspace_peak_bound_bytes,
            prefill_pipeline_shared_workspace_last_owners=dict(self.shared_workspace_owners),
            prefill_pipeline_workspace_scope='suballocation of pre-reserved compute workspace; no extra weight bank')

    def release_workspace(self):
        """Drain prefill and release its large buffer before decode capture.

        Keep the cuBLAS handle/configuration for a later chat turn. Reallocation
        and this completion fence belong to the actual request's TTFT.
        """
        with self._lock:
            if self.closed:
                return
            with self.torch.cuda.device(self.device):
                if self._done is not None:
                    self._done.synchronize()
                self.workspace = None

    def close(self):
        with self._lock:
            if self.closed:
                return
            with self.torch.cuda.device(self.device):
                if self._done is not None:
                    self._done.synchronize()
                self._check(self.dll.hf_gpt_prefill_destroy(self.context))
                self.context = ctypes.c_void_p()
                self.workspace = None
                self.closed = True
