"""Bounded GPT prefill split over existing GPU residency and encoded CPU FFNs.

This opt-in path never uploads a missing expert to the GPU. It retains one
bounded group of host leases while a CPU batch runs and overlaps ready GPU
experts on the caller's CUDA stream. Dense/attention and final BF16 route
weighting remain owned by GptOssModel. Multi-row CPU projections preserve the
single-row CPU kernel's accumulation order; cuBLAS prefill may round differently.
"""
from concurrent.futures import ThreadPoolExecutor
from mana_engine.core.prefill_loan import WindowLoan
from contextlib import ExitStack
import math
import time


class GptPrefillResidency:
    """Causal per-layer tail prior, protected inside the existing GPU arena.

    Candidate computation already needs the expert's one GPU upload. A small
    quota from every layer remains pinned until this prefill chunk completes;
    ordinary non-candidates share the remaining scratch slots. No future
    decode route, model copy, or additional arena is used.
    """
    def __init__(self, model, tail_tokens=8):
        if type(tail_tokens) is not int or not 1 <= tail_tokens <= 1024:
            raise ValueError('GPT prefill tail length must be in 1..1024')
        self.model, self.store, self.tail_tokens = model, model.store, tail_tokens
        self.pins, self.held = [], set()
        self.selected = {}
        self.completed_chunks = self.protected_experts = self.peak_pins = 0
        self.scratch = max(2, model.config['num_experts_per_tok'])
        self.capacity = max(0, self.store.gpu.slots-self.scratch)

    def plan(self, layer, routes, uses):
        if layer in self.selected:
            raise RuntimeError('GPT prefill layer was planned more than once in a chunk')
        layers = self.model.config['num_hidden_layers']
        base, extra = divmod(self.capacity, layers)
        quota = base+(layer < extra)
        counts, last, tail = {}, {}, {}
        first = max(0, len(routes)-self.tail_tokens)
        for row, experts in enumerate(routes):
            for expert in experts:
                counts[expert] = counts.get(expert, 0)+1
                last[expert] = row
                if row >= first:
                    tail[expert] = tail.get(expert, 0)+1
        selected = set(sorted(uses, key=lambda e: (tail.get(e, 0), last[e], counts[e], -e),
                              reverse=True)[:quota])
        self.selected[layer] = selected
        # Preserve candidates that were resident before this layer's other
        # expert scans; otherwise a delayed candidate could be uploaded twice.
        for expert in selected:
            entry = self.store.gpu.cache.entries.get((layer, expert))
            if entry is not None and entry.ready:
                self.hold(layer, expert)
        return sorted(uses.items(), key=lambda item: (item[0] in selected,
            tail.get(item[0], 0), last[item[0]], counts[item[0]], -item[0]))

    def hold(self, layer, expert):
        key = layer, expert
        if expert not in self.selected.get(layer, ()) or key in self.held:
            return
        raw = self.store.gpu.cache.cache
        with raw.lock:
            original = raw.entries.get(key)
            if original is None or not original.ready:
                raise RuntimeError('cannot protect an absent GPT prefill candidate')
            used, generation = original.used, original.generation
            entry = raw.acquire(key)
            if entry is not None:
                entry.used = used  # Ownership is not another route demand.
                self.pins.append((raw, entry))
            if entry is not original or entry.generation != generation:
                raise RuntimeError('GPT prefill candidate changed while pinning')
        self.held.add(key)
        self.peak_pins = max(self.peak_pins, len(self.pins))
        if len(self.pins) > self.capacity:
            raise RuntimeError('GPT prefill protected set exceeds its bounded quota')

    def before_acquire(self):
        """Make room for a new ordinary consumer beside protected slots.

        HFWeights' normal pending threshold assumes nearly the whole arena is
        evictable. Tail protection leaves only a few scratch slots, so retire
        completed/queued readers before those temporary leases fill them all.
        """
        self.store.reap()
        occupied = {entry.value['slot'] for _, entry in self.pins}
        occupied.update(lease.value['slot'] for _, lease in self.store.pending)
        if len(occupied) >= self.store.gpu.slots - getattr(self.store.gpu,'loan_slots',0):
            self.store.reap(force=True)

    def stage_candidates(self, layer):
        """For CPU split, upload only this chunk's selected GPU candidates."""
        for expert in sorted(self.selected.get(layer, ())):
            if (layer, expert) not in self.held:
                self.before_acquire()
                with self.store.expert(layer, expert):
                    self.hold(layer, expert)

    def finish(self):
        if self.selected:
            self.completed_chunks += 1
            self.protected_experts += len(self.held)
        while self.pins:
            raw, entry = self.pins[-1]
            raw.release(entry)
            self.pins.pop()
        self.held.clear()
        self.selected.clear()

    def stats(self):
        return dict(prefill_residency_chunks=self.completed_chunks,
                    prefill_residency_tail_tokens=self.tail_tokens,
                    prefill_residency_protected_experts=self.protected_experts,
                    prefill_residency_peak_pins=self.peak_pins,
                    prefill_residency_capacity=self.capacity,
                    prefill_residency_scratch_slots=self.scratch,
                    prefill_residency_live_pins=len(self.pins))


class GptPrefillExperts:
    row_tile = 64

    def __init__(self, model, cpu_backend=None):
        self.model, self.store = model, model.store
        self.cpu_borrowed = cpu_backend is not None or callable(getattr(self.store, 'get_cpu_executor', None))
        if cpu_backend is None:
            from mana_engine.backends.shared.hf_cpu import borrow_cpu_executor
            cpu_backend = borrow_cpu_executor(self.store, model.torch)
        if not getattr(cpu_backend, 'has_rows', False):
            raise RuntimeError('hybrid GPT prefill requires the batched CPU expert library')
        self.cpu = cpu_backend
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='gpt-prefill')
        self.closed = False
        self.calls = self.cpu_experts = self.gpu_experts = 0
        self.cpu_rows = self.gpu_rows = 0
        self.cpu_seconds = self.cpu_wait_seconds = 0.
        self.activation_download_bytes = self.activation_upload_bytes = 0
        self.avoided_weight_upload_bytes = 0

    def _cpu_batch(self, hidden, group, output):
        """CPU only: callers keep all supplied expert leases until it returns."""
        started = time.perf_counter()
        t, limit = self.model.torch, self.model.config.get('swiglu_limit', 7.)
        try:
            with t.inference_mode():
                offset = 0
                for _, positions, payload in group:
                    ids = t.tensor([row for row, _ in positions], dtype=t.long, device='cpu')
                    for begin in range(0, len(positions), self.row_tile):
                        end = min(len(positions), begin+self.row_tile)
                        x = hidden.index_select(0, ids[begin:end]).contiguous()
                        self.cpu.compute_rows(x, payload, 'gpt_oss', limit,
                                              out=output[offset+begin:offset+end])
                    offset += len(positions)
        finally:
            self.cpu_seconds += time.perf_counter()-started
        return output

    def _gpu(self, hidden, layer, expert, positions, output):
        from mana_engine.adapters.gpt_oss.gpt_oss import interleaved_swiglu
        t, c, store = self.model.torch, self.model.config, self.store
        # No miss may reach store.expert(), so prefill cannot evict an unrelated
        # decode resident. Concurrent arena mutations are outside model contract.
        entry = store.gpu.cache.entries.get((layer, expert))
        if entry is None or not entry.ready:
            raise RuntimeError('GPU prefill residency changed while executing a layer')
        selected = t.tensor([row for row, _ in positions], device=hidden.device, dtype=t.long)
        ranks = t.tensor([rank for _, rank in positions], device=hidden.device, dtype=t.long)
        x = hidden.index_select(0, selected)
        with store.expert(layer, expert) as weights:
            gate, down = weights['gate_up_proj_blocks'], weights['down_proj_blocks']
            if (gate.shape[0] != 2*c['intermediate_size']
                    or math.prod(gate.shape[1:])*2 != c['hidden_size']
                    or down.shape[0] != c['hidden_size']
                    or math.prod(down.shape[1:])*2 != c['intermediate_size']):
                raise ValueError('invalid GPT prefill expert matrix shape')
            projected = store.linear(x, 'gate_up_proj', weights)
            activated = interleaved_swiglu(projected, t, c.get('swiglu_limit', 7.))
            result = store.linear(activated, 'down_proj', weights)
            output[selected, ranks] = result
        self.gpu_experts += 1
        self.gpu_rows += len(positions)

    def run(self, hidden, layer, routes, probabilities):
        if self.closed:
            raise RuntimeError('GPT prefill executor is closed')
        t, store, c = self.model.torch, self.store, self.model.config
        if (hidden.ndim != 2 or hidden.shape[1] != c['hidden_size']
                or hidden.dtype != t.bfloat16 or not 1 < hidden.shape[0] <= self.model.max_chunk
                or len(routes) != hidden.shape[0]
                or tuple(probabilities.shape) != (hidden.shape[0], c['num_experts_per_tok'])
                or any(len(ids) != c['num_experts_per_tok'] or len(set(ids)) != len(ids)
                       or any(type(expert) is not int or (layer, expert) not in store.index.groups
                              for expert in ids) for ids in routes)):
            raise ValueError('invalid GPT prefill routes or hidden geometry')
        if store.host.slots < 1:
            raise MemoryError('GPT prefill requires a host expert slot')
        uses = {}
        for row, ids in enumerate(routes):
            for rank, expert in enumerate(ids):
                uses.setdefault(expert, []).append((row, rank))
        store.reap(force=True)
        gpu, cpu = [], []
        for expert, positions in uses.items():
            entry = store.gpu.cache.entries.get((layer, expert))
            (gpu if entry is not None and entry.ready else cpu).append((expert, positions))
        with WindowLoan(store,layer,limit=int(hidden.is_cuda)) as scratch:
            output = scratch.empty(t, (hidden.shape[0], c['num_experts_per_tok'], c['hidden_size']),
                                   device=hidden.device, dtype=t.bfloat16)
            return self._dispatch(hidden, layer, probabilities, gpu, cpu, output, scratch)

    def _dispatch(self, hidden, layer, probabilities, gpu, cpu, output, scratch):
        t, store = self.model.torch, self.store
        cpu_input = None
        if cpu:
            if hidden.is_cuda:
                cpu_input = t.empty(hidden.shape, dtype=t.bfloat16, device='cpu', pin_memory=True)
                cpu_input.copy_(hidden, non_blocking=True)
                fence = t.cuda.Event()
                fence.record(t.cuda.current_stream(hidden.device))
                fence.synchronize()
            else:
                cpu_input = hidden.detach().contiguous()
            self.activation_download_bytes += hidden.numel()*hidden.element_size()
        gpu_pending = True
        slots = store.host.slots - sum(original is not None for _,_,original in scratch.rows)
        for begin in range(0, len(cpu), slots):
            batch = cpu[begin:begin+slots]
            with ExitStack() as leases:
                group = [(expert, positions, leases.enter_context(store.host_expert(layer, expert)))
                         for expert, positions in batch]
                pairs = [position for _, positions in batch for position in positions]
                host_output = t.empty((len(pairs), hidden.shape[1]), dtype=t.bfloat16,
                                      device='cpu', pin_memory=hidden.is_cuda)
                future = self.pool.submit(self._cpu_batch, cpu_input, group, host_output)
                try:
                    if gpu_pending:
                        gpu_pending = False
                        for expert, positions in gpu:
                            self._gpu(hidden, layer, expert, positions, output)
                    started = time.perf_counter()
                    try:
                        values = future.result()
                    finally:
                        self.cpu_wait_seconds += time.perf_counter()-started
                except BaseException:
                    # Even a CUDA launch error cannot release a host weight
                    # while its CPU worker is still reading that lease.
                    try:
                        future.result()
                    except BaseException:
                        pass
                    raise
                uploaded = values.to(device=hidden.device, non_blocking=hidden.is_cuda)
                selected = t.tensor([row for row, _ in pairs], device=hidden.device, dtype=t.long)
                ranks = t.tensor([rank for _, rank in pairs], device=hidden.device, dtype=t.long)
                output[selected, ranks] = uploaded
                self.cpu_experts += len(batch)
                self.cpu_rows += len(pairs)
                self.activation_upload_bytes += values.numel()*values.element_size()
                self.avoided_weight_upload_bytes += sum(
                    sum(spec.nbytes for spec in store.index.groups[layer, expert].values())
                    for expert, _ in batch)
        if gpu_pending:
            for expert, positions in gpu:
                self._gpu(hidden, layer, expert, positions, output)
        self.calls += 1
        return t.bmm(probabilities[:, None, :], output).squeeze(1)

    def stats(self):
        return dict(prefill_hybrid_calls=self.calls, prefill_cpu_experts=self.cpu_experts,
                    prefill_gpu_experts=self.gpu_experts, prefill_cpu_expert_rows=self.cpu_rows,
                    prefill_gpu_expert_rows=self.gpu_rows, prefill_cpu_seconds=self.cpu_seconds,
                    prefill_cpu_wait_seconds=self.cpu_wait_seconds,
                    prefill_activation_download_bytes=self.activation_download_bytes,
                    prefill_activation_upload_bytes=self.activation_upload_bytes,
                    prefill_avoided_weight_upload_bytes=self.avoided_weight_upload_bytes)

    def close(self):
        if self.closed:
            return
        self.pool.shutdown(wait=True)
        self.closed = True
