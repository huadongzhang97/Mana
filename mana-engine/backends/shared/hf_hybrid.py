"""Single-token CPU/GPU expert dispatch over the existing encoded arenas.

Only cache misses are eligible for CPU work. The worker sees ready CPU input
and leased CPU views; all cache mutation and CUDA operations stay on its caller.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import time


class HybridExperts:
    def __init__(self, store, cpu_backend=None):
        self.store = store
        self.cpu_borrowed = cpu_backend is not None or callable(getattr(store, 'get_cpu_executor', None))
        if cpu_backend is None:
            from mana_engine.backends.shared.hf_cpu import borrow_cpu_executor
            cpu_backend = borrow_cpu_executor(store)
        self.cpu = cpu_backend
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='hf-expert')
        self.closed = False
        self.cpu_experts = self.gpu_experts = 0
        self.cpu_seconds = 0.
        self.cpu_wait_seconds = 0.
        self.activation_upload_bytes = self.activation_download_bytes = 0
        self._route_host = self._hidden_host = self._cpu_output = None
        self._route_event = self._output_event = None
        self._output_pending = False
        self._output_fence = None
        self._output_stream = None
        self._ready_input = self._ready_hidden = None
        self.profile_times = dict.fromkeys(('route_input_d2h', 'host_acquire',
            'cpu_submit', 'gpu_acquire_submit', 'cpu_output_h2d', 'output_reuse_wait',
            'stack_enqueue'), 0.)
        self.profile_calls = 0

    def _compute_cpu(self, x, payloads, limit, out=None):
        started = time.perf_counter()
        try:
            # Inference mode is thread-local; the caller's scope is insufficient.
            with self.store.torch.inference_mode():
                if out is None:
                    return self.cpu.compute(x, payloads, self.store.index.architecture, limit)
                return self.cpu.compute(x, payloads, self.store.index.architecture, limit, out=out)
        finally:
            self.cpu_seconds += time.perf_counter()-started

    def _wait_output_dma(self):
        if self._output_pending:
            profile = getattr(self.store, 'profile_hybrid', False)
            started = time.perf_counter() if profile else 0.
            self._output_fence.synchronize()
            self._output_pending = False
            if profile:
                self.profile_times['output_reuse_wait'] += time.perf_counter()-started

    def route_to_host(self, indices, x):
        """One stream fence makes both route IDs and the CPU input ready.

        The next layer's fence also covers the preceding CPU-result DMA. A
        worker never touches CUDA; run() must finish before this buffer is reused.
        """
        if self.closed:
            raise RuntimeError('hybrid expert executor is closed')
        t = self.store.torch
        if not x.is_cuda:
            return indices.cpu().tolist()
        if (x.ndim != 2 or x.shape[0] != 1 or x.dtype != t.bfloat16
                or indices.ndim != 2 or indices.shape[0] != 1 or indices.device != x.device):
            raise ValueError('hybrid route transfer requires one CUDA BF16 input row')
        if self._route_host is None or self._route_host.shape != indices.shape or self._route_host.dtype != indices.dtype:
            self._route_host = t.empty(indices.shape, dtype=indices.dtype, device='cpu', pin_memory=True)
        if self._hidden_host is None or self._hidden_host.shape != x.shape:
            self._hidden_host = t.empty(x.shape, dtype=x.dtype, device='cpu', pin_memory=True)
        if self._route_event is None:
            self._route_event = t.cuda.Event()
        stream = t.cuda.current_stream(x.device)
        profile = getattr(self.store, 'profile_hybrid', False)
        started = time.perf_counter() if profile else 0.
        # Normally the preceding output DMA is on this same stream. An explicit
        # dependency also keeps the buffers safe if the caller changes streams.
        if self._output_pending and self._output_stream != stream.cuda_stream:
            if self._output_fence is self._output_event:
                stream.wait_event(self._output_event)
            else:
                self._wait_output_dma()
        self._route_host.copy_(indices, non_blocking=True)
        self._hidden_host.copy_(x, non_blocking=True)
        self._route_event.record(stream)
        self._route_event.synchronize()
        self._output_pending = False
        if profile:
            self.profile_times['route_input_d2h'] += time.perf_counter()-started
        self.activation_download_bytes += x.numel()*x.element_size()
        self._ready_input, self._ready_hidden = x, self._hidden_host
        return self._route_host.tolist()

    def run(self, x, layer, expert_ids, gpu_compute, limit, *, overlap_work=None):
        """Run routed experts and optionally enqueue independent caller work.

        ``overlap_work`` executes once, on the calling thread and stream. When
        there is CPU work, it is called after submitting its first batch and
        before joining that worker, so GPU-only shared experts can overlap the
        CPU FFN. The callback must not acquire routed-expert arena leases.
        """
        if self.closed:
            raise RuntimeError('hybrid expert executor is closed')
        ids = list(expert_ids)
        store, t = self.store, self.store.torch
        profile = getattr(store, 'profile_hybrid', False)
        if profile:
            self.profile_calls += 1
        if (x.ndim != 2 or x.shape[0] != 1 or x.dtype != t.bfloat16
                or not ids or any(type(e) is not int for e in ids)
                or len(set(ids)) != len(ids)
                or any((layer, e) not in store.index.groups for e in ids)):
            raise ValueError('hybrid experts require one BF16 row and distinct valid expert IDs')
        cap = store.cpu_experts
        if type(cap) is not int or cap < -1:
            raise ValueError('CPU expert limit must be -1 or nonnegative')
        hits = [e for e in ids if (layer, e) in store.gpu.cache.entries]
        misses = [e for e in ids if (layer, e) not in store.gpu.cache.entries]
        cpu_ids = misses if cap == -1 else misses[:cap]
        # Acquire GPU hits first, protecting them before any miss can evict one.
        gpu_ids = hits+[e for e in misses if e not in cpu_ids]
        output = {}
        cpu_input = self._ready_hidden if self._ready_input is x else None
        self._ready_input = self._ready_hidden = None
        overlap_pending = overlap_work

        def run_overlap():
            nonlocal overlap_pending
            if overlap_pending is not None:
                callback, overlap_pending = overlap_pending, None
                callback()

        @contextmanager
        def gpu_payloads(batch):
            started = time.perf_counter() if profile else 0.
            with store.experts(layer, batch) as payloads:
                if profile:
                    self.profile_times['gpu_acquire_submit'] += time.perf_counter()-started
                yield payloads

        def gpu_result(batch, payloads):
            started = time.perf_counter() if profile else 0.
            values = gpu_compute(payloads)
            if tuple(values.shape) != (len(batch), x.shape[1]):
                raise ValueError('GPU expert output shape mismatch')
            output.update((e, values[row]) for row, e in enumerate(batch))
            self.gpu_experts += len(batch)
            if profile:
                self.profile_times['gpu_acquire_submit'] += time.perf_counter()-started

        def cpu_batches(first_gpu=None):
            nonlocal cpu_input
            if not cpu_ids:
                run_overlap()
                if first_gpu is not None:
                    first_gpu()
                return
            # route_to_host normally supplied a ready pinned row already.
            # Keep the direct-call/CPU-test fallback independent of CUDA buffers.
            if cpu_input is None:
                started = time.perf_counter() if profile else 0.
                cpu_input = x.detach().to(device='cpu', non_blocking=False).contiguous()
                self.activation_download_bytes += cpu_input.numel()*cpu_input.element_size()
                if profile:
                    self.profile_times['route_input_d2h'] += time.perf_counter()-started
            # Drain earlier DMA owners before CPU leases. Concurrent GPU uploads
            # are allowed only by the capacity-checked branch below.
            started = time.perf_counter() if profile else 0.
            store.uploader.reap(force=True)
            if profile:
                self.profile_times['host_acquire'] += time.perf_counter()-started
            for start in range(0, len(cpu_ids), store.host.slots):
                batch = cpu_ids[start:start+store.host.slots]
                with ExitStack() as leases:
                    started = time.perf_counter() if profile else 0.
                    payloads = [leases.enter_context(store.host_expert(layer, e)) for e in batch]
                    if profile:
                        self.profile_times['host_acquire'] += time.perf_counter()-started
                    out = None
                    if x.is_cuda:
                        # The next route fence normally made this a no-op. For
                        # multiple RAM-sized batches within one layer, wait here
                        # before the worker can overwrite the previous DMA source.
                        self._wait_output_dma()
                        if (self._cpu_output is None or self._cpu_output.shape[0] < len(batch)
                                or self._cpu_output.shape[1] != x.shape[1]):
                            self._cpu_output = t.empty((len(ids), x.shape[1]), dtype=t.bfloat16,
                                                       device='cpu', pin_memory=True)
                        out = self._cpu_output[:len(batch)]
                    started = time.perf_counter() if profile else 0.
                    future = self.pool.submit(self._compute_cpu, cpu_input, payloads, limit, out)
                    if profile:
                        self.profile_times['cpu_submit'] += time.perf_counter()-started
                    try:
                        run_overlap()
                        if first_gpu is not None:
                            first_gpu()
                            first_gpu = None
                        started = time.perf_counter()
                        try:
                            values = future.result()
                        finally:
                            self.cpu_wait_seconds += time.perf_counter()-started
                    except BaseException:
                        # A GPU failure must still join CPU readers before any
                        # host lease is returned to the eviction/reuse pool.
                        try:
                            future.result()
                        except BaseException:
                            pass
                        raise
                    if (tuple(values.shape) != (len(batch), x.shape[1])
                            or values.dtype != t.bfloat16 or values.device.type != 'cpu'):
                        raise ValueError('CPU expert output must be CPU BF16 [experts, hidden]')
                    self.cpu_experts += len(batch)
                    self.activation_upload_bytes += values.numel()*values.element_size()
                    started = time.perf_counter() if profile else 0.
                    if x.is_cuda:
                        stream = t.cuda.current_stream(x.device)
                        if self._output_event is None:
                            self._output_event = t.cuda.Event()
                        # Retain a stream fence before enqueueing the copy; event
                        # recording failure cannot lose the pinned buffer owner.
                        self._output_pending = True
                        self._output_fence = stream
                        self._output_stream = stream.cuda_stream
                    uploaded = values.to(device=x.device, non_blocking=x.is_cuda)
                    if x.is_cuda:
                        self._output_event.record(stream)
                        self._output_fence = self._output_event
                    output.update((e, uploaded[row]) for row, e in enumerate(batch))
                    if profile:
                        self.profile_times['cpu_output_h2d'] += time.perf_counter()-started

        gpu_misses = len(misses)-len(cpu_ids)
        if (cpu_ids and len(gpu_ids) <= store.gpu.slots
                and store.host.slots >= len(cpu_ids)+gpu_misses+1):
            # In the normal large arena, start CPU work before the GPU miss
            # uploads as well as before its FFN. Each pending upload can own a
            # host lease without exhausting the space left by CPU readers.
            store.reap(force=True)
            def upload_and_compute_gpu():
                if gpu_ids:
                    with gpu_payloads(gpu_ids) as payloads:
                        gpu_result(gpu_ids, payloads)
            cpu_batches(upload_and_compute_gpu)
        elif len(gpu_ids) <= store.gpu.slots:
            if gpu_ids:
                with gpu_payloads(gpu_ids) as payloads:
                    cpu_batches(lambda: gpu_result(gpu_ids, payloads))
            else:
                # Also fence earlier consumers in the CPU-only case before
                # acquiring a complete RAM group at a layer boundary.
                store.reap(force=True)
                cpu_batches()
        else:
            # Tiny GPU arenas cannot lease a complete selected group. Run
            # bounded GPU chunks before CPU work, never oversubscribing either
            # arena or holding CPU slots needed by an intervening GPU upload.
            for start in range(0, len(gpu_ids), store.gpu.slots):
                batch = gpu_ids[start:start+store.gpu.slots]
                with gpu_payloads(batch) as payloads:
                    gpu_result(batch, payloads)
            cpu_batches()
        # Original top-k / expert-major order is restored before the adapter's
        # unchanged weighted sum and BF16 rounding boundaries.
        started = time.perf_counter() if profile else 0.
        result = t.stack([output[e] for e in ids], dim=0)
        if profile:
            self.profile_times['stack_enqueue'] += time.perf_counter()-started
        return result

    def stats(self):
        return dict(hybrid_cpu_experts=self.cpu_experts,
                    hybrid_gpu_experts=self.gpu_experts,
                    hybrid_cpu_seconds=self.cpu_seconds,
                    hybrid_cpu_wait_seconds=self.cpu_wait_seconds,
                    hybrid_activation_upload_bytes=self.activation_upload_bytes,
                    hybrid_activation_download_bytes=self.activation_download_bytes,
                    hybrid_profile_calls=self.profile_calls,
                    **{'hybrid_profile_'+name+'_seconds': value for name, value in self.profile_times.items()})

    def close(self):
        if not self.closed:
            self.pool.shutdown(wait=True)
            self._wait_output_dma()
            if callable(getattr(self.cpu, 'close', None)):
                self.cpu.close()
            self.closed = True
