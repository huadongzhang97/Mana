"""Fixed-shape, stateless CUDA graph segments around dynamic MoE attention.

These segments deliberately do not own or update KV state. In particular, a
position is never captured as a Python integer: GPT's current cos/sin rows are
inputs, while dynamic KV writes and attention stay in the model's eager path.
No graph is recaptured as context grows. Expert cache addresses are not part of
these graphs either; only resident dense weights may be referenced.
"""

from time import perf_counter


class CudaGraphSegment:
    """Capture one pure tensor function, then reuse its fixed input addresses.

    The function may be called repeatedly during initial warmup. It must have
    no externally visible mutation, host readback, or data-dependent shapes.
    Outputs are borrowed until the next call; consume them on the same stream.
    Changing weights or execution policy requires closing and rebuilding this
    segment. A caller may supply a shared stream/pool only when its segments
    replay serially in the same order they were captured.
    """

    def __init__(self, torch, function, warmup=3, stream=None, pool=None, keep_graph=False):
        if not callable(function) or type(warmup) is not int or warmup < 1:
            raise ValueError('a graph segment requires a function and positive warmup')
        self.torch, self.function, self.warmup = torch, function, warmup
        self.graph = None
        self.static_inputs = self.outputs = self.signature = None
        self.device = self.stream_id = None
        self.capture_count = self.replay_count = 0
        self.capture_seconds = 0.0
        self.capture_stream, self.pool = stream, pool
        self.keep_graph = bool(keep_graph)
        self.closed = False

    @staticmethod
    def _signature(inputs):
        if not inputs or any(not getattr(x, 'is_cuda', False) for x in inputs):
            raise ValueError('decode graph inputs must be nonempty CUDA tensors')
        device = inputs[0].device
        if any(x.device != device for x in inputs):
            raise ValueError('decode graph inputs must share a CUDA device')
        return tuple((tuple(x.shape), x.dtype, x.device, tuple(x.stride())) for x in inputs)

    def __call__(self, *inputs):
        if self.closed:
            raise RuntimeError('decode graph segment is closed')
        signature = self._signature(inputs)
        t = self.torch
        with t.inference_mode(), t.cuda.device(inputs[0].device):
            current = t.cuda.current_stream(inputs[0].device)
            if self.graph is None:
                started = perf_counter()
                self.device, self.stream_id = inputs[0].device, current.cuda_stream
                self.signature = signature
                self.static_inputs = tuple(x.clone() for x in inputs)
                side = self.capture_stream or t.cuda.Stream(device=self.device)
                side.wait_stream(current)
                with t.cuda.stream(side):
                    for _ in range(self.warmup):
                        warm_output = self.function(*self.static_inputs)
                current.wait_stream(side)
                # Warmup outputs must not pin its allocator blocks during
                # capture. The graph retains its own output tensors below.
                del warm_output
                graph = t.cuda.CUDAGraph(keep_graph=True) if self.keep_graph else t.cuda.CUDAGraph()
                with t.cuda.graph(graph, stream=side, pool=self.pool):
                    outputs = self.function(*self.static_inputs)
                self.graph, self.outputs = graph, outputs
                self.capture_count += 1
                self.capture_seconds += perf_counter()-started
            else:
                if signature != self.signature:
                    raise ValueError('decode graph input shape, dtype, device or layout changed')
                if current.cuda_stream != self.stream_id:
                    raise RuntimeError('decode graph segments must replay on their original stream')
                for target, source in zip(self.static_inputs, inputs):
                    target.copy_(source)
            # Capture records work without performing the inference. The
            # first invocation must replay too, using the initialized inputs.
            self.graph.replay()
            self.replay_count += 1
            return self.outputs

    def close(self, synchronize=True):
        if self.closed:
            return
        if self.graph is not None:
            if synchronize:
                self.torch.cuda.synchronize(self.device)
            self.graph.reset()
        self.graph = self.static_inputs = self.outputs = self.function = None
        self.capture_stream = self.pool = None
        self.closed = True


def gpt_pre_attention(model, layer, x, cos, sin):
    """Pure GPT fixed-shape projection/RoPE region; no KV reads or writes."""
    t, c, store = model.torch, model.config, model.store
    base = 'model.layers.%d.' % layer
    hidden = model._norm(x, store.tensor(base+'input_layernorm.weight'))
    q = store.linear(hidden, base+'self_attn.q_proj').reshape(1, c['num_attention_heads'], c['head_dim'])
    k = store.linear(hidden, base+'self_attn.k_proj').reshape(1, c['num_key_value_heads'], c['head_dim'])
    v = store.linear(hidden, base+'self_attn.v_proj').reshape(1, c['num_key_value_heads'], c['head_dim'])
    return model._rope(q, cos, sin), model._rope(k, cos, sin), v


def gpt_post_attention(model, layer, residual, attention):
    """Pure O projection/residual/norm/router region; expert work stays outside."""
    t, c, store = model.torch, model.config, model.store
    base = 'model.layers.%d.' % layer
    hidden = residual+store.linear(attention, base+'self_attn.o_proj')
    normalized = model._norm(hidden, store.tensor(base+'post_attention_layernorm.weight'))
    top = t.topk(store.linear(normalized, base+'mlp.router'), c['num_experts_per_tok'], dim=-1, sorted=True)
    return hidden, normalized, top.indices, t.softmax(top.values, dim=-1)


class GptOssDecodeGraphs:
    """Two stateless segments per layer, lazily captured on the first decode."""

    family_name = 'GPT'

    def __init__(self, model, allocation_limit=256*2**20, exportable=False):
        if type(allocation_limit) is not int or allocation_limit < 1:
            raise ValueError('decode graph allocation limit must be positive')
        self.model = model
        self.fused_decode_ops = bool(getattr(model.store, 'fused_decode_ops', False))
        self.exportable = bool(exportable)
        # One capture stream avoids one cuBLAS workspace per layer. Its shared
        # pool is safe because the model always visits pre/post in layer order.
        self.stream = model.torch.cuda.Stream(device=model.device)
        self.pool = model.torch.cuda.graph_pool_handle()
        self.pre = {}
        self.post = {}
        self.closed = False
        self.allocation_limit = allocation_limit
        self.allocated_increment_bytes = 0
        self.capture_peak_allocator_bytes = 0

    def _run(self, segments, layer, function, inputs):
        if bool(getattr(self.model.store, 'fused_decode_ops', False)) != self.fused_decode_ops:
            raise RuntimeError('decode graph fusion policy changed; select a matching graph owner')
        if layer in segments:
            return segments[layer](*inputs)
        t = self.model.torch
        before = t.cuda.memory_allocated(self.model.device)
        segment = CudaGraphSegment(t, function, stream=self.stream, pool=self.pool,
                                   keep_graph=self.exportable)
        segments[layer] = segment
        try:
            output = segment(*inputs)
            after = t.cuda.memory_allocated(self.model.device)
            self.allocated_increment_bytes += max(0, after-before)
            self.capture_peak_allocator_bytes = max(self.capture_peak_allocator_bytes,
                t.cuda.max_memory_allocated(self.model.device))
            if self.allocated_increment_bytes > self.allocation_limit:
                raise RuntimeError('%s decode graphs exceeded their %d-byte workspace limit'
                                   % (self.family_name, self.allocation_limit))
            return output
        except BaseException:
            # A partially captured layer set must never silently continue.
            self.close()
            raise

    def pre_attention(self, layer, hidden, cos, sin):
        if self.closed:
            raise RuntimeError('GPT decode graphs are closed')
        if hidden.shape[0] != 1 or cos.shape[0] != 1 or sin.shape[0] != 1:
            raise ValueError('GPT decode graphs require one token and one RoPE row')
        return self._run(self.pre, layer,
            lambda x, c, s: gpt_pre_attention(self.model, layer, x, c, s),
            (hidden, cos, sin))

    def post_attention(self, layer, hidden, attention):
        if self.closed:
            raise RuntimeError('GPT decode graphs are closed')
        if hidden.shape[0] != 1 or attention.shape[0] != 1:
            raise ValueError('GPT decode graphs require one token')
        return self._run(self.post, layer,
            lambda x, a: gpt_post_attention(self.model, layer, x, a),
            (hidden, attention))

    def profile(self):
        graphs = tuple(self.pre.values())+tuple(self.post.values())
        return dict(segments=len(graphs), captures=sum(g.capture_count for g in graphs),
                    replays=sum(g.replay_count for g in graphs),
                    capture_seconds=sum(g.capture_seconds for g in graphs),
                    allocated_increment_bytes=self.allocated_increment_bytes,
                    capture_peak_allocator_bytes=self.capture_peak_allocator_bytes,
                    allocation_limit_bytes=self.allocation_limit)

    def close(self):
        if self.closed:
            return
        graphs = tuple(self.pre.values())+tuple(self.post.values())
        if any(graph.graph is not None for graph in graphs):
            self.model.torch.cuda.synchronize(self.model.device)
        for graph in graphs:
            graph.close(synchronize=False)
        self.pre.clear()
        self.post.clear()
        self.model = None
        self.stream = self.pool = None
        self.closed = True


def mimo_pre_attention(model, layer, residual, cos, sin):
    """Pure single-token QKV/RoPE; sliding/full KV residence remains outside."""
    from mana_engine.adapters.mimo.mimo import _attention_geometry
    t, c, store = model.torch, model.config, model.store
    base = 'model.layers.%d.' % layer
    x = model._norm(residual, store.tensor(base+'input_layernorm.weight'))
    swa, heads, kv_heads, dim, vdim = _attention_geometry(c, layer)
    prefix = base+'self_attn.'
    if c.get('attention_projection_layout', 'split') == 'fused_qkv':
        q, k, v = store.linear(x, prefix+'qkv_proj').split((heads*dim, kv_heads*dim, kv_heads*vdim), dim=-1)
    else:
        q, k, v = [store.linear(x, prefix+name+'_proj') for name in ('q', 'k', 'v')]
    if hasattr(model,'normalize_qk'):q,k=model.normalize_qk(q,k,layer)
    q = q.reshape(1, heads, dim).transpose(0, 1)
    k = k.reshape(1, kv_heads, dim).transpose(0, 1)
    v = v.reshape(1, kv_heads, vdim).transpose(0, 1)
    if c.get('attention_value_scale') is not None:
        v = v*c['attention_value_scale']
    # Positions are deliberately absent. Supplied phase rows contain the
    # current position and are copied into the graph's stable input addresses.
    phase = (cos, sin)
    return model._rope(q, None, swa, phase), model._rope(k, None, swa, phase), v


def mimo_post_attention(model, layer, residual, attention):
    """O/residual/norm plus either routing or this layer's dense MLP."""
    c, store = model.config, model.store
    base = 'model.layers.%d.' % layer
    x = residual+store.linear(attention, base+'self_attn.o_proj')
    normalized = model._norm(x, store.tensor(base+'post_attention_layernorm.weight'))
    if c.get('n_routed_experts') and c['moe_layer_freq'][layer]:
        indices, weights = model._route(normalized, layer)
        return x, normalized, indices, weights
    return x+model._mlp(normalized, base+'mlp.'), None, None, None


class MiMoDecodeGraphs(GptOssDecodeGraphs):
    """MiMo's stateless segments use the same checked pool/lifetime machinery.

    Only the generic owner implementation is inherited; GPT tensor equations
    and its phase geometry are not used. Dense and sparse layer graph topology
    are fixed by the loaded configuration, never by per-token routing values.
    """

    family_name = 'MiMo'

    def pre_attention(self, layer, hidden, cos, sin):
        if self.closed:
            raise RuntimeError('MiMo decode graphs are closed')
        if hidden.shape[0] != 1 or tuple(cos.shape[:2]) != (1, 1) or cos.shape != sin.shape:
            raise ValueError('MiMo decode graphs require one token and one RoPE row')
        return self._run(self.pre, layer,
            lambda x, c, s: mimo_pre_attention(self.model, layer, x, c, s),
            (hidden, cos, sin))

    def post_attention(self, layer, hidden, attention):
        if self.closed:
            raise RuntimeError('MiMo decode graphs are closed')
        if hidden.shape[0] != 1 or attention.shape[0] != 1:
            raise ValueError('MiMo decode graphs require one token')
        return self._run(self.post, layer,
            lambda x, a: mimo_post_attention(self.model, layer, x, a),
            (hidden, attention))
