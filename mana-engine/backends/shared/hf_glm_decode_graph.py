"""GLM mHC/norm/router graphs and opt-in state-preserving KDA capture."""
from mana_engine.backends.shared.hf_decode_graph import CudaGraphSegment


def graph_policy(model):
    return (bool(getattr(model.store, 'fused_decode_ops', False)),
            bool(getattr(model.store, 'optimized_decode', False)),
            bool(getattr(model, 'stateful_decode_graphs', False)),
            bool(getattr(model.store, 'compact_dense_gemv', False)))


def glm_pre_attention(model, layer, streams):
    prefix = 'model.language_model.layers.%d' % layer
    value, post, comb = model._hc_pre(streams, prefix + '.hc_attn')
    value = model._norm(value, prefix + '.input_layernorm.weight')
    return value, post, comb


def glm_post_attention(model, layer, streams, attention, post, comb):
    prefix = 'model.language_model.layers.%d' % layer
    streams = model._hc_post(streams, attention, post, comb)
    value, post, comb = model._hc_pre(streams, prefix + '.hc_ffn')
    value = model._norm(value, prefix + '.post_attention_layernorm.weight')
    if model.config['mlp_layer_types'][layer] == 'sparse':
        indices, weights = model._router(value, prefix + '.mlp')
        return streams, value, post, comb, indices, weights
    return streams, value, post, comb


def glm_post_ffn(model, streams, value, post, comb):
    return model._hc_post(streams, value, post, comb)


class GlmDecodeGraphs:
    """Pure tensor segments and optional fixed-address recurrent KDA state.

    Only mHC/norm/router resident weights are referenced. The current official
    checkpoint stores these as BF16/F32, so compact dense decoding and its
    temporary workspace are absent from the three original segments. Optional
    KDA capture preserves and restores state during warmup. Dynamic DSA
    attention, expert and shared/dense MLP computation remain outside graphs.
    """
    def __init__(self, model, allocation_limit=256*2**20, rows=1):
        if type(allocation_limit) is not int or allocation_limit < 1:
            raise ValueError('decode graph allocation limit must be positive')
        if rows not in (1,2):raise ValueError('GLM graph rows must be one or two')
        self.rows=rows
        self.verify_owner=model.verify_state if rows==2 else None
        self.model, self.policy = model, graph_policy(model)
        self.stream = model.torch.cuda.Stream(device=model.device)
        self.pool = model.torch.cuda.graph_pool_handle()
        self.pre, self.post, self.after, self.attention = {}, {}, {}, {}
        self.ffn = {}
        self.closed = False
        self.allocation_limit = allocation_limit
        self.allocated_increment_bytes = 0
        self.capture_peak_allocator_bytes = 0

    def _run(self, segments, layer, function, inputs, states=None):
        if self.closed:
            raise RuntimeError('GLM decode graphs are closed')
        if graph_policy(self.model) != self.policy:
            raise RuntimeError('decode graph policy changed; select a matching graph owner')
        if any(value.shape[0] != self.rows for value in inputs):
            raise ValueError('GLM decode graph input row count changed')
        if layer in segments:
            return segments[layer](*inputs)
        t = self.model.torch
        before = t.cuda.memory_allocated(self.model.device)
        if states is None:
            segment = CudaGraphSegment(t, function, stream=self.stream, pool=self.pool)
        else:
            from mana_engine.backends.shared.stateful_decode_graph import StatefulCudaGraphSegment
            segment = StatefulCudaGraphSegment(t, function, states, stream=self.stream, pool=self.pool)
        segments[layer] = segment
        try:
            output = segment(*inputs)
            after = t.cuda.memory_allocated(self.model.device)
            self.allocated_increment_bytes += max(0, after-before)
            self.capture_peak_allocator_bytes = max(self.capture_peak_allocator_bytes,
                t.cuda.max_memory_allocated(self.model.device))
            # Different fusion/router policies have separate pools, but share
            # one model-level graph allowance. Context growth never recaptures.
            other_bytes = sum(owner.allocated_increment_bytes
                for owner in getattr(self.model, '_decode_graphs', {}).values()
                if owner is not self and not owner.closed)
            if self.allocated_increment_bytes + other_bytes > self.allocation_limit:
                raise RuntimeError('GLM decode graphs exceeded their %d-byte workspace limit'
                                   % self.allocation_limit)
            return output
        except BaseException:
            self.close()
            raise

    def pre_attention(self, layer, streams):
        return self._run(self.pre, layer, lambda x: glm_pre_attention(self.model, layer, x), (streams,))

    def post_attention(self, layer, streams, value, post, comb):
        return self._run(self.post, layer,
            lambda x, v, p, c: glm_post_attention(self.model, layer, x, v, p, c),
            (streams, value, post, comb))

    def post_ffn(self, layer, streams, value, post, comb):
        return self._run(self.after, layer,
            lambda x, v, p, c: glm_post_ffn(self.model, x, v, p, c),
            (streams, value, post, comb))

    def kda(self, layer, value, prefix):
        state = self.model.states[layer]
        return self._run(self.attention, layer, lambda x: self.model._kda(x, layer, prefix),
                         (value,), (state['conv'], state['recurrent']))

    def mlp(self, layer, value, prefix):
        return self._run(self.ffn, layer, lambda x:self.model._mlp(x,prefix), (value,))

    def profile(self):
        graphs = tuple(self.pre.values()) + tuple(self.post.values()) + tuple(self.after.values()) + tuple(self.attention.values()) + tuple(self.ffn.values())
        return dict(segments=len(graphs), captures=sum(g.capture_count for g in graphs),
                    replays=sum(g.replay_count for g in graphs),
                    capture_seconds=sum(g.capture_seconds for g in graphs),
                    allocated_increment_bytes=self.allocated_increment_bytes,
                    capture_peak_allocator_bytes=self.capture_peak_allocator_bytes,
                    allocation_limit_bytes=self.allocation_limit)

    def close(self):
        if self.closed:
            return
        graphs = tuple(self.pre.values()) + tuple(self.post.values()) + tuple(self.after.values()) + tuple(self.attention.values()) + tuple(self.ffn.values())
        if any(graph.graph is not None for graph in graphs):
            self.model.torch.cuda.synchronize(self.model.device)
        for graph in graphs:
            graph.close(synchronize=False)
        self.ffn.clear()
        self.pre.clear()
        self.post.clear()
        self.after.clear()
        self.attention.clear()
        self.model = None
        self.verify_owner = None
        self.stream = self.pool = None
        self.closed = True
