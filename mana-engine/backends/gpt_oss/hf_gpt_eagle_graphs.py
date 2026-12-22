"""Short-batch verifier reusing the production native token's CUDA equations.

Each dense/attention region is captured once per layer and batch width. Rows
keep the one-token GEMV and native attention reduction, instead of switching
to prefill GEMM/SDPA. KV writes during capture warmup are idempotent appends at
the supplied, uncommitted positions; no committed prefix position is written.
Expert execution remains a bounded CPU/GPU split between graph replays.
"""
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
from pathlib import Path

from mana_engine.backends.shared.hf_decode_graph import CudaGraphSegment, gpt_pre_attention, gpt_post_attention


class EagleGraphs:
    def __init__(self, model, draft):
        self.model, self.draft = model, draft
        self.t = model.torch
        path = native_artifact_path("build/hf/gpt_graph_kernels.dll")
        self.lib = ctypes.CDLL(str(path))
        ptr, integer, u64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64
        self.lib.gpt_graph_kernels_abi.restype = integer
        if self.lib.gpt_graph_kernels_abi() != 1:
            raise RuntimeError("Unknown native attention ABI")
        self.lib.gpt_graph_attention_workspace_bytes.argtypes = [integer]*3
        self.lib.gpt_graph_attention_workspace_bytes.restype = u64
        self.lib.gpt_graph_kv_write.argtypes = [ptr]*4+[integer]*3+[ptr]*2
        self.lib.gpt_graph_kv_write.restype = integer
        self.lib.gpt_graph_attention.argtypes = [ptr]*8+[integer]*5+[u64, ptr, ptr]
        self.lib.gpt_graph_attention.restype = integer
        c = model.config
        self.workspace_bytes = self.lib.gpt_graph_attention_workspace_bytes(
            c["num_attention_heads"], c["head_dim"], model.context)
        if not self.workspace_bytes:
            raise RuntimeError("Invalid native attention workspace")
        self.segments = {}
        # cuBLAS keeps a workspace per stream. One stream avoids retaining
        # a separate workspace for every layer and verification width.
        self.capture_stream = self.t.cuda.Stream(device=model.device)
        self.closed = False
        self.capture_seconds = 0.

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError("Native speculative graph launch failed: %d" % code)

    def region(self, layer, x, states):
        m, t, c = self.model, self.t, self.model.config
        base = "model.layers.%d." % layer
        n = x.shape[0]
        status = t.zeros((n,), dtype=t.int32, device=m.device)
        workspace = t.empty(self.workspace_bytes, dtype=t.uint8, device=m.device)
        kv = m.kv[layer]
        sinks = m.store.tensor(base+"self_attn.sinks")
        window = c["sliding_window"] if c["layer_types"][layer] == "sliding_attention" else 0
        phase_cos = m.cos.index_select(0, states[:, 1])
        phase_sin = m.sin.index_select(0, states[:, 1])
        residuals, normalized, routes, probabilities = [], [], [], []
        stream = t.cuda.current_stream().cuda_stream
        for row in range(n):
            q, k, v = gpt_pre_attention(m, layer, x[row:row+1],
                                       phase_cos[row:row+1], phase_sin[row:row+1])
            state, error = states[row], status[row:row+1]
            self.check(self.lib.gpt_graph_kv_write(k.data_ptr(), v.data_ptr(), kv.data_ptr(),
                       state.data_ptr(), c["num_key_value_heads"], c["head_dim"], m.context,
                       error.data_ptr(), stream))
            attention = t.empty((1, c["num_attention_heads"]*c["head_dim"]), dtype=m.dtype, device=m.device)
            self.check(self.lib.gpt_graph_attention(q.data_ptr(), kv.data_ptr(), sinks.data_ptr(),
                       state.data_ptr(), workspace.data_ptr(), attention.data_ptr(), None, None,
                       c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"],
                       m.context, window, self.workspace_bytes, error.data_ptr(), stream))
            y, h, indices, probs = gpt_post_attention(m, layer, x[row:row+1], attention)
            residuals.append(y)
            normalized.append(h)
            routes.append(indices)
            probabilities.append(probs)
        return (t.cat(residuals), t.cat(normalized), t.cat(routes), t.cat(probabilities), status)

    def head(self, x):
        m, t = self.model, self.t
        return t.cat([m.store.linear(m._norm(x[i:i+1], m.store.tensor("model.norm.weight")), "lm_head")
                      for i in range(x.shape[0])])


    def draft_region(self, features, state):
        m, t, d = self.model, self.t, self.draft
        c = d.config
        qh, kh, dim = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
        embed = d.w['embed_tokens.weight'].index_select(0, state[:1])
        hidden = d.linear(features, 'fc.weight') if features.shape[-1] != c['hidden_size'] else features
        x = t.cat((d.norm(embed, 'midlayer.input_layernorm.weight'),
                   d.norm(hidden, 'midlayer.hidden_norm.weight')), dim=-1)
        q, k, v = [d.linear(x, 'midlayer.self_attn.'+name+'_proj.weight').reshape(1, heads, dim)
                   for name, heads in (('q', qh), ('k', kh), ('v', kh))]
        co = d.cos.index_select(0, state[1:2])[:, None]
        si = d.sin.index_select(0, state[1:2])[:, None]
        def rotate(value):
            a, b = value.chunk(2, dim=-1)
            return t.cat((a*co-b*si, b*co+a*si), dim=-1)
        q, k = rotate(q), rotate(k)
        status = t.zeros(1, dtype=t.int32, device=m.device)
        size = self.lib.gpt_graph_attention_workspace_bytes(qh, dim, m.context)
        workspace = t.empty(size, dtype=t.uint8, device=m.device)
        sinks = t.full((qh,), -float('inf'), dtype=m.dtype, device=m.device)
        attention = t.empty((1, qh*dim), dtype=m.dtype, device=m.device)
        stream = t.cuda.current_stream(m.device).cuda_stream
        self.check(self.lib.gpt_graph_kv_write(k.data_ptr(), v.data_ptr(), d.kv.data_ptr(),
                   state.data_ptr(), kh, dim, m.context, status.data_ptr(), stream))
        self.check(self.lib.gpt_graph_attention(q.data_ptr(), d.kv.data_ptr(), sinks.data_ptr(),
                   state.data_ptr(), workspace.data_ptr(), attention.data_ptr(), None, None,
                   qh, kh, dim, m.context, 0, size, status.data_ptr(), stream))
        hidden = hidden+d.linear(attention, 'midlayer.self_attn.o_proj.weight')
        x = d.norm(hidden, 'midlayer.post_attention_layernorm.weight')
        hidden = hidden+d.linear(t.nn.functional.silu(d.linear(x, 'midlayer.mlp.gate_proj.weight'))*
                                d.linear(x, 'midlayer.mlp.up_proj.weight'), 'midlayer.mlp.down_proj.weight')
        logits = d.linear(d.norm(hidden, 'norm.weight'), 'lm_head.weight')
        token = d.d2t.index_select(0, logits.argmax(-1))
        return hidden, token, status

    def capture(self, register, widths):
        m, t, c = self.model, self.t, self.model.config
        if m.position:
            raise RuntimeError('Capture Eagle graphs before committing a prompt')
        def add(kind, n, layer, function, *args):
            segment = CudaGraphSegment(t, function, stream=self.capture_stream, keep_graph=True)
            self.segments[kind, n, layer] = segment
            segment(*args)
            outputs = segment.outputs if isinstance(segment.outputs, tuple) else (segment.outputs,)
            pointers = [x.data_ptr() for x in (*segment.static_inputs, *outputs)]
            register(kind, n, layer, int(segment.graph.raw_cuda_graph()), pointers)
        for n in widths:
            x = t.zeros((n, c['hidden_size']), dtype=m.dtype, device=m.device)
            states = t.zeros((n, 2), dtype=t.int64, device=m.device)
            states[:, 1] = t.arange(n, device=m.device)
            for layer in range(c['num_hidden_layers']):
                add(0, n, layer, lambda x, s, layer=layer: self.region(layer, x, s), x, states)
            probs = t.zeros((n, c['num_experts_per_tok']), dtype=m.dtype, device=m.device)
            output = t.zeros((n, c['num_experts_per_tok'], c['hidden_size']), dtype=m.dtype, device=m.device)
            add(1, n, 0, lambda residual, p, out: residual+t.bmm(p[:, None, :], out).squeeze(1),
                x, probs, output)
            def head(value):
                logits = self.head(value)
                return logits, logits.argmax(-1)
            add(2, n, 0, head, x)
        for kind, factor in ((3, 3), (4, 1)):
            add(kind, 1, 0, self.draft_region,
                t.zeros((1, factor*c['hidden_size']), dtype=m.dtype, device=m.device),
                t.zeros(2, dtype=t.int64, device=m.device))
        t.cuda.synchronize(m.device)
        self.draft.reset()

    def stats(self):
        return dict(captures=sum(s.capture_count for s in self.segments.values()),
                    capture_seconds=sum(s.capture_seconds for s in self.segments.values()))

    def close(self):
        if self.closed:
            return
        self.t.cuda.synchronize(self.model.device)
        for graph in self.segments.values():
            graph.close(synchronize=False)
        self.segments.clear()
        self.closed = True
