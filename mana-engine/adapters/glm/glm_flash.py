"""Text-only GLM-5.3-Flash execution over the bounded HF weight store.

The released ``glm5_next`` model combines Kimi Delta Attention, NoPE MLA
with a learned k-pool sparse indexer, mHC, and clamped SwiGLU experts.
Equations follow Transformers 5.16.1 ``modeling_glm5_next.py`` (Apache-2.0):
https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/glm5_next/modeling_glm5_next.py

Only text inference is implemented: vision and the optional next-token
prediction layer are deliberately not included in the required weights.
Routed expert residency belongs to the supplied store, not this adapter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from mana_engine.backends.shared.compiled_decoder import CompiledDecodeMixin


PREFIX = "model.language_model"


def _text_config(config):
    return config.get("text_config", config)


def _linear_config(config):
    c = _text_config(config)
    linear = c.get("linear_attn_config", {})
    return (int(linear.get("num_heads", c.get("linear_num_heads", 64))),
            int(linear.get("head_dim", c.get("linear_head_dim", 128))),
            int(linear.get("short_conv_kernel_size", c.get("linear_conv_kernel_dim", 4))),
            linear.get("gate_lower_bound", c.get("linear_lower_bound", -5.0)))


def required_dense_names(config):
    """Exact unquantized tensor names; the store additionally reads FP8 scales."""
    c = _text_config(config)
    names = [f"{PREFIX}.embed_tokens.weight", f"{PREFIX}.norm.weight", "lm_head.weight"]
    for layer, kind in enumerate(c["layer_types"]):
        p = f"{PREFIX}.layers.{layer}"
        names += [f"{p}.{n}.weight" for n in ("input_layernorm", "post_attention_layernorm")]
        names += [f"{p}.hc_{site}_{part}" for site in ("attn", "ffn") for part in ("fn", "base", "scale")]
        a = f"{p}.self_attn"
        if kind == "linear_attention":
            names += [f"{a}.{n}.weight" for n in (
                "q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "f_b_proj",
                "g_a_proj", "g_b_proj", "o_proj", "o_norm", "q_conv1d", "k_conv1d", "v_conv1d")]
            names += [f"{a}.A_log", f"{a}.dt_bias"]
        elif kind == "deepseek_sparse_attention":
            names += [f"{a}.{n}.weight" for n in ("q_a_proj", "q_a_layernorm", "q_b_proj",
                "kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj", "o_proj")]
            names += [f"{a}.indexer.{n}.weight" for n in ("wq_b", "wk", "weights_proj", "k_norm")]
            names += [f"{a}.indexer.{n}" for n in ("k_norm.bias", "index_kpool_compress_ape", "index_kpool_compress_gate")]
        else:
            raise ValueError(f"unsupported GLM attention kind: {kind}")
        sparse = c.get("mlp_layer_types", [])[layer] == "sparse"
        m = f"{p}.mlp"
        if sparse:
            names += [f"{m}.gate.weight", f"{m}.gate.e_score_correction_bias"]
            m += ".shared_experts"
        names += [f"{m}.{role}_proj.weight" for role in ("gate", "up", "down")]
    return names


def kv_bytes(config, context, element_bytes=2):
    """Persistent state allocation, excluding bounded per-forward workspace.

    FP32 KDA state; dtype-sized causal convolution history, MLA latent rows,
    compressed indexer pools, and the current pool's raw keys/gates.
    """
    c = _text_config(config)
    heads, dim, kernel, _ = _linear_config(c)
    nlinear = c["layer_types"].count("linear_attention")
    nsparse = c["layer_types"].count("deepseek_sparse_attention")
    pool = int(c["index_kpool"])
    index_dim = int(c["index_head_dim"])
    recurrent = nlinear * (4 * heads * dim * dim + element_bytes * 3 * heads * dim * (kernel - 1))
    sparse = nsparse * element_bytes * (int(context) * int(c["kv_lora_rank"])
        + math.ceil(int(context) / pool) * index_dim + 2 * pool * index_dim)
    return recurrent + sparse


def prefix_bytes(config, context=2048, element_bytes=2):
    """One reusable KDA/current-indexer-tail checkpoint; no latent-prefix copy."""
    c = _text_config(config)
    heads, dim, kernel, _ = _linear_config(c)
    nlinear = c["layer_types"].count("linear_attention")
    nsparse = c["layer_types"].count("deepseek_sparse_attention")
    return (nlinear * (4 * heads * dim * dim + element_bytes * 3 * heads * dim * (kernel - 1))
            + nsparse * element_bytes * 2 * int(c["index_kpool"]) * int(c["index_head_dim"]))


def workspace_bytes(config, tokens, context=None, all_logits=False, expanded_rows=0, element_bytes=2):
    """Conservative live-tensor envelope, including allocator/library headroom.

    Selected K/V expansion overlaps at most two iterations. An optional
    call-local expansion charges its full rows and one selected-row gather.
    The per-token
    allowance covers FP32 KDA gates/recurrence inputs, mHC streams and dense
    projections. Returning every vocabulary row additionally charges both the
    BF16 head output and its FP32 result. This is admission accounting, not a
    measured CUDA peak; the shared store reserves the corresponding workspace.
    """
    c = _text_config(config)
    heads, dim, _, _ = _linear_config(c)
    hidden, hc = int(c["hidden_size"]), int(c["hc_mult"])
    attn_heads = int(c["num_attention_heads"])
    expanded_width = attn_heads * (int(c["qk_nope_head_dim"]) + int(c["v_head_dim"]))
    selected = min(int(context or c["max_position_embeddings"]), int(c["index_topk"]) + int(c["index_kpool"]) - 1)
    per_token = 48 * heads * dim + 16 * hc * hidden + 4 * expanded_width + 8 * hidden
    logits = (int(tokens) if all_logits else 1) * int(c["vocab_size"]) * (element_bytes + 4)
    attention = 2 * element_bytes * selected * expanded_width
    if expanded_rows:
        attention = element_bytes * expanded_width * (int(expanded_rows) + min(int(expanded_rows), selected))
    return 128 * 2**20 + attention + int(tokens) * per_token * max(1, element_bytes // 2) + logits


@dataclass(frozen=True)
class _GlmPrefix:
    owner: object
    generation: int
    serial: int
    position: int


def recurrent_kda(torch, query, key, value, log_decay, beta, state):
    """FP32 per-channel gated delta recurrence, [T,H,D], state [H,K,V]."""
    dtype = query.dtype
    q, k, v = query.float(), key.float(), value.float()
    q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q = q * (q.shape[-1] ** -0.5)
    output = torch.empty_like(v)
    for row in range(q.shape[0]):
        state.mul_(log_decay[row].float().exp().unsqueeze(-1))
        memory = (state * k[row].unsqueeze(-1)).sum(-2)
        delta = (v[row] - memory) * beta[row].float().unsqueeze(-1)
        state.add_(k[row].unsqueeze(-1) * delta.unsqueeze(-2))
        output[row] = (state * q[row].unsqueeze(-1)).sum(-2)
    return output.to(dtype)


class GlmFlashModel(CompiledDecodeMixin):
    """Single unpadded sequence; incremental, explicitly bounded text context."""

    def __init__(self, config, store, context=2048, max_chunk=512, workspace_limit=1024*2**20,
                 expanded_kv_limit=256*2**20, native_kda=True, latent_device="gpu"):
        self.config = _text_config(config)
        self.store, self.torch, self.device = store, store.torch, store.device
        self.context = int(context)
        self.max_chunk = int(max_chunk)
        self.workspace_limit = int(workspace_limit)
        self.expanded_kv_limit = int(expanded_kv_limit)
        self.native_kda = bool(native_kda)
        self.dsa_prefill_batch = True
        if latent_device not in ('gpu','ram'):
            raise ValueError('GLM latent_device must be gpu or ram')
        self.latent_device = latent_device
        self.latent_kernels = None
        if latent_device == 'ram':
            if self.device.type != 'cuda': raise ValueError('RAM latent KV requires CUDA')
            from mana_engine.adapters.glm.glm_latent import GlmLatentKernels
            self.latent_kernels = GlmLatentKernels(self.torch)
        self.last_hidden = None
        self.capture_hidden = False
        self.verify_state = None
        self.verify_graph_owner = None
        if self.max_chunk <= 0:
            raise ValueError("GLM max_chunk must be positive")
        if self.workspace_limit <= 0:
            raise ValueError("GLM workspace limit must be positive")
        if self.expanded_kv_limit < 0:
            raise ValueError("GLM expanded KV limit must be nonnegative")
        c = self.config
        self._validate()
        self.heads, self.dim, self.kernel, self.lower_bound = _linear_config(c)
        self.layers = list(c["layer_types"])
        self.eps = float(c.get("rms_norm_eps", 1e-5))
        self.hc = int(c["hc_mult"])
        self.pool_size = int(c["index_kpool"])
        self.index_dim = int(c["index_head_dim"])
        self.position = 0
        self.closed = False
        self.decode_graphs = False
        self.stateful_decode_graphs = False
        self._decode_graphs = {}
        self._prefix_owner, self._prefix_generation, self._prefix_serial = object(), 0, 0
        self._prefix_buffers = None
        self.states = {}
        # Match the checkpoint's embedding precision; tiny CPU fixtures may use FP32.
        self.dtype = store.tensor(f"{PREFIX}.embed_tokens.weight").dtype
        self.state_bytes = kv_bytes(c, self.context, self.torch.empty((), dtype=self.dtype).element_size())
        self._allocate_states()

    def _validate(self):
        c = self.config
        if self.context <= 0 or self.context > int(c["max_position_embeddings"]):
            raise ValueError("GLM context must be positive and within max_position_embeddings")
        if not c.get("mhc", True) or int(c.get("hc_mult", 0)) <= 0:
            raise ValueError("GLM-5.3-Flash requires mHC residual streams")
        if int(c.get("qk_rope_head_dim", 0)) != 0 or not c.get("mla_use_nope", True):
            raise ValueError("only GLM-5.3-Flash NoPE attention is supported")
        if c.get("q_lora_rank") is None or c.get("attention_bias", False):
            raise ValueError("GLM adapter requires low-rank queries and bias-free attention")
        if c.get("hidden_act", "silu") != "silu" or c.get("scoring_func", "sigmoid") != "sigmoid":
            raise ValueError("unsupported GLM activation or router scoring")
        if c.get("topk_method", "noaux_tc") != "noaux_tc":
            raise ValueError("unsupported GLM expert routing method")
        n = int(c["num_hidden_layers"])
        if len(c["layer_types"]) != n or len(c["mlp_layer_types"]) != n:
            raise ValueError("GLM layer layout does not match num_hidden_layers")
        if any(k not in ("linear_attention", "deepseek_sparse_attention") for k in c["layer_types"]):
            raise ValueError("unsupported GLM attention layer")
        if any(k not in ("dense", "sparse") for k in c["mlp_layer_types"]):
            raise ValueError("unsupported GLM MLP layer")
        if any(k != "full" for k in c.get("indexer_types", ["full"] * n)):
            raise ValueError("shared GLM indexers are not implemented")
        pool = int(c["index_kpool"])
        if pool < 1 or int(c["index_topk"]) < pool or int(c["index_topk"]) % pool:
            raise ValueError("GLM index_topk must be a positive multiple of index_kpool")
        if not c.get("index_kpool_compress", True) or not c.get("index_kpool_always_select_tail", True):
            raise ValueError("GLM adapter requires learned k-pool compression and visible tails")
        if int(c["hc_sinkhorn_iters"]) < 1:
            raise ValueError("GLM Sinkhorn iteration count must be positive")

    def _allocate_states(self):
        t, c = self.torch, self.config
        for layer, kind in enumerate(self.layers):
            if kind == "linear_attention":
                self.states[layer] = dict(
                    recurrent=t.zeros((self.heads, self.dim, self.dim), device=self.device, dtype=t.float32),
                    conv=t.zeros((3, self.heads * self.dim, self.kernel - 1), device=self.device, dtype=self.dtype))
            else:
                self.states[layer] = dict(
                    latent=t.empty((self.context, int(c["kv_lora_rank"])),
                        device='cpu' if self.latent_device == 'ram' else self.device,
                        pin_memory=self.latent_device == 'ram', dtype=self.dtype),
                    pooled=t.empty((math.ceil(self.context / self.pool_size), self.index_dim), device=self.device, dtype=self.dtype),
                    keys=t.empty((self.pool_size, self.index_dim), device=self.device, dtype=self.dtype),
                    gates=t.empty((self.pool_size, self.index_dim), device=self.device, dtype=self.dtype))

    def reset(self):
        self.release_native_epoch()
        self.position = 0
        self._prefix_generation += 1
        for layer, state in self.states.items():
            if self.layers[layer] == "linear_attention":
                state["recurrent"].zero_()
                state["conv"].zero_()
        # Old latent/pool bytes are unreachable until overwritten at this position.

    def close(self):
        if self.latent_device == 'ram' and not self.closed:
            # Mapped host allocations are read/written by custom CUDA kernels.
            self.torch.cuda.synchronize(self.device)
        self.close_compiled_decoder()
        for owner in self._decode_graphs.values():
            owner.close()
        self._decode_graphs.clear()
        self.states.clear()
        self._prefix_buffers = None
        self._prefix_generation += 1
        self.position = 0
        self.closed = True

    def save_prefix(self):
        """Save one boundary. New saves invalidate old opaque handles.

        The one allocated buffer is reused on replacement, avoiding an extra
        checkpoint while HFSession still owns the previous handle. Completed
        DSA pools and prefix latents remain immutable until reset; only the
        current incomplete pool's keys/gates need a separate copy.
        """
        self.check_native_idle()
        if self.closed or self.position <= 0:
            raise ValueError("GLM prefix requires a live, nonempty consumed prompt")
        self._prefix_serial += 1
        with self.torch.inference_mode():
            if self._prefix_buffers is None:
                buffers = {}
                for layer, kind in enumerate(self.layers):
                    names = ("recurrent", "conv") if kind == "linear_attention" else ("keys", "gates")
                    buffers[layer] = {name: self.states[layer][name].clone() for name in names}
                self._prefix_buffers = buffers
            else:
                for layer, values in self._prefix_buffers.items():
                    for name, value in values.items():
                        value.copy_(self.states[layer][name])
        return _GlmPrefix(self._prefix_owner, self._prefix_generation, self._prefix_serial, self.position)

    def restore_prefix(self, snapshot):
        self.check_native_idle()
        if (self.closed or not isinstance(snapshot, _GlmPrefix)
                or snapshot.owner is not self._prefix_owner or snapshot.generation != self._prefix_generation
                or snapshot.serial != self._prefix_serial or self._prefix_buffers is None
                or not 0 < snapshot.position <= self.position):
            raise ValueError("stale, foreign, or unavailable GLM prefix checkpoint")
        try:
            with self.torch.inference_mode():
                for layer, values in self._prefix_buffers.items():
                    for name, value in values.items():
                        self.states[layer][name].copy_(value)
            self.position = snapshot.position
        except BaseException:
            self.reset()
            raise

    def _norm(self, x, name):
        kernels = getattr(self.store, 'kernels', None)
        if (getattr(self.store, 'fused_decode_ops', False) and x.shape[0] == 1
                and x.is_cuda and x.dtype == self.torch.bfloat16
                and getattr(kernels, 'has_pointwise_norm', False)):
            return kernels.rms_norm(x, self.store.tensor(name), self.eps, scale_after_cast=True)
        value = x.float() * self.torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return value.to(x.dtype) * self.store.tensor(name)

    def _hc_pre(self, streams, prefix):
        t, c = self.torch, self.config
        flat = streams.flatten(-2).float()
        flat = flat * t.rsqrt(flat.square().mean(-1, keepdim=True) + self.eps)
        mix = t.nn.functional.linear(flat, self.store.tensor(prefix + "_fn").float())
        base = self.store.tensor(prefix + "_base").float()
        scale = self.store.tensor(prefix + "_scale").float()
        eps = float(c["hc_eps"])
        kernels = getattr(self.store, "kernels", None)
        if self.hc == 4 and mix.is_cuda and kernels is not None:
            pre, post, comb = kernels.sinkhorn(mix, scale, base, int(c["hc_sinkhorn_iters"]), eps)
        else:
            pre, post, comb = mix.split((self.hc, self.hc, self.hc * self.hc), dim=-1)
            pre = (pre * scale[0] + base[:self.hc]).sigmoid() + eps
            post = 2 * (post * scale[1] + base[self.hc:2 * self.hc]).sigmoid()
            comb = (comb * scale[2] + base[2 * self.hc:]).reshape(-1, self.hc, self.hc)
            comb = comb.softmax(-1) + eps
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
            for _ in range(int(c["hc_sinkhorn_iters"]) - 1):
                comb = comb / (comb.sum(-1, keepdim=True) + eps)
                comb = comb / (comb.sum(-2, keepdim=True) + eps)
        collapsed = (pre.unsqueeze(-1) * streams).sum(-2).to(streams.dtype)
        return collapsed, post.to(streams.dtype), comb.to(streams.dtype)

    def _hc_post(self, streams, value, post, comb, *, scratch=None):
        update = post.unsqueeze(-1) * value.unsqueeze(-2)
        carried = self.torch.matmul(comb.transpose(-1, -2), streams)
        return update + carried if scratch is None else scratch.residual(self.torch, update, carried)

    def _kda(self, x, layer, p):
        t, s = self.torch, self.states[layer]
        projections = []
        for index, role in enumerate(("q", "k", "v")):
            projected = self.store.linear(x, f"{p}.{role}_proj").transpose(0, 1)
            history = t.cat((s["conv"][index], projected), dim=-1)
            if self.kernel > 1:
                if self.verify_state is not None:
                    self.verify_state.buffers[layer]['conv'][index].copy_(history[:,1:self.kernel])
                s["conv"][index].copy_(history[:, -(self.kernel - 1):])
            convolved = t.nn.functional.conv1d(history.unsqueeze(0),
                self.store.tensor(f"{p}.{role}_conv1d.weight"), groups=projected.shape[0])
            projections.append(t.nn.functional.silu(convolved[0].transpose(0, 1)).reshape(-1, self.heads, self.dim))
        forget = self.store.linear(self.store.linear(x, p + ".f_a_proj"), p + ".f_b_proj")
        forget = (forget.float() + self.store.tensor(p + ".dt_bias").float()).reshape(-1, self.heads, self.dim)
        rate = self.store.tensor(p + ".A_log").float().exp().reshape(1, self.heads, 1)
        log_decay = (float(self.lower_bound) * (rate * forget).sigmoid() if self.lower_bound is not None
                     else -rate * t.nn.functional.softplus(forget))
        beta = self.store.linear(x, p + ".b_proj").sigmoid()
        kernels = getattr(self.store, "kernels", None)
        if (self.native_kda and x.is_cuda and self.dim in (2, 4, 8, 16, 32, 64, 128)
                and getattr(kernels, "has_kda", False)):
            if self.verify_state is not None:
                first=kernels.kda(*[v[:1] for v in projections],log_decay[:1],beta[:1],s['recurrent'])
                self.verify_state.save(layer,'recurrent',s['recurrent'])
                second=kernels.kda(*[v[1:] for v in projections],log_decay[1:],beta[1:],s['recurrent'])
                core=t.cat([first,second])
            else:
                core = kernels.kda(*projections, log_decay, beta, s["recurrent"])
        else:
            if self.verify_state is not None:
                first=recurrent_kda(t,*[v[:1] for v in projections],log_decay[:1],beta[:1],s['recurrent'])
                self.verify_state.save(layer,'recurrent',s['recurrent'])
                second=recurrent_kda(t,*[v[1:] for v in projections],log_decay[1:],beta[1:],s['recurrent'])
                core=t.cat([first,second])
            else:
                core = recurrent_kda(t, *projections, log_decay, beta, s["recurrent"])
        gate = self.store.linear(self.store.linear(x, p + ".g_a_proj"), p + ".g_b_proj").reshape_as(core)
        output = core.float() * t.rsqrt(core.float().square().mean(-1, keepdim=True) + self.eps)
        output = output * self.store.tensor(p + ".o_norm.weight").float() * gate.float().sigmoid()
        return self.store.linear(output.to(x.dtype).reshape(x.shape[0], -1), p + ".o_proj")

    def _latent_write(self, bank, values, position):
        if self.latent_device == 'ram': self.latent_kernels.store(bank, values.contiguous(), position)
        else: bank[position:position + len(values)].copy_(values)

    def _latent_read(self, bank, rows):
        return (self.latent_kernels.gather(bank, rows.contiguous()) if self.latent_device == 'ram'
                else bank.index_select(0, rows))

    def _index_rows(self, query, head_weights, state, seen):
        """Completed causally visible pools plus the incomplete visible tail."""
        t = self.torch
        complete = seen // self.pool_size
        count = min(int(self.config["index_topk"]) // self.pool_size, complete)
        if getattr(self.store, 'optimized_decode', False) and count == complete:
            # All pools plus the unfinished tail survive the sparse mask;
            # the original final sort therefore yields chronological rows.
            return t.arange(seen, device=self.device)
        if complete:
            scores = (query.float() @ state["pooled"][:complete].float().T) * (self.index_dim ** -0.5)
            scores = (scores.relu() * head_weights.float().unsqueeze(-1)).sum(0)
            selected = scores.topk(count, sorted=False).indices
            rows = (selected.unsqueeze(-1) * self.pool_size + t.arange(self.pool_size, device=self.device)).flatten()
        else:
            rows = t.empty(0, dtype=t.long, device=self.device)
        if seen % self.pool_size:
            rows = t.cat((rows, t.arange(complete * self.pool_size, seen, device=self.device)))
        # Sparse masks in the official eager path ultimately visit chronological keys.
        return rows.sort().values

    def _dsa(self, x, layer, p, all_logits=False):
        t, c, s = self.torch, self.config, self.states[layer]
        heads, qdim, vdim = int(c["num_attention_heads"]), int(c["qk_nope_head_dim"]), int(c["v_head_dim"])
        q_resid = self._norm(self.store.linear(x, p + ".q_a_proj"), p + ".q_a_layernorm.weight")
        query = self.store.linear(q_resid, p + ".q_b_proj").reshape(-1, heads, qdim)
        latent = self._norm(self.store.linear(x, p + ".kv_a_proj_with_mqa"), p + ".kv_a_layernorm.weight")
        self._latent_write(s["latent"], latent, self.position)
        ip = p + ".indexer"
        iq = self.store.linear(q_resid, ip + ".wq_b").reshape(-1, int(c["index_n_heads"]), self.index_dim)
        ik = self.store.linear(x, ip + ".wk")
        ik = t.nn.functional.layer_norm(ik, (self.index_dim,), self.store.tensor(ip + ".k_norm.weight"),
            self.store.tensor(ip + ".k_norm.bias"), eps=1e-6)
        gate = t.nn.functional.linear(x, self.store.tensor(ip + ".index_kpool_compress_gate"))
        head_weights = self.store.linear(x, ip + ".weights_proj").float() * (int(c["index_n_heads"]) ** -0.5)
        ape = self.store.tensor(ip + ".index_kpool_compress_ape").float()
        result = []
        # Reuse this layer call's expanded prefix when it fits both its own
        # ceiling and the declared workspace. Current-chunk future rows are
        # projected too, but _index_rows never permits attending to them.
        # There is no persistent expanded KV allocation across calls/layers.
        end = self.position + x.shape[0]
        expanded_bytes = end * heads * (qdim + vdim) * x.element_size()
        local_expanded = None
        if (x.shape[0] > 1 and expanded_bytes <= self.expanded_kv_limit
                and workspace_bytes(c, x.shape[0], self.context, all_logits,
                    expanded_rows=end, element_bytes=x.element_size()) <= self.workspace_limit):
            local_expanded = self.store.linear(self._latent_read(s["latent"], t.arange(end,device=self.device)), p + ".kv_b_proj").reshape(end, heads, qdim + vdim)
        reuse_prefill = self.dsa_prefill_batch and x.shape[0] > 1
        if reuse_prefill and local_expanded is None:
            # Union construction is worthwhile only for strongly correlated
            # queries. Reject weak-overlap blocks before changing pool state.
            probes=iq[:min(4,len(iq))].float().flatten(1)
            similarity=t.nn.functional.cosine_similarity(probes[1:],probes[:1],dim=-1)
            reuse_prefill=bool((similarity>.99).all())
        if reuse_prefill:
            from mana_engine.adapters.glm.glm_dsa import prefill_attention
            output = prefill_attention(self, s, query, iq, ik, gate, head_weights,
                                       ape, p, local_expanded)
            return self.store.linear(output.reshape(x.shape[0], -1), p + ".o_proj")
        # Larger contexts and decode expand only selected latent rows, keeping
        # their bounded workspace and the reference's BF16 K/V rounding.
        for offset in range(x.shape[0]):
            pos = self.position + offset
            slot = pos % self.pool_size
            s["keys"][slot].copy_(ik[offset])
            s["gates"][slot].copy_(gate[offset])
            if slot == self.pool_size - 1:
                probs = (s["gates"].float() + ape).softmax(0).to(x.dtype)
                s["pooled"][pos // self.pool_size].copy_((probs * s["keys"]).sum(0))
            if self.verify_state is not None and offset==0:
                for name in ('keys','gates'):self.verify_state.save(layer,name,s[name])
            rows = self._index_rows(iq[offset], head_weights[offset], s, pos + 1)
            expanded = (local_expanded.index_select(0, rows) if local_expanded is not None
                else self.store.linear(self._latent_read(s["latent"], rows), p + ".kv_b_proj").reshape(-1, heads, qdim + vdim))
            key, value = expanded.split((qdim, vdim), dim=-1)
            scores = t.einsum("hd,shd->hs", query[offset], key) * (qdim ** -0.5)
            weights = scores.float().softmax(-1).to(x.dtype)
            result.append(t.einsum("hs,shd->hd", weights, value).reshape(-1))
            # In the reuse path, at most one selected-row gather may overlap
            # the full expansion; do not keep the previous query's views alive.
            del expanded, key, value, scores, weights
        return self.store.linear(t.stack(result), p + ".o_proj")

    def _mlp(self, x, prefix, weights=None):
        limit = float(self.config["swiglu_limit"])
        gate = self.store.linear(x, prefix + "gate_proj", weights=weights).clamp(max=limit)
        up = self.store.linear(x, prefix + "up_proj", weights=weights).clamp(min=-limit, max=limit)
        return self.store.linear(self.torch.nn.functional.silu(gate) * up, prefix + "down_proj", weights=weights)

    def _router(self, x, p):
        t, c = self.torch, self.config
        logits = t.nn.functional.linear(x.float(), self.store.tensor(p + ".gate.weight").float())
        scores = logits.sigmoid()
        choice = scores + self.store.tensor(p + ".gate.e_score_correction_bias").float()
        groups = int(c.get("n_group", 1))
        if groups != 1 or not getattr(self.store, 'optimized_decode', False):
            grouped = choice.reshape(x.shape[0], groups, -1)
            group_scores = grouped.topk(min(2, grouped.shape[-1]), dim=-1).values.sum(-1)
            selected_groups = group_scores.topk(int(c.get("topk_group", 1)), sorted=False).indices
            mask = t.zeros_like(group_scores, dtype=t.bool).scatter_(1, selected_groups, True)
            choice = choice.masked_fill(~mask.unsqueeze(-1).expand_as(grouped).reshape_as(choice), -float("inf"))
        indices = choice.topk(int(c["num_experts_per_tok"]), sorted=False).indices
        weights = scores.gather(1, indices)
        if c.get("norm_topk_prob", True):
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        weights = weights * float(c["routed_scaling_factor"])
        return indices, weights

    def _moe(self, x, layer, p, routed=None):
        if (getattr(self,'verify_state',None) is not None and x.is_cuda
                and x.shape[0]==2 and hasattr(self.store,'get_cpu_executor')):
            from mana_engine.adapters.glm.glm_verify import cpu_batch_moe
            return cpu_batch_moe(self,x,layer,p,routed)
        t, c = self.torch, self.config
        indices, weights = self._router(x, p) if routed is None else routed
        result = t.zeros_like(x)
        routes = (self.store.route_to_host(indices, x)
                  if (x.shape[0] == 1 and x.dtype == t.bfloat16
                      and getattr(self.store, 'expert_backend', 'serial') == 'hybrid'
                      and callable(getattr(self.store, 'route_to_host', None))
                      and getattr(getattr(self.store, 'kernels', None), 'has_grouped', False))
                  else indices.cpu().tolist())
        kernels = getattr(self.store, 'kernels', None)
        backend = getattr(self.store, 'expert_backend', 'serial')
        hybrid = (backend == 'hybrid' and x.dtype == t.bfloat16
                  and callable(getattr(self.store, 'hybrid_expert_outputs', None)))
        if (x.shape[0] == 1 and (backend == 'grouped' or hybrid)
                and callable(getattr(kernels, 'grouped_linear', None))
                and getattr(kernels, 'has_grouped', True)
                and callable(getattr(self.store, 'experts', None))
                and (hybrid or getattr(getattr(self.store, 'gpu', None), 'slots', 0) >= indices.shape[1])):
            ordered = sorted(enumerate(routes[0]), key=lambda entry: entry[1])
            limit = float(c['swiglu_limit'])
            def gpu_compute(payloads):
                if (getattr(self.store, 'fused_expert_projection', False)
                        and getattr(kernels, 'has_grouped_gated', False)):
                    activated = kernels.grouped_gated_activation(x, payloads,
                        architecture='glm5_next', limit=limit)
                    return kernels.grouped_linear(activated, payloads, 'down_proj')
                gate = kernels.grouped_linear(x, payloads, 'gate_proj')
                up = kernels.grouped_linear(x, payloads, 'up_proj')
                if (getattr(self.store, 'fused_expert_activation', False)
                        and getattr(kernels, 'has_expert_activation', False)):
                    activated = kernels.expert_activation(gate, up, architecture='glm5_next', limit=limit)
                else:
                    activated = t.nn.functional.silu(gate.clamp(max=limit))*up.clamp(min=-limit, max=limit)
                return kernels.grouped_linear(activated, payloads, 'down_proj')
            def reduce(projected):
                nonlocal result
                if (getattr(kernels, 'has_ordered_sum', False)
                        and callable(getattr(kernels, 'ordered_weighted_sum', None))
                        and projected.dtype == t.bfloat16 and x.dtype == t.bfloat16):
                    result = kernels.ordered_weighted_sum(projected, weights,
                        [slot for slot, _ in ordered], mode='bf16_step')
                # Preserve each weighted BF16 cast and ordered BF16 addition;
                # this adapter's reference is not a final FP32 reduction.
                else:
                    for row, (slot, _) in enumerate(ordered):
                        result.add_((projected[row:row+1]*weights[0, slot:slot+1]).to(x.dtype))
            expert_ids = [expert for _, expert in ordered]
            shared = None
            if hybrid:
                if getattr(self.store, 'overlap_shared_expert', False):
                    def compute_shared():
                        nonlocal shared
                        shared = self._mlp(x, p + '.shared_experts.')
                    reduce(self.store.hybrid_expert_outputs(x, layer, expert_ids, gpu_compute,
                        limit, overlap_work=compute_shared))
                else:
                    reduce(self.store.hybrid_expert_outputs(x, layer, expert_ids, gpu_compute, limit))
            else:
                with self.store.experts(layer, expert_ids) as payloads:
                    reduce(gpu_compute(payloads))
            return result + (self._mlp(x, p + '.shared_experts.') if shared is None else shared)
        # One device-to-host route transfer per layer. torch.where/nonzero per
        # expert would synchronize CUDA hundreds of times during large prefill.
        # Preserve the official expert-major, then row-major accumulation order.
        uses = {}
        for row, experts in enumerate(routes):
            for slot, expert in enumerate(experts):
                uses.setdefault(expert, []).append((row, slot))
        from mana_engine.core.prefill_loan import routed_inputs
        with routed_inputs(self.store, layer, x, max(map(len, uses.values()))) as gather:
            for expert in sorted(uses):
                positions = uses[expert]
                rows = t.tensor([row for row, _ in positions], device=self.device, dtype=t.long)
                slots = t.tensor([slot for _, slot in positions], device=self.device, dtype=t.long)
                with self.store.expert(layer, expert) as payload:
                    value = self._mlp(gather(rows), "", payload)
                value = (value * weights[rows, slots, None]).to(x.dtype)
                result.index_add_(0, rows, value)
        return result + self._mlp(x, p + ".shared_experts.")

    def decode_graph_stats(self):
        variants = {str(key): value.profile() for key, value in self._decode_graphs.items()}
        return dict(capture_count=sum(p['captures'] for p in variants.values()),
                    replay_count=sum(p['replays'] for p in variants.values()),
                    capture_seconds=sum(p['capture_seconds'] for p in variants.values()),
                    allocated_increment_bytes=sum(p['allocated_increment_bytes'] for p in variants.values()),
                    variants=variants)

    def forward(self, ids, all_logits=False):
        self.check_native_idle()
        if getattr(self,'prefill_window',0) and len(ids)>getattr(self,'prefill_micro',128):
            from mana_engine.core.prefill_reuse import forward_window
            return forward_window(self,ids,2,all_logits)
        t = self.torch
        if self.closed:
            raise RuntimeError("GLM model is closed")
        with t.inference_mode():
            ids = t.as_tensor(ids, device=self.device)
            if ids.ndim != 1 or ids.numel() == 0:
                raise ValueError("GLM forward requires a nonempty one-dimensional token sequence")
            if ids.dtype not in (t.int8, t.int16, t.int32, t.int64, t.uint8):
                raise ValueError("GLM token ids must be integers")
            ids = ids.long()
            if ids.numel() > self.max_chunk:
                raise ValueError(f"GLM forward chunk exceeds bounded workspace limit {self.max_chunk}")
            required = workspace_bytes(self.config, ids.numel(), self.context, all_logits,
                                       element_bytes=t.empty((), dtype=self.dtype).element_size())
            if required > self.workspace_limit:
                raise ValueError(f"GLM forward needs {required} workspace bytes; limit is {self.workspace_limit}")
            if self.position + ids.numel() > self.context:
                raise ValueError(f"GLM context exceeded: {self.position} + {ids.numel()} > {self.context}")
            if bool(((ids < 0) | (ids >= int(self.config["vocab_size"]))).any()):
                raise ValueError("GLM token id is outside the vocabulary")
            if self.verify_state is not None and ids.numel()!=2:
                raise ValueError('GLM verification checkpoint requires exactly two rows')
            if self.native_decoder and ids.numel()==1:
                try:
                    return self.forward_compiled(int(ids.item()),all_logits)
                except BaseException:
                    self.reset()
                    raise
            x = t.nn.functional.embedding(ids, self.store.tensor(f"{PREFIX}.embed_tokens.weight"))
            streams = x.unsqueeze(1).expand(-1, self.hc, -1).contiguous()
            graph = None
            if self.decode_graphs and (ids.numel() == 1 or self.verify_state is not None):
                if self.device.type != 'cuda':
                    raise RuntimeError('GLM decode graphs require CUDA')
                from mana_engine.backends.shared.hf_glm_decode_graph import GlmDecodeGraphs, graph_policy
                variant = graph_policy(self)+(int(ids.numel()),id(self.verify_state) if self.verify_state is not None else 0)
                if variant not in self._decode_graphs:
                    self._decode_graphs[variant] = GlmDecodeGraphs(self,rows=int(ids.numel()))
                graph = self._decode_graphs[variant]
                if self.verify_state is not None:self.verify_graph_owner=graph
            try:
                for layer, kind in enumerate(self.layers):
                    p = f"{PREFIX}.layers.{layer}"
                    if graph is None:
                        value, post, comb = self._hc_pre(streams, p + ".hc_attn")
                        value = self._norm(value, p + ".input_layernorm.weight")
                    else:
                        value, post, comb = graph.pre_attention(layer, streams)
                    value = (graph.kda(layer, value, p + ".self_attn")
                             if graph is not None and self.stateful_decode_graphs and kind == "linear_attention"
                             else self._kda(value, layer, p + ".self_attn") if kind == "linear_attention"
                             else self._dsa(value, layer, p + ".self_attn", all_logits=all_logits))
                    routed = None
                    if graph is None:
                        streams = self._hc_post(streams, value, post, comb)
                        value, post, comb = self._hc_pre(streams, p + ".hc_ffn")
                        value = self._norm(value, p + ".post_attention_layernorm.weight")
                    else:
                        outputs = graph.post_attention(layer, streams, value, post, comb)
                        streams, value, post, comb = outputs[:4]
                        if len(outputs) == 6:
                            routed = outputs[4:]
                    value = (self._moe(value, layer, p + ".mlp", routed=routed)
                             if self.config["mlp_layer_types"][layer] == "sparse"
                             else graph.mlp(layer,value,p+'.mlp.') if graph is not None and self.verify_state is not None
                             else self._mlp(value, p + ".mlp."))
                    streams = (self._hc_post(streams, value, post, comb) if graph is None
                               else graph.post_ffn(layer, streams, value, post, comb))
                x = self._norm(streams.mean(1), f"{PREFIX}.norm.weight")
                self.last_hidden = x if self.capture_hidden else x[-1:]
                logits = self.store.linear(x if all_logits else x[-1:], "lm_head").float()
            except Exception:
                # A partially advanced recurrence cannot be resumed safely.
                self.reset()
                raise
            self.position += ids.numel()
            return logits if all_logits else logits[0]
