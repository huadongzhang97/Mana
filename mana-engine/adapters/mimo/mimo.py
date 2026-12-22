"""Native text execution for the original MiMo V2.6 Flash checkpoint.

The equations follow Xiaomi's ``modeling_mimo_v2.py`` (Apache-2.0).
The fused-QKV checkpoint layout is TP=4 interleaved, as documented by
SGLang's ``load_mimo_v2_qkv_proj_weight`` and deferred-scale resolver:
https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/mimo_v2.py
The checkpoint's standalone HF forward incorrectly assumes contiguous Q/K/V.
We decode each original FP8 shard before reordering; no requantization is used.
"""
from dataclasses import dataclass
from mana_engine.backends.shared.compiled_decoder import CompiledDecodeMixin


@dataclass(frozen=True)
class MiMoPrefix:
    """One model-owned checkpoint; full-attention KV is retained in place."""
    owner: object
    version: int
    position: int
    keys: tuple
    values: tuple


def _attention_geometry(config, layer):
    swa = config['hybrid_layer_pattern'][layer] == 1
    prefix = 'swa_' if swa else ''
    heads = config.get(prefix+'num_attention_heads', config['num_attention_heads'])
    kv_heads = config.get(prefix+'num_key_value_heads', config['num_key_value_heads'])
    head_dim = config.get(prefix+'head_dim', config.get('head_dim', config['hidden_size']//heads))
    value_dim = config.get(prefix+'v_head_dim', config.get('v_head_dim', head_dim))
    return swa, heads, kv_heads, head_dim, value_dim


def dequant_qkv(config, layer, weight, scales, dequant):
    """Expand independent TP4 scale grids, then put Q/K/V in logical order.

    Full-attention shard rows=3392, scale rows=27: the final 64 padded matrix
    rows MUST NOT shift the next shard. SWA has aligned 3712-row shards but
    still requires the same QKV permutation. ``dequant`` returns dense BF16.
    """
    import torch
    _, heads, kv_heads, dim, vdim = _attention_geometry(config, layer)
    tp = 4
    if heads % tp or kv_heads % tp:
        raise ValueError('MiMo fused checkpoint requires TP4-divisible Q/KV heads')
    sizes = (heads//tp*dim, kv_heads//tp*dim, kv_heads//tp*vdim)
    rows, cols = sum(sizes), config['hidden_size']
    expected_w, expected_s = (tp*rows, cols), (tp*((rows+127)//128), (cols+127)//128)
    if tuple(weight.shape) != expected_w or tuple(scales.shape) != expected_s:
        raise ValueError('unexpected MiMo TP4 QKV weight/scale geometry: %s / %s' %
                         (tuple(weight.shape), tuple(scales.shape)))
    parts = [dequant(w, s).split(sizes, dim=0)
             for w, s in zip(weight.chunk(tp, dim=0), scales.chunk(tp, dim=0))]
    return torch.cat([p[i] for i in range(3) for p in parts], dim=0)


def decode_qkv(store, name, weight, scales):
    """HFWeights.tensor hook for the original TP4-interleaved checkpoint."""
    pieces = name.split('.')
    if len(pieces) != 6 or pieces[:2] != ['model', 'layers'] or pieces[3:] != ['self_attn', 'qkv_proj', 'weight']:
        raise ValueError('unexpected MiMo fused QKV tensor name: '+name)
    return dequant_qkv(store.config, int(pieces[2]), weight, scales, store.dequant_fp8)


def required_dense_names(config):
    """Names reserved by HFWeights; dependent FP8 scales are transient reads."""
    names = ['model.embed_tokens.weight', 'model.norm.weight']
    if not config.get('tie_word_embeddings', False):
        names.append('lm_head.weight')
    for layer in range(config['num_hidden_layers']):
        base = 'model.layers.%d.' % layer
        names.extend(base+n for n in ('input_layernorm.weight', 'post_attention_layernorm.weight'))
        fused = config.get('attention_projection_layout', 'split') == 'fused_qkv'
        projections = ('qkv_proj',) if fused else ('q_proj', 'k_proj', 'v_proj')
        for projection in projections:
            names.append(base+'self_attn.'+projection+'.weight')
            if config.get('attention_bias', False):
                names.append(base+'self_attn.'+projection+'.bias')
        names.append(base+'self_attn.o_proj.weight')
        swa = config['hybrid_layer_pattern'][layer] == 1
        if config.get('add_swa_attention_sink_bias' if swa else 'add_full_attention_sink_bias', False):
            names.append(base+'self_attn.attention_sink_bias')
        if config.get('n_routed_experts') and config['moe_layer_freq'][layer]:
            names.extend(base+'mlp.gate.'+n for n in ('weight', 'e_score_correction_bias'))
        else:
            names.extend(base+'mlp.'+n+'.weight' for n in ('gate_proj', 'up_proj', 'down_proj'))
    return names


def kv_bytes(config, context=2048):
    """Persistent BF16 capacity, excluding transient attention workspaces."""
    size = 0
    for layer in range(config['num_hidden_layers']):
        swa, _, heads, dim, vdim = _attention_geometry(config, layer)
        slots = min(context, config['sliding_window']-1) if swa else context
        size += slots*heads*(dim+vdim)*2
    return size


def prefix_bytes(config, context=2048):
    """Additional persistent BF16 bytes for one SWA prefix checkpoint."""
    size = 0
    for layer in range(config['num_hidden_layers']):
        swa, _, heads, dim, vdim = _attention_geometry(config, layer)
        if swa:
            size += min(context, config['sliding_window']-1)*heads*(dim+vdim)*2
    return size


def attention_efficient(query, keys, values, sinks, query_position, key_position, window, torch,
                        optimized_decode=False):
    """CUTLASS attention with optional zero-value sink correction.

    Inputs are [heads, positions, dimension]; QK and value dimensions can differ.
    GQA uses zero head strides without copying KV. Fused accumulation has
    different rounding from the original eager BF16 score/probability path.
    """
    heads, count, dim = query.shape
    kv_heads, key_count, _ = keys.shape
    if (heads % kv_heads or keys.shape[-1] != dim or values.shape[:2] != keys.shape[:2]
            or not count or not key_count):
        raise ValueError('invalid MiMo grouped attention geometry')
    groups, value_dim = heads//kv_heads, values.shape[-1]
    key = keys[:, None].expand(-1, groups, -1, -1)
    value = values[:, None].expand(-1, groups, -1, -1)
    sink = None if sinks is None else sinks.reshape(kv_heads, groups, 1).float()
    # Bound the shared 2D bias to 64 MiB plus 32 MiB visibility mask. The expanded
    # per-head bias and GQA inputs remain views with zero broadcast strides.
    tile = max(1, (64*2**20)//(key_count*query.element_size()))
    all_visible = (optimized_decode and count == 1
                   and key_position+key_count <= query_position+1
                   and (not window or key_position > query_position-window))
    key_ids = None if all_visible else torch.arange(key_position, key_position+key_count, device=query.device)
    aligned = (key_count+7)//8*8
    output = []
    for start in range(0, count, tile):
        stop = min(start+tile, count)
        rows = stop-start
        q = query[:, start:stop].reshape(kv_heads, groups, rows, dim)
        bias = None
        if not all_visible:
            query_ids = torch.arange(query_position+start, query_position+stop, device=query.device)
            visible = key_ids[None, :] <= query_ids[:, None]
            if window:
                visible &= key_ids[None, :] > query_ids[:, None]-window
            backing = torch.zeros((rows, aligned), device=query.device, dtype=query.dtype)
            bias = backing[:, :key_count].masked_fill_(~visible, -float('inf'))
            bias = bias[None, None].expand(kv_heads, groups, -1, -1)
        result, lse, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
            q, key, value, bias, sink is not None, 0., False, scale=dim**-0.5)
        if sink is not None:
            retain = torch.sigmoid(lse[..., :rows]-sink)
            result = (result.float()*retain[..., None]).to(query.dtype)
        output.append(result.permute(2, 0, 1, 3).reshape(rows, heads*value_dim))
    return output[0] if optimized_decode and count == 1 else torch.cat(output, dim=0)


class MiMoModel(CompiledDecodeMixin):
    """One text sequence; bounded full KV and sliding-window KV residence."""

    required_dense_names = staticmethod(required_dense_names)

    def __init__(self, config, store, context=2048, attention_backend='eager'):
        self.config, self.store = config, store
        self.torch, self.device = store.torch, store.device
        self.context = int(context)
        if attention_backend not in ('auto', 'eager', 'efficient'):
            raise ValueError('MiMo attention backend must be auto, eager or efficient')
        if attention_backend == 'efficient' and self.device.type != 'cuda':
            raise ValueError('efficient MiMo attention requires CUDA')
        self.requested_attention_backend = attention_backend
        self.attention_backend = ('efficient' if self.device.type == 'cuda' else 'eager') if attention_backend == 'auto' else attention_backend
        self.attention_fallback_reason = None
        if not 0 < self.context <= config['max_position_embeddings']:
            raise ValueError('context exceeds MiMo model capacity')
        if config.get('hidden_act', 'silu') != 'silu':
            raise ValueError('MiMo requires SiLU activation')
        if config.get('scoring_func', 'sigmoid') != 'sigmoid' or config.get('topk_method', 'noaux_tc') != 'noaux_tc':
            raise ValueError('unsupported MiMo routing variant')
        rope = config.get('rope_scaling') or {}
        if rope.get('rope_type', rope.get('type', 'default')) != 'default':
            raise ValueError('MiMo adapter supports default partial RoPE only')
        self.position = 0
        self.attention_query_tile = 32
        self._prefix_owner, self._prefix_version = object(), 0
        self._prefix_keys = [None]*config['num_hidden_layers']
        self._prefix_values = [None]*config['num_hidden_layers']
        self.keys, self.values = [None]*config['num_hidden_layers'], [None]*config['num_hidden_layers']
        self._inv_freq = {}
        torch = self.torch
        for layer in range(config['num_hidden_layers']):
            swa, heads, kv_heads, dim, vdim = _attention_geometry(config, layer)
            if heads % kv_heads:
                raise ValueError('Q heads must be a multiple of KV heads')
            rotary = int(dim*config.get('partial_rotary_factor', 1.0))
            if rotary % 2 or not 0 < rotary <= dim:
                raise ValueError('partial rotary width must be positive, even, and within head width')
            if swa not in self._inv_freq:
                base = config.get('swa_rope_theta', config['rope_theta']) if swa else config['rope_theta']
                self._inv_freq[swa] = 1.0/(base**(torch.arange(0, rotary, 2, device=self.device).float()/rotary))
        self.last_hidden = None

        self.decode_graphs = False
        self._decode_graphs = {}

    def decode_graph_stats(self):
        variants = {str(key): value.profile() for key, value in self._decode_graphs.items()}
        return dict(capture_count=sum(p['captures'] for p in variants.values()),
                    replay_count=sum(p['replays'] for p in variants.values()),
                    capture_seconds=sum(p['capture_seconds'] for p in variants.values()),
                    allocated_increment_bytes=sum(p['allocated_increment_bytes'] for p in variants.values()),
                    variants=variants)

    def kv_bytes(self, context=None):
        return kv_bytes(self.config, self.context if context is None else context)

    def prefix_bytes(self, context=None):
        return prefix_bytes(self.config, self.context if context is None else context)

    def save_prefix(self):
        """Keep one recoverable prefix without duplicating full-attention KV.

        Subsequent appends write full KV only after ``position``. SWA history
        would otherwise be overwritten, so its small live windows are copied.
        A new checkpoint invalidates older snapshots from this model.
        """
        self.check_native_idle()
        keys, values = [], []
        # Invalidate the prior snapshot before overwriting its pool, even if a
        # later allocation/copy fails. One fixed pool avoids double residence
        # when replacing a checkpoint after a follow-up prompt.
        self._prefix_version += 1
        with self.torch.inference_mode():
            for layer, swa in enumerate(self.config['hybrid_layer_pattern']):
                if swa == 1 and self.keys[layer] is not None:
                    if self._prefix_keys[layer] is None or self._prefix_values[layer] is None:
                        capacity = min(self.context, self.config['sliding_window']-1)
                        for live, pool in ((self.keys, self._prefix_keys), (self.values, self._prefix_values)):
                            source = live[layer]
                            if pool[layer] is None:
                                pool[layer] = self.torch.empty((source.shape[0], capacity, source.shape[2]),
                                                              device=source.device, dtype=source.dtype)
                    length = self.keys[layer].shape[1]
                    key = self._prefix_keys[layer][:, :length]
                    value = self._prefix_values[layer][:, :length]
                    key.copy_(self.keys[layer])
                    value.copy_(self.values[layer])
                    keys.append(key)
                    values.append(value)
                else:
                    keys.append(None)
                    values.append(None)
        return MiMoPrefix(self._prefix_owner, self._prefix_version, self.position, tuple(keys), tuple(values))

    def restore_prefix(self, snapshot):
        """Restore the current checkpoint; this is not arbitrary KV rewind."""
        self.check_native_idle()
        if (not isinstance(snapshot, MiMoPrefix) or snapshot.owner is not self._prefix_owner
                or snapshot.version != self._prefix_version
                or not 0 <= snapshot.position <= self.position):
            raise ValueError('stale, foreign, or unavailable MiMo prefix checkpoint')
        # The current window is at least as long as this earlier checkpoint.
        # Reuse those live buffers, keeping checkpoint pool tensors untouched.
        try:
            with self.torch.inference_mode():
                for layer, swa in enumerate(self.config['hybrid_layer_pattern']):
                    if swa == 1:
                        for live, saved in ((self.keys, snapshot.keys), (self.values, snapshot.values)):
                            if saved[layer] is None:
                                live[layer] = None
                            else:
                                length = saved[layer].shape[1]
                                if live[layer] is None or live[layer].shape[1] < length:
                                    raise ValueError('MiMo live SWA window cannot restore this checkpoint')
                                live[layer] = live[layer][:, :length]
                                live[layer].copy_(saved[layer])
            self.position = snapshot.position
            self.last_hidden = None
        except BaseException:
            self.reset()
            raise

    def reset(self):
        self.release_native_epoch()
        self.position = 0
        self._prefix_version += 1
        self.last_hidden = None
        for layer in range(self.config['num_hidden_layers']):
            # Full buffers can be reused; SWA buffers contain only live history.
            if self.config['hybrid_layer_pattern'][layer] == 1:
                self.keys[layer] = self.values[layer] = None

    def close(self):
        self.close_compiled_decoder()
        for graph in self._decode_graphs.values():
            graph.close()
        self._decode_graphs.clear()
        self.keys = [None]*self.config['num_hidden_layers']
        self.values = [None]*self.config['num_hidden_layers']
        self.last_hidden = None
        self.position = 0
        self._prefix_version += 1
        self._prefix_keys = [None]*self.config['num_hidden_layers']
        self._prefix_values = [None]*self.config['num_hidden_layers']

    def _norm(self, x, weight):
        kernels = getattr(self.store, 'kernels', None)
        if (getattr(self.store, 'fused_decode_ops', False) and x.shape[0] == 1
                and x.is_cuda and x.dtype == self.torch.bfloat16
                and getattr(kernels, 'has_pointwise_norm', False)):
            return kernels.rms_norm(x, weight, self.config['layernorm_epsilon'], scale_after_cast=True)
        normalized = x.float()*self.torch.rsqrt(x.float().square().mean(-1, keepdim=True)+self.config['layernorm_epsilon'])
        return normalized.to(x.dtype)*weight

    def _rope_phase(self, positions, swa, dtype):
        torch = self.torch
        freq = positions.float().unsqueeze(-1)*self._inv_freq[swa].unsqueeze(0)
        phase = torch.cat((freq, freq), dim=-1)
        return phase.cos().to(dtype).unsqueeze(0), phase.sin().to(dtype).unsqueeze(0)

    def _rope(self, x, positions, swa, phase=None):
        torch = self.torch
        cos, sin = self._rope_phase(positions, swa, x.dtype) if phase is None else phase
        kernels = getattr(self.store, 'kernels', None)
        if (getattr(self.store, 'fused_decode_ops', False) and x.shape[1] == 1
                and x.is_cuda and x.dtype == torch.bfloat16
                and getattr(kernels, 'has_rotary', False)):
            return kernels.rotary(x, cos, sin, architecture='mimo_v2')
        width = cos.shape[-1]
        rotated = torch.cat((-x[..., width//2:width], x[..., :width//2]), dim=-1)
        return torch.cat((x[..., :width]*cos+rotated*sin, x[..., width:]), dim=-1)

    def _attention(self, x, layer, positions, rope_phases=None, projected_qkv=None, project_output=True):
        torch, cfg = self.torch, self.config
        swa, heads, kv_heads, dim, vdim = _attention_geometry(cfg, layer)
        prefix = 'model.layers.%d.self_attn.' % layer
        if projected_qkv is not None:
            if x.shape[0] != 1 or len(projected_qkv) != 3:
                raise ValueError('precomputed MiMo QKV requires a single decode token')
            q, k, v = projected_qkv
        else:
            sizes = (heads*dim, kv_heads*dim, kv_heads*vdim)
            if cfg.get('attention_projection_layout', 'split') == 'fused_qkv':
                q, k, v = self.store.linear(x, prefix+'qkv_proj').split(sizes, dim=-1)
            else:
                q, k, v = [self.store.linear(x, prefix+name+'_proj') for name in ('q', 'k', 'v')]
            if hasattr(self,'normalize_qk'):q,k=self.normalize_qk(q,k,layer)
            q = q.reshape(-1, heads, dim).transpose(0, 1)
            k = k.reshape(-1, kv_heads, dim).transpose(0, 1)
            v = v.reshape(-1, kv_heads, vdim).transpose(0, 1)
            if cfg.get('attention_value_scale') is not None:
                v = v*cfg['attention_value_scale']
            phase = None if rope_phases is None else rope_phases[swa]
            q, k = self._rope(q, positions, swa, phase), self._rope(k, positions, swa, phase)
        stop = self.position+x.shape[0]
        if swa:
            if self.keys[layer] is not None:
                k = torch.cat((self.keys[layer], k), dim=1)
                v = torch.cat((self.values[layer], v), dim=1)
            key_start = stop-k.shape[1]
            keep = min(stop, cfg['sliding_window']-1)
            # clone prevents a short view retaining a large prefill allocation.
            self.keys[layer] = k[:, -keep:].clone() if keep else None
            self.values[layer] = v[:, -keep:].clone() if keep else None
        else:
            if self.keys[layer] is None:
                self.keys[layer] = torch.empty((kv_heads, self.context, dim), device=self.device, dtype=k.dtype)
                self.values[layer] = torch.empty((kv_heads, self.context, vdim), device=self.device, dtype=v.dtype)
            self.keys[layer][:, self.position:stop].copy_(k)
            self.values[layer][:, self.position:stop].copy_(v)
            k, v = self.keys[layer][:, :stop], self.values[layer][:, :stop]
            key_start = 0
        # Keep KV grouped: repeating full history to all 64 query heads would
        # allocate 5 GiB at 128K. Einsum contracts KV heads independently and
        # combines query-group/token dimensions, without replicating history.
        optimized_decode = getattr(self.store, 'optimized_decode', False)
        key_positions = (None if optimized_decode and self.attention_backend == 'efficient'
                         else torch.arange(key_start, stop, device=self.device))
        sink_name = 'add_swa_attention_sink_bias' if swa else 'add_full_attention_sink_bias'
        sink = cfg.get(sink_name, False)
        bias = self.store.tensor(prefix+'attention_sink_bias').reshape(heads, 1, 1) if sink else None
        if self.attention_backend == 'efficient':
            try:
                out = attention_efficient(q, k, v, bias, self.position, key_start,
                                          cfg['sliding_window'] if swa else 0, torch,
                                          optimized_decode=optimized_decode)
            except (RuntimeError, NotImplementedError) as exc:
                unavailable = any(reason in str(exc).lower() for reason in (
                    'no kernel found', 'no available kernel', 'not compiled',
                    'no viable backend', 'could not run', 'not implemented',
                    'unsupported head', 'does not support'))
                if self.requested_attention_backend != 'auto' or not unavailable:
                    raise
                self.attention_backend = 'eager'
                self.attention_fallback_reason = str(exc)
            else:
                return self.store.linear(out, prefix+'o_proj') if project_output else out
        # <=128 MiB BF16 scores; FP32 softmax temporaries remain within the
        # shared runtime's 1 GiB workspace even for long full-attention history.
        if key_positions is None:
            key_positions = torch.arange(key_start, stop, device=self.device)
        tile = max(1, min(self.attention_query_tile, (64*8*131072)//(heads*k.shape[1])))
        out = torch.empty((x.shape[0], heads, vdim), device=self.device, dtype=q.dtype)
        groups = heads//kv_heads
        for start in range(0, x.shape[0], tile):
            end = min(start+tile, x.shape[0])
            rows = end-start
            grouped_q = q[:, start:end].reshape(kv_heads, groups, rows, dim)
            scores = torch.einsum('hgtd,hsd->hgts', grouped_q, k).reshape(heads, rows, -1)*(dim**-0.5)
            query_positions = positions[start:end, None]
            valid = key_positions[None, :] <= query_positions
            if swa:
                valid &= key_positions[None, :] > query_positions-cfg['sliding_window']
            scores = scores.masked_fill(~valid.unsqueeze(0), torch.finfo(scores.dtype).min)
            if sink:
                scores = torch.cat((scores, bias.expand(-1, rows, -1)), dim=-1)
            scores = scores-scores.max(-1, keepdim=True).values
            probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            if sink:
                probabilities = probabilities[..., :-1]
            grouped_p = probabilities.reshape(kv_heads, groups, rows, -1)
            projected = torch.einsum('hgts,hsd->hgtd', grouped_p, v).reshape(heads, rows, vdim)
            out[start:end] = projected.transpose(0, 1)
        out = out.reshape(x.shape[0], heads*vdim)
        return self.store.linear(out, prefix+'o_proj') if project_output else out

    def _route(self, x, layer):
        torch, cfg = self.torch, self.config
        prefix = 'model.layers.%d.mlp.gate.' % layer
        # Router computation is FP32 in the original HF implementation.
        scores = torch.nn.functional.linear(x.float(), self.store.tensor(prefix+'weight').float()).sigmoid()
        choice = scores+self.store.tensor(prefix+'e_score_correction_bias').unsqueeze(0)
        groups = cfg.get('n_group', 1)
        if groups > 1:
            group_scores = choice.reshape(x.shape[0], groups, -1).topk(2, dim=-1).values.sum(-1)
            indices = group_scores.topk(cfg['topk_group'], dim=-1, sorted=False).indices
            mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, indices, True)
            choice = choice.masked_fill(~mask.unsqueeze(-1).expand(-1, -1, scores.shape[-1]//groups).reshape_as(choice), float('-inf'))
        selected = choice.topk(cfg['num_experts_per_tok'], dim=-1, sorted=False).indices
        weights = scores.gather(1, selected)
        if cfg['num_experts_per_tok'] > 1 and cfg.get('norm_topk_prob', False):
            weights = weights/(weights.sum(-1, keepdim=True)+1e-20)
        scale = cfg.get('routed_scaling_factor')
        return selected, weights*(1.0 if scale is None else scale)

    def _mlp(self, x, prefix='', weights=None):
        gate = self.store.linear(x, prefix+'gate_proj', weights)
        up = self.store.linear(x, prefix+'up_proj', weights)
        return self.store.linear(self.torch.nn.functional.silu(gate)*up, prefix+'down_proj', weights)

    def _moe(self, x, layer, precomputed_route=None):
        torch = self.torch
        selected, weights = self._route(x, layer) if precomputed_route is None else precomputed_route
        step_bf16 = self.config.get('expert_accumulation') == 'bf16_step'
        result = torch.zeros_like(x, dtype=x.dtype if step_bf16 else weights.dtype)
        routes = (self.store.route_to_host(selected, x)
                  if (x.shape[0] == 1 and x.dtype == torch.bfloat16
                      and getattr(self.store, 'expert_backend', 'serial') == 'hybrid'
                      and callable(getattr(self.store, 'route_to_host', None))
                      and getattr(getattr(self.store, 'kernels', None), 'has_grouped', False))
                  else selected.cpu().tolist())
        kernels = getattr(self.store, 'kernels', None)
        backend = getattr(self.store, 'expert_backend', 'serial')
        hybrid = (backend == 'hybrid' and x.dtype == torch.bfloat16
                  and callable(getattr(self.store, 'hybrid_expert_outputs', None)))
        if (x.shape[0] == 1 and (backend == 'grouped' or hybrid)
                and callable(getattr(kernels, 'grouped_linear', None))
                and getattr(kernels, 'has_grouped', True)
                and callable(getattr(self.store, 'experts', None))
                and (hybrid or getattr(getattr(self.store, 'gpu', None), 'slots', 0) >= selected.shape[1])):
            ordered = sorted(enumerate(routes[0]), key=lambda entry: entry[1])
            def gpu_compute(payloads):
                if (getattr(self.store, 'fused_expert_projection', False)
                        and getattr(kernels, 'has_grouped_gated', False)):
                    activated = kernels.grouped_gated_activation(x, payloads, architecture='mimo_v2')
                    return kernels.grouped_linear(activated, payloads, 'down_proj')
                gate = kernels.grouped_linear(x, payloads, 'gate_proj')
                up = kernels.grouped_linear(x, payloads, 'up_proj')
                if (getattr(self.store, 'fused_expert_activation', False)
                        and getattr(kernels, 'has_expert_activation', False)):
                    activated = kernels.expert_activation(gate, up, architecture='mimo_v2')
                else:
                    activated = torch.nn.functional.silu(gate)*up
                return kernels.grouped_linear(activated, payloads, 'down_proj')
            def reduce(projected):
                if (getattr(kernels, 'has_ordered_sum', False)
                        and callable(getattr(kernels, 'ordered_weighted_sum', None))
                        and projected.dtype == torch.bfloat16 and x.dtype == torch.bfloat16):
                    return kernels.ordered_weighted_sum(projected, weights,
                        [rank for rank, _ in ordered], mode='bf16_step' if step_bf16 else 'fp32')
                # The public equation sums in FP32, in expert-major order.
                # A vectorized sum could change that order and its rounding.
                for row, (rank, _) in enumerate(ordered):
                    result.add_((projected[row:row+1]*weights[0, rank:rank+1]).to(result.dtype))
                return result.to(x.dtype)
            expert_ids = [expert for _, expert in ordered]
            if hybrid:
                return reduce(self.store.hybrid_expert_outputs(x, layer, expert_ids, gpu_compute))
            with self.store.experts(layer, expert_ids) as payloads:
                return reduce(gpu_compute(payloads))
        # Matching the original expert-major accumulation preserves FP32
        # weighted sums while each expert itself uses BF16 intermediates.
        uses = {}
        for row, experts in enumerate(routes):
            for rank, expert in enumerate(experts):
                uses.setdefault(expert, []).append((row, rank))
        ordered = sorted(uses.items())
        entries = [entry for _, routes in ordered for entry in routes]
        indices = torch.tensor([[entry[0] for entry in entries], [entry[1] for entry in entries]],
                               device=x.device, dtype=torch.long)
        offset = 0
        from mana_engine.core.prefill_loan import routed_inputs
        with routed_inputs(self.store, layer, x, max(map(len, uses.values()))) as gather:
            for expert, routes in ordered:
                rows, ranks = indices[:, offset:offset+len(routes)]
                offset += len(routes)
                with self.store.expert(layer, expert) as encoded:
                    projected = self._mlp(gather(rows), weights=encoded)
                    result.index_add_(0, rows, (projected*weights[rows, ranks].unsqueeze(-1)).to(result.dtype))
        return result.to(x.dtype)

    def forward(self, ids, all_logits=False):
        self.check_native_idle()
        try:
            return self._forward(ids, all_logits)
        except BaseException:
            # Layer-local SWA updates cannot be rolled back after an I/O or
            # compute failure. Invalidate all live history before another call.
            self.reset()
            raise

    def _forward(self, ids, all_logits=False):
        if getattr(self,'prefill_window',0) and len(ids)>getattr(self,'prefill_micro',128):
            from mana_engine.core.prefill_reuse import forward_window
            return forward_window(self,ids,1,all_logits)
        torch = self.torch
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        if ids.ndim == 2 and ids.shape[0] == 1:
            ids = ids[0]
        if ids.ndim != 1 or not ids.numel():
            raise ValueError('MiMo forward requires one nonempty token sequence')
        if self.position+ids.numel() > self.context:
            raise ValueError('MiMo KV context capacity exceeded')
        if self.native_decoder and ids.numel()==1:
            with torch.inference_mode():
                return self.forward_compiled(int(ids.item()),all_logits)
        graph = None
        if self.decode_graphs and ids.numel() == 1:
            if self.device.type != 'cuda':
                raise RuntimeError('MiMo decode graphs require CUDA')
            from mana_engine.backends.shared.hf_decode_graph import MiMoDecodeGraphs
            variant = bool(getattr(self.store, 'fused_decode_ops', False))
            if variant not in self._decode_graphs:
                self._decode_graphs[variant] = MiMoDecodeGraphs(self)
            graph = self._decode_graphs[variant]
        with torch.inference_mode():
            x = self.store.tensor('model.embed_tokens.weight')[ids]
            positions = torch.arange(self.position, self.position+ids.numel(), device=self.device)
            rope_phases = ({swa: self._rope_phase(positions, swa, x.dtype) for swa in self._inv_freq}
                           if (getattr(self.store, 'optimized_decode', False) or graph is not None)
                           and ids.numel() == 1 else None)
            for layer in range(self.config['num_hidden_layers']):
                base = 'model.layers.%d.' % layer
                if graph is not None:
                    swa = self.config['hybrid_layer_pattern'][layer] == 1
                    qkv = graph.pre_attention(layer, x, *rope_phases[swa])
                    attention = self._attention(x, layer, positions, projected_qkv=qkv, project_output=False)
                    x, h, selected, weights = graph.post_attention(layer, x, attention)
                    if self.config.get('n_routed_experts') and self.config['moe_layer_freq'][layer]:
                        x = x+self._moe(h, layer, precomputed_route=(selected, weights))
                    continue
                h = self._norm(x, self.store.tensor(base+'input_layernorm.weight'))
                x = x+self._attention(h, layer, positions, rope_phases)
                h = self._norm(x, self.store.tensor(base+'post_attention_layernorm.weight'))
                if self.config.get('n_routed_experts') and self.config['moe_layer_freq'][layer]:
                    x = x+self._moe(h, layer)
                else:
                    x = x+self._mlp(h, base+'mlp.')
            hidden = self._norm(x, self.store.tensor('model.norm.weight'))
            self.last_hidden = hidden[-1:]
            head = 'model.embed_tokens' if self.config.get('tie_word_embeddings', False) else 'lm_head'
            logits = self.store.linear(hidden if all_logits else hidden[-1:], head).float()
            self.position += ids.numel()
            return logits if all_logits else logits[0]
