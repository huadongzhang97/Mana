"""GPT-OSS text execution over Mana Engine's bounded encoded-expert store.

The original MXFP4 expert codes/scales and BF16 dense weights are retained.
Only selected experts are fetched; a fetched expert serves all routed rows in
the current chunk. This is an independent Torch implementation of the public
OpenAI reference architecture, not a claim of bitwise kernel equivalence.

Reference: https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py
MXFP4 layout: https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/weights.py
"""
import math
import time


def validate_config(config, context):
    if config.get('model_type') != 'gpt_oss':
        raise ValueError('expected gpt_oss model configuration')
    if config.get('quantization_config', {}).get('quant_method') != 'mxfp4':
        raise ValueError('this GPT-OSS adapter requires the original MXFP4 release')
    for name in ('hidden_size', 'intermediate_size', 'head_dim', 'num_attention_heads',
                 'num_key_value_heads', 'num_hidden_layers', 'num_local_experts',
                 'num_experts_per_tok', 'vocab_size', 'sliding_window'):
        if type(config.get(name)) is not int or config[name] < 1:
            raise ValueError('invalid GPT-OSS configuration: '+name)
    if (config['head_dim'] % 2 or config['num_attention_heads'] % config['num_key_value_heads']
            or config['num_experts_per_tok'] > config['num_local_experts']):
        raise ValueError('invalid GPT-OSS head or expert dimensions')
    layers = config.get('layer_types')
    if (not isinstance(layers, list) or len(layers) != config['num_hidden_layers']
            or any(t not in ('sliding_attention', 'full_attention') for t in layers)):
        raise ValueError('invalid GPT-OSS attention layer types')
    if config.get('attention_bias') is not True or config.get('hidden_act') != 'silu':
        raise ValueError('GPT-OSS requires attention biases and its clipped SwiGLU')
    rope = config.get('rope_scaling', {})
    if (rope.get('rope_type', rope.get('type')) != 'yarn'
            or rope.get('truncate', True) is not False):
        raise ValueError('GPT-OSS requires untruncated YaRN correction boundaries')
    if (not math.isfinite(config.get('swiglu_limit', 7.0)) or config.get('swiglu_limit', 7.0) <= 0
            or not math.isfinite(config.get('rms_norm_eps', 1e-5)) or config.get('rms_norm_eps', 1e-5) <= 0
            or config.get('rope_theta', 0) <= 1
            or any(not math.isfinite(rope.get(k, 0)) or rope.get(k, 0) <= 0
                   for k in ('factor', 'beta_fast', 'beta_slow', 'original_max_position_embeddings'))):
        raise ValueError('invalid GPT-OSS numerical configuration')
    if type(context) is not int or not 1 <= context <= config.get('max_position_embeddings', 0):
        raise ValueError('GPT-OSS context exceeds model capacity')


def dense_names(config):
    """Names needed by the text trunk, excluding every encoded expert tensor."""
    names = ['model.embed_tokens.weight', 'model.norm.weight', 'lm_head.weight']
    for layer in range(config['num_hidden_layers']):
        base = 'model.layers.%d.' % layer
        names += [base+'input_layernorm.weight', base+'post_attention_layernorm.weight',
                  base+'self_attn.sinks', base+'mlp.router.weight', base+'mlp.router.bias']
        for projection in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            names += [base+'self_attn.'+projection+'.weight', base+'self_attn.'+projection+'.bias']
    return names


def yarn_parameters(config, torch, device):
    """The OpenAI YaRN formula; correction bounds are deliberately not rounded."""
    head_dim, base = config['head_dim'], config['rope_theta']
    rope = config['rope_scaling']
    factor = rope['factor']
    normal = 1.0/(base**(torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)/head_dim))
    if factor <= 1:
        return normal, 1.0
    original = rope['original_max_position_embeddings']
    low = head_dim/2*math.log(original/(rope['beta_fast']*2*math.pi))/math.log(base)
    high = head_dim/2*math.log(original/(rope['beta_slow']*2*math.pi))/math.log(base)
    if not low < high:
        raise ValueError('GPT-OSS YaRN requires beta_fast greater than beta_slow')
    ramp = ((torch.arange(head_dim//2, device=device, dtype=torch.float32)-low)/(high-low)).clamp(0, 1)
    inverse = normal*(1-ramp) + normal/factor*ramp
    return inverse, 1.0+0.1*math.log(factor)


def rms_norm(x, weight, epsilon, torch):
    # GPT-OSS multiplies the learned norm scale in F32 *before* casting back.
    value = x.float()
    value = value*torch.rsqrt(value.square().mean(-1, keepdim=True)+epsilon)
    return (value*weight.float()).to(x.dtype)


def interleaved_swiglu(gate_up, torch, limit=7.0):
    """GPT-OSS uses interleaving, asymmetric gate clipping, alpha and +1 bias."""
    gate = gate_up[..., 0::2].clamp(max=limit)
    up = gate_up[..., 1::2].clamp(min=-limit, max=limit)
    return (gate*torch.sigmoid(gate*1.702))*(up+1)


def apply_rope(x, cos, sin, torch):
    half = x.shape[-1]//2
    first, second = x[..., :half], x[..., half:]
    cos, sin = cos[:, None, :].to(x.dtype), sin[:, None, :].to(x.dtype)
    return torch.cat((first*cos-second*sin, second*cos+first*sin), dim=-1)


def attention_with_sinks(query, keys, values, sinks, query_position, key_position,
                         window, torch, query_tile=16):
    """Causal grouped attention with a learned zero-value softmax sink.

    Shapes are [positions, heads, dim]. GQA is expressed without expanding KV
    heads; query tiling bounds temporary logits even for a longer KV cache.
    """
    n, heads, d = query.shape
    kv_heads = keys.shape[1]
    if heads % kv_heads or values.shape != keys.shape:
        raise ValueError('invalid GPT-OSS grouped attention shapes')
    groups = heads//kv_heads
    # Bound one score tensor to 64 MiB; masked scores, sink logits and softmax
    # may coexist. This leaves the 1 GiB shared workspace ample headroom even
    # at the checkpoint's 128K context capacity.
    score_row_bytes = heads*(keys.shape[0]+1)*query.element_size()
    query_tile = min(query_tile, max(1, (64*2**20)//score_row_bytes))
    query = query.reshape(n, kv_heads, groups, d)
    sink = sinks.reshape(kv_heads, groups, 1, 1)
    key_ids = torch.arange(key_position, key_position+keys.shape[0], device=query.device)
    chunks = []
    for begin in range(0, n, query_tile):
        end = min(n, begin+query_tile)
        scores = torch.einsum('nhgd,thd->hgnt', query[begin:end], keys)
        scores = scores*(1/math.sqrt(d))
        query_ids = torch.arange(query_position+begin, query_position+end, device=query.device)
        visible = key_ids[None, :] <= query_ids[:, None]
        if window:
            visible &= key_ids[None, :] > query_ids[:, None]-window
        scores = scores.masked_fill(~visible[None, None], -float('inf'))
        logits = torch.cat((scores, sink.expand(-1, -1, end-begin, -1)), dim=-1)
        probability = torch.softmax(logits, dim=-1)[..., :-1]
        chunks.append(torch.einsum('hgnt,thd->nhgd', probability, values).reshape(end-begin, heads*d))
    return torch.cat(chunks, dim=0)


def sink_attention_bias(query, keys, query_position, key_position, window, torch):
    """Absolute causal/SWA mask with the row alignment required by CUTLASS."""
    key_ids = torch.arange(key_position, key_position+keys.shape[0], device=query.device)
    query_ids = torch.arange(query_position, query_position+query.shape[0], device=query.device)
    visible = key_ids[None, :] <= query_ids[:, None]
    if window:
        visible &= key_ids[None, :] > query_ids[:, None]-window
    aligned = (keys.shape[0]+7)//8*8
    backing = torch.zeros((query.shape[0],aligned), dtype=query.dtype, device=query.device)
    return backing[:,:keys.shape[0]].masked_fill_(visible.logical_not_(), -float('inf'))


def attention_with_sinks_efficient(query, keys, values, sinks, query_position,
                                   key_position, window, torch, optimized_decode=False):
    """Fused ordinary attention, then exact-algebra zero-value sink correction.

    SDPA returns logsumexp for ordinary keys. Multiplication by
    sigmoid(logsumexp - sink) includes the sink in the softmax denominator.
    No attention entries are dropped. The fused kernel uses different floating
    point accumulation/rounding from the eager BF16 reference.
    """
    n, heads, d = query.shape
    kv_heads = keys.shape[1]
    if heads % kv_heads or keys.shape != values.shape:
        raise ValueError('invalid GPT-OSS grouped attention shapes')
    groups = heads//kv_heads
    # One shared 2-D mask rather than a per-head expanded allocation. Visible
    # mask and floating bias together use <=96 MiB (plus alignment padding).
    tile = max(1,(64*2**20)//(keys.shape[0]*query.element_size()))
    key = keys.permute(1,0,2)[:,None].expand(-1,groups,-1,-1)
    value = values.permute(1,0,2)[:,None].expand(-1,groups,-1,-1)
    sink = sinks.reshape(kv_heads,groups,1).float()
    all_visible = (optimized_decode and n == 1
                   and key_position+keys.shape[0] <= query_position+1
                   and (not window or key_position > query_position-window))
    chunks = []
    for begin in range(0,n,tile):
        end = min(n,begin+tile)
        q = query[begin:end].reshape(end-begin,kv_heads,groups,d).permute(1,2,0,3)
        bias = None
        if not all_visible:
            bias = sink_attention_bias(query[begin:end],keys,query_position+begin,key_position,window,torch)
            bias = bias[None,None].expand(kv_heads,groups,-1,-1)
        result,lse,_,_ = torch.ops.aten._scaled_dot_product_efficient_attention(
            q,key,value,bias,True,0.,False,scale=1/math.sqrt(d))
        retain = torch.sigmoid(lse[...,:end-begin]-sink)
        result = (result.float()*retain[...,None]).to(query.dtype)
        chunks.append(result.permute(2,0,1,3).reshape(end-begin,heads*d))
    return chunks[0] if optimized_decode and n == 1 else torch.cat(chunks,dim=0)


class GptOssModel:
    """Single-sequence GPT-OSS trunk; generation/tokenization belong to caller.

    Full logical KV pages are retained for safe prefix truncation. Sliding
    layers read only the current local window. Expert data comes exclusively
    through the store's bounded leases, so this does not preload expert banks.
    """
    max_chunk = 1024

    def __init__(self, config, store, context=2048, attention_backend='auto'):
        validate_config(config, context)
        if attention_backend not in ('auto','eager','efficient'):
            raise ValueError('GPT-OSS attention backend must be auto, eager or efficient')
        self.config, self.store, self.context = config, store, context
        self.torch, self.device = store.torch, store.device
        t = self.torch
        self.embedding = store.tensor('model.embed_tokens.weight')
        if tuple(self.embedding.shape) != (config['vocab_size'], config['hidden_size']):
            raise ValueError('invalid GPT-OSS token embedding shape')
        if self.embedding.dtype != t.bfloat16:
            raise ValueError('GPT-OSS expects original BF16 dense weights')
        self.device = self.embedding.device
        self.dtype = self.embedding.dtype
        if attention_backend == 'efficient' and self.device.type != 'cuda':
            raise ValueError('efficient GPT-OSS attention requires CUDA')
        self.requested_attention_backend = attention_backend
        self.attention_backend = ('efficient' if self.device.type == 'cuda' else 'eager') if attention_backend == 'auto' else attention_backend
        self.attention_fallback_reason = None
        dims = (config['num_hidden_layers'], 2, context,
                config['num_key_value_heads'], config['head_dim'])
        self.kv = t.empty(dims, device=self.device, dtype=self.dtype)
        inverse, concentration = yarn_parameters(config, t, self.device)
        angles = t.arange(context, device=self.device, dtype=t.float32)[:, None]*inverse[None]
        self.cos, self.sin = (angles.cos()*concentration).to(self.dtype), (angles.sin()*concentration).to(self.dtype)
        self.position = 0
        self.closed = False
        self.last_routes = []
        self.last_routes_position = None

        self.decode_graphs = False
        self._decode_graphs = {}
        self.native_pipeline = False
        self._native_pipeline = None
        self.native_decoder = False
        self.native_incremental_faults = True
        self.native_fault_poll = True
        self._native_decoder = None
        self._native_active = False
        self._native_fallbacks = 0
        self._native_fallback_seconds = 0.
        # Keep the established GPU prefill executable as a paired baseline.
        self.prefill_execution = 'gpu'
        self._prefill_experts = None
        self._prefill_pipeline = None
        self.prefill_batch_experts = 4
        self.prefill_residency = 'existing'
        self.prefill_tail_tokens = 8
        self.prefill_reuse = False
        self.prefill_prior_path = None
        self.gpu_placement_options = {}
        self._prefill_residency = None
        self.gpu_placement = 'fixed'
        self.gpu_placement_copy_mib = 1024
        self.gpu_placement_interval = 16
        self.native_token_graph = False
        self.native_cpu_handoff = 'worker'

    @staticmethod
    def kv_bytes(context, config=None):
        config = config or dict(num_hidden_layers=36, num_key_value_heads=8, head_dim=64)
        return config['num_hidden_layers']*2*context*config['num_key_value_heads']*config['head_dim']*2

    def reset(self):
        self.release_native_epoch()
        self.position = 0
        self.last_routes = []
        self.last_routes_position = None

    def truncate(self, position):
        if type(position) is not int or not 0 <= position <= self.position:
            raise ValueError('invalid GPT-OSS KV prefix truncation')
        self.release_native_epoch()
        self.position = position
        self.last_routes_position = None

    def release_native_epoch(self):
        if getattr(self, '_native_decoder', None) is not None and self._native_decoder.active:
            raise RuntimeError('cannot change GPT state during native generation')
        if getattr(self, '_native_decoder', None) is not None:
            self._native_decoder.discard_fault()
        if self._native_pipeline is not None:
            if self._native_active:
                raise RuntimeError('cannot change GPT state during a native token')
            self._native_pipeline.release_epoch()

    def native_stats(self):
        result = self._native_pipeline.stats() if self._native_pipeline is not None else {}
        if getattr(self, '_native_decoder', None) is not None:
            result.update(self._native_decoder.stats())
        if getattr(self, '_prefill_experts', None) is not None:
            result.update(self._prefill_experts.stats())
        if getattr(self, '_prefill_pipeline', None) is not None:
            result.update(self._prefill_pipeline.stats())
        if getattr(self, '_prefill_residency', None) is not None:
            result.update(self._prefill_residency.stats())
        return dict(result, native_fallback_tokens=self._native_fallbacks,
                    native_fallback_seconds=self._native_fallback_seconds)

    def _decoder(self):
        if self.closed:
            raise RuntimeError('GPT-OSS model is closed')
        if self._native_decoder is None:
            from mana_engine.backends.gpt_oss.hf_gpt_decoder import GptNativeDecoder
            self._native_decoder = GptNativeDecoder(self)
        return self._native_decoder

    def generate_native(self, logits, max_tokens, eos=(), on_token=None):
        if not self.native_decoder:
            raise RuntimeError('full native GPT decoder is not enabled')
        return self._decoder().generate_from_logits(logits, max_tokens, eos, on_token)

    def prepare_generation(self):
        """Charge resident-table setup before first delivery in both native modes."""
        prefill = getattr(self, '_prefill_pipeline', None)
        if prefill is not None:
            prefill.release_workspace()
        if self.native_decoder:
            self._decoder().prepare()
        elif self.native_pipeline:
            if self._native_pipeline is None:
                from mana_engine.backends.gpt_oss.hf_gpt_native import GptNativePipeline
                self._native_pipeline = GptNativePipeline(self)
            self._native_pipeline.prepare()

    def prepare_generation_budget(self, max_tokens):
        """Give an idle native decoder the actual request amortization horizon."""
        if self.native_decoder:
            self._decoder().plan_generation(max_tokens)

    def _norm(self, x, weight):
        kernels = getattr(self.store, 'kernels', None)
        if (getattr(self.store, 'fused_decode_ops', False) and x.shape[0] == 1
                and x.is_cuda and x.dtype == self.torch.bfloat16
                and getattr(kernels, 'has_pointwise_norm', False)):
            return kernels.rms_norm(x, weight, self.config['rms_norm_eps'])
        return rms_norm(x, weight, self.config['rms_norm_eps'], self.torch)

    def _rope(self, x, cos, sin):
        kernels = getattr(self.store, 'kernels', None)
        if (getattr(self.store, 'fused_decode_ops', False) and x.shape[0] == 1
                and x.is_cuda and x.dtype == self.torch.bfloat16
                and getattr(kernels, 'has_rotary', False)):
            return kernels.rotary(x, cos, sin, architecture='gpt_oss')
        return apply_rope(x, cos, sin, self.torch)

    def decode_graph_stats(self):
        variants = {str(key): value.profile() for key, value in self._decode_graphs.items()}
        if self._native_pipeline is not None:
            native = self._native_pipeline.graph_stats()
            variants['native_experts'] = dict(captures=native['capture_count'],
                replays=native['replay_count'], capture_seconds=native['capture_seconds'],
                allocated_increment_bytes=native['allocated_increment_bytes'])
        if getattr(self, '_native_decoder', None) is not None:
            native = self._native_decoder.graph_stats()
            variants['native_decoder'] = dict(captures=native['capture_count'],
                replays=native['replay_count'], capture_seconds=native['capture_seconds'],
                allocated_increment_bytes=native['allocated_increment_bytes'])
        return dict(capture_count=sum(p['captures'] for p in variants.values()),
                    replay_count=sum(p['replays'] for p in variants.values()),
                    capture_seconds=sum(p['capture_seconds'] for p in variants.values()),
                    allocated_increment_bytes=sum(p['allocated_increment_bytes'] for p in variants.values()),
                    variants=variants)

    def _attention(self, query, keys, values, sinks, query_position, key_position, window):
        args = (query,keys,values,sinks,query_position,key_position,window,self.torch)
        if self.attention_backend == 'efficient':
            try:
                return attention_with_sinks_efficient(*args,
                    optimized_decode=getattr(self.store, 'optimized_decode', False))
            except (RuntimeError,NotImplementedError) as exc:
                # Auto may use eager on builds lacking this backend. Allocation
                # failures and unrelated CUDA errors must remain visible.
                unavailable = any(message in str(exc).lower() for message in (
                    'no kernel found', 'no available kernel', 'not compiled',
                    'no viable backend', 'could not run', 'not implemented'))
                if self.requested_attention_backend != 'auto' or not unavailable:
                    raise
                self.attention_backend = 'eager'
                self.attention_fallback_reason = str(exc)
        return attention_with_sinks(*args)

    def _expert_outputs(self, hidden, layer, indices, probabilities):
        t, c = self.torch, self.config
        rows, topk = indices.shape
        if self._native_active:
            output = self._native_pipeline.enqueue(hidden, layer, indices)
            # Retain the original BF16 weighted bmm and route rank order.
            return t.bmm(probabilities[:, None, :], output[None]).squeeze(1)
        routes = (self.store.route_to_host(indices, hidden)
                  if (rows == 1 and hidden.dtype == t.bfloat16
                      and getattr(self.store, 'expert_backend', 'serial') == 'hybrid'
                      and callable(getattr(self.store, 'route_to_host', None))
                      and getattr(getattr(self.store, 'kernels', None), 'has_grouped', False))
                  else indices.cpu().tolist())
        self.last_routes.append(dict(layer=layer, experts=routes))
        mode = getattr(self, 'prefill_execution', 'gpu')
        if mode not in ('gpu', 'hybrid-cpu', 'native-gpu', 'native-gpu-eager'):
            raise ValueError('GPT prefill execution must be gpu, hybrid-cpu, native-gpu or native-gpu-eager')
        if mode not in ('native-gpu', 'native-gpu-eager'):
            previous = getattr(self, '_prefill_pipeline', None)
            if previous is not None:
                previous.close()
                self._prefill_pipeline = None
        residency = getattr(self, 'prefill_residency', 'existing')
        if residency not in ('existing', 'tail'):
            raise ValueError('GPT prefill residency must be existing or tail')
        planner = None
        if rows > 1 and residency == 'tail':
            if (getattr(self, '_prefill_residency', None) is None
                    or self._prefill_residency.tail_tokens != self.prefill_tail_tokens):
                from mana_engine.backends.gpt_oss.hf_gpt_prefill import GptPrefillResidency
                if getattr(self, '_prefill_residency', None) is not None:
                    self._prefill_residency.finish()
                self._prefill_residency = GptPrefillResidency(self, self.prefill_tail_tokens)
            planner = self._prefill_residency
            uses = {}
            for row, experts in enumerate(routes):
                for rank, expert in enumerate(experts):
                    uses.setdefault(expert, []).append((row, rank))
            ordered_uses = planner.plan(layer, routes, uses)
        if rows > 1 and mode == 'hybrid-cpu':
            if (getattr(self.store, 'expert_backend', None) != 'hybrid'
                    or getattr(self.store, 'cpu_experts', None) != -1):
                raise ValueError('hybrid GPT prefill requires hybrid experts with cpu_experts=-1')
            if getattr(self, '_prefill_experts', None) is None:
                from mana_engine.backends.gpt_oss.hf_gpt_prefill import GptPrefillExperts
                self._prefill_experts = GptPrefillExperts(self)
            if planner is not None:
                planner.stage_candidates(layer)
            return self._prefill_experts.run(hidden, layer, routes, probabilities)
        if rows > 1 and mode in ('native-gpu', 'native-gpu-eager'):
            native_mode = 'submit' if mode == 'native-gpu' else 'control'
            batch_experts = getattr(self, 'prefill_batch_experts', 4)
            previous = getattr(self, '_prefill_pipeline', None)
            if previous is not None and (previous.mode != native_mode
                                         or previous.batch_experts != batch_experts):
                previous.close()
                self._prefill_pipeline = None
            if getattr(self, '_prefill_pipeline', None) is None:
                from mana_engine.backends.gpt_oss.hf_gpt_prefill_pipeline import GptPrefillPipeline
                self._prefill_pipeline = GptPrefillPipeline(
                    self, mode=native_mode, batch_experts=batch_experts)
            return self._prefill_pipeline.run(hidden, layer, routes, probabilities,
                ordered_uses=ordered_uses if planner is not None else None, planner=planner)
        kernels = getattr(self.store, 'kernels', None)
        backend = getattr(self.store, 'expert_backend', 'serial')
        hybrid = (backend == 'hybrid' and hidden.dtype == t.bfloat16
                  and callable(getattr(self.store, 'hybrid_expert_outputs', None)))
        if (rows == 1 and (backend == 'grouped' or hybrid)
                and callable(getattr(kernels, 'grouped_linear', None))
                and getattr(kernels, 'has_grouped', True)
                and callable(getattr(self.store, 'experts', None))
                and (hybrid or getattr(getattr(self.store, 'gpu', None), 'slots', 0) >= topk)):
            # One route transfer and one leased expert batch. Preserve top-k
            # order and both BF16 projection/bias boundaries before the bmm.
            def gpu_compute(payloads):
                for payload in payloads:
                    gate, down = payload['gate_up_proj_blocks'], payload['down_proj_blocks']
                    if (gate.shape[0] != 2*c['intermediate_size']
                            or math.prod(gate.shape[1:])*2 != c['hidden_size']
                            or down.shape[0] != c['hidden_size']
                            or math.prod(down.shape[1:])*2 != c['intermediate_size']):
                        raise ValueError('invalid GPT-OSS grouped expert matrix shape')
                if (getattr(self.store, 'fused_expert_projection', False)
                        and getattr(kernels, 'has_grouped_gated', False)):
                    activated = kernels.grouped_gated_activation(hidden, payloads,
                        architecture='gpt_oss', limit=c.get('swiglu_limit', 7.0))
                    return kernels.grouped_linear(activated, payloads, 'down_proj')
                projected = kernels.grouped_linear(hidden, payloads, 'gate_up_proj')
                if (getattr(self.store, 'fused_expert_activation', False)
                        and getattr(kernels, 'has_expert_activation', False)):
                    activated = kernels.expert_activation(projected, architecture='gpt_oss',
                                                          limit=c.get('swiglu_limit', 7.0))
                else:
                    activated = interleaved_swiglu(projected, t, c.get('swiglu_limit', 7.0))
                output = kernels.grouped_linear(activated, payloads, 'down_proj')
                return output
            if hybrid:
                output = self.store.hybrid_expert_outputs(hidden, layer, routes[0], gpu_compute,
                                                         c.get('swiglu_limit', 7.0))
                return t.bmm(probabilities[:, None, :], output[None]).squeeze(1)
            with self.store.experts(layer, routes[0]) as payloads:
                output = gpu_compute(payloads)
                return t.bmm(probabilities[:, None, :], output[None]).squeeze(1)
        uses = {}
        for row, experts in enumerate(routes):
            for rank, expert in enumerate(experts):
                uses.setdefault(expert, []).append((row, rank))
        output = t.empty((rows, topk, c['hidden_size']), device=self.device, dtype=self.dtype)
        for expert, positions in ordered_uses if planner is not None else uses.items():
            selected = t.tensor([row for row, _ in positions], device=self.device, dtype=t.long)
            x = hidden.index_select(0, selected)
            if planner is not None:
                planner.before_acquire()
            with self.store.expert(layer, expert) as weights:
                blocks = weights['gate_up_proj_blocks']
                if (blocks.shape[0] != 2*c['intermediate_size']
                        or math.prod(blocks.shape[1:])*2 != c['hidden_size']):
                    raise ValueError('invalid GPT-OSS gate/up expert matrix shape')
                # Separate addition retains the reference's BF16 matmul rounding
                # before expert bias, rather than fusing bias into accumulation.
                projected = self.store.linear(x, 'gate_up_proj', weights)
                activated = interleaved_swiglu(projected, t, c.get('swiglu_limit', 7.0))
                blocks = weights['down_proj_blocks']
                if (blocks.shape[0] != c['hidden_size']
                        or math.prod(blocks.shape[1:])*2 != c['intermediate_size']):
                    raise ValueError('invalid GPT-OSS down expert matrix shape')
                result = self.store.linear(activated, 'down_proj', weights)
                ranks = t.tensor([rank for _, rank in positions], device=self.device, dtype=t.long)
                output[selected, ranks] = result
                if planner is not None:
                    planner.hold(layer, expert)
        # Keep top-k order and perform a BF16 batched dot, as in the public
        # reference's weighted expert einsum, instead of repeated BF16 additions.
        return t.bmm(probabilities[:, None, :], output).squeeze(1)

    def forward(self, ids, all_logits=False):
        if self.closed:
            raise RuntimeError('GPT-OSS model is closed')
        t, c, pos = self.torch, self.config, self.position
        if hasattr(ids, 'tolist'):
            ids = ids.tolist()
        if (not isinstance(ids, (list, tuple)) or not ids or len(ids) > self.max_chunk
                or any(type(token) is not int or not 0 <= token < c['vocab_size'] for token in ids)
                or pos+len(ids) > self.context):
            raise ValueError('invalid GPT-OSS input IDs, chunk length or context capacity')
        if getattr(self, 'prefill_reuse', False) and len(ids) > 1:
            from mana_engine.backends.gpt_oss.hf_gpt_prefill_reuse import prepare_owners, forward_singleton_tail
            prepare_owners(self)
            if len(ids) > 128 and len(ids) % 128 == 1:
                return forward_singleton_tail(self, ids, all_logits)
        if getattr(self, 'native_decoder', False) and len(ids) == 1:
            return self._decoder().forward(ids[0])
        native = self.native_pipeline and len(ids) == 1
        if not native:
            self.release_native_epoch()
            try:
                logits = self._forward_impl(ids, all_logits)
            finally:
                if getattr(self, '_prefill_residency', None) is not None:
                    self._prefill_residency.finish()
        else:
            if (getattr(self.store, 'expert_backend', None) != 'hybrid'
                    or getattr(self.store, 'cpu_experts', None) != -1):
                raise ValueError('GPT native pipeline requires hybrid experts with cpu_experts=-1')
            if self._native_pipeline is None:
                from mana_engine.backends.gpt_oss.hf_gpt_native import GptNativePipeline
                self._native_pipeline = GptNativePipeline(self)
            pipeline = self._native_pipeline
            pipeline.prepare()
            pipeline.begin()
            self._native_active = True
            try:
                logits = self._forward_impl(ids, all_logits)
                report = pipeline.finish()
            except BaseException:
                pipeline.abort()
                raise
            finally:
                self._native_active = False
            if report['status'] == 1:
                # A missing CPU resident is a recoverable SSD fault. The
                # speculative token has drained, and its KV writes are outside
                # the committed prefix. Re-execute exactly this input once via
                # normal demand loading; never publish the disposable logits.
                pipeline.release_epoch()
                self._native_fallbacks += 1
                started = time.perf_counter()
                try:
                    logits = self._forward_impl(ids, all_logits)
                    if getattr(getattr(self, 'device', None), 'type', None) == 'cuda':
                        self.torch.cuda.current_stream(self.device).synchronize()
                finally:
                    self._native_fallback_seconds += time.perf_counter()-started
            elif report['status']:
                pipeline.release_epoch()
                raise RuntimeError('native GPT expert execution failed: status=%s layer=%s expert=%s' %
                                   (report['status'], report['fault_layer'], report['fault_expert']))
            else:
                self.last_routes = [dict(layer=layer, experts=[routes])
                                    for layer, routes in enumerate(report['routes'])]
        # Commit only after the native completion/status fence (or successful
        # normal fallback). Failed KV writes are beyond this prior position.
        self.position = pos+len(ids)
        self.last_routes_position = self.position
        return logits

    def _forward_impl(self, ids, all_logits=False):
        if getattr(self, 'prefill_reuse', False) and len(ids) > 128:
            from mana_engine.backends.gpt_oss.hf_gpt_prefill_reuse import forward_macro
            return forward_macro(self, ids, all_logits)
        t, c, pos = self.torch, self.config, self.position
        n, end = len(ids), pos+len(ids)
        self.last_routes = []
        self.last_routes_position = None
        graph = None
        if self.decode_graphs and n == 1:
            if self.device.type != 'cuda':
                raise RuntimeError('GPT decode graphs require CUDA')
            from mana_engine.backends.shared.hf_decode_graph import GptOssDecodeGraphs
            variant = bool(getattr(self.store, 'fused_decode_ops', False))
            if variant not in self._decode_graphs:
                self._decode_graphs[variant] = GptOssDecodeGraphs(self)
            graph = self._decode_graphs[variant]
        with t.inference_mode():
            x = self.embedding[t.tensor(ids, device=self.device, dtype=t.long)]
            for layer in range(c['num_hidden_layers']):
                base = 'model.layers.%d.' % layer
                if graph is not None:
                    q, k, v = graph.pre_attention(layer, x, self.cos[pos:end], self.sin[pos:end])
                else:
                    normalized = self._norm(x, self.store.tensor(base+'input_layernorm.weight'))
                    q = self.store.linear(normalized, base+'self_attn.q_proj').reshape(n, c['num_attention_heads'], c['head_dim'])
                    k = self.store.linear(normalized, base+'self_attn.k_proj').reshape(n, c['num_key_value_heads'], c['head_dim'])
                    v = self.store.linear(normalized, base+'self_attn.v_proj').reshape(n, c['num_key_value_heads'], c['head_dim'])
                    q = self._rope(q, self.cos[pos:end], self.sin[pos:end])
                    k = self._rope(k, self.cos[pos:end], self.sin[pos:end])
                self.kv[layer, 0, pos:end].copy_(k)
                self.kv[layer, 1, pos:end].copy_(v)
                window = c['sliding_window'] if c['layer_types'][layer] == 'sliding_attention' else 0
                begin = max(0, pos-window+1) if window else 0
                attention = self._attention(q, self.kv[layer, 0, begin:end], self.kv[layer, 1, begin:end],
                    self.store.tensor(base+'self_attn.sinks'), pos, begin, window)
                if graph is not None:
                    x, normalized, indices, probabilities = graph.post_attention(layer, x, attention)
                else:
                    x = x+self.store.linear(attention, base+'self_attn.o_proj')
                    normalized = self._norm(x, self.store.tensor(base+'post_attention_layernorm.weight'))
                    router = self.store.linear(normalized, base+'mlp.router')
                    top = t.topk(router, c['num_experts_per_tok'], dim=-1, sorted=True)
                    indices, probabilities = top.indices, t.softmax(top.values, dim=-1)
                x = x+self._expert_outputs(normalized, layer, indices, probabilities)
            normalized = self._norm(x if all_logits else x[-1:], self.store.tensor('model.norm.weight'))
            logits = self.store.linear(normalized, 'lm_head')
            return logits

    def close(self):
        if getattr(self, '_prefill_residency', None) is not None:
            self._prefill_residency.finish()
        if getattr(self, '_prefill_experts', None) is not None:
            self._prefill_experts.close()
            self._prefill_experts = None
        if getattr(self, '_prefill_pipeline', None) is not None:
            self._prefill_pipeline.close()
            self._prefill_pipeline = None
        if getattr(self, '_native_decoder', None) is not None:
            self._native_decoder.close()
            self._native_decoder = None
        if self._native_pipeline is not None:
            self._native_pipeline.close()
            self._native_pipeline = None
            self._native_active = False
        for graph in self._decode_graphs.values():
            graph.close()
        self._decode_graphs.clear()
        self.closed = True
        self.kv = self.cos = self.sin = self.embedding = None
        self.position = 0


Model = GptOssModel
