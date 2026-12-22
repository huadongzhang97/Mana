"""Small BF16 DFlash drafter for the existing MiniMax GGUF target.

The separately published NVIDIA checkpoint contains only the feature projector
and five decoder layers: embeddings and the output head come from the target.
This independent Torch implementation follows the checkpoint's KV-injection
architecture; it neither imports remote Python nor changes target quantization.

Architecture references:
https://huggingface.co/nvidia/MiniMax-M2.7-DFlash
https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/speculative/plugins/modeling_dflash.py
https://github.com/z-lab/dflash/blob/main/dflash/model.py
"""
import json
import math
from pathlib import Path


REPOSITORY = 'nvidia/MiniMax-M2.7-DFlash'
REVISION = '506ca1e2662a58808f673a8c96c3cc1c65bd1e73'
LAYER_IDS = (1, 16, 30, 44, 59)
WEIGHT_BYTES = 2626759168


def validate_config(config, context):
    """Accept the audited checkpoint layout, not arbitrary remote model code."""
    if type(context) is not int or not 2 <= context <= 2048:
        raise ValueError('MiniMax DFlash currently supports contexts from 2 to 2048')
    expected = dict(model_type='qwen3', hidden_size=3072, num_hidden_layers=5,
                    num_attention_heads=32, num_key_value_heads=32, head_dim=128,
                    intermediate_size=22016, num_target_layers=62, block_size=8,
                    vocab_size=200055, rope_theta=5000000.0,
                    max_position_embeddings=196608, hidden_act='silu',
                    attention_bias=False, rms_norm_eps=1e-6)
    if config.get('architectures') != ['DFlashDraftModel']:
        raise ValueError('expected NVIDIA MiniMax DFlash architecture')
    for name, value in expected.items():
        if config.get(name) != value:
            raise ValueError('unsupported MiniMax DFlash config: ' + name)
    dflash = config.get('dflash_config', {})
    if (dflash.get('target_layer_ids') != list(LAYER_IDS)
            or dflash.get('mask_token_id') != 200054):
        raise ValueError('unsupported MiniMax DFlash target feature layers or mask token')
    if config.get('layer_types') != ['full_attention'] * 5:
        raise ValueError('MiniMax DFlash requires full block attention in all five layers')
    rope = config.get('rope_scaling', {})
    if rope.get('rope_type', rope.get('type')) != 'yarn':
        raise ValueError('MiniMax DFlash requires its exported YaRN configuration')
    for name, value in dict(factor=48.0, original_max_position_embeddings=4096,
                            beta_fast=1.0, beta_slow=1.0,
                            mscale=1.0, mscale_all_dim=1.0).items():
        if rope.get(name) != value:
            raise ValueError('unsupported MiniMax DFlash YaRN parameter: ' + name)
    if rope.get('attention_factor', 1.0) != 1.0 or rope.get('truncate', True) is not True:
        raise ValueError('unsupported MiniMax DFlash YaRN scaling override')
    if config.get('partial_rotary_factor', 1.0) != 1.0:
        raise ValueError('draft uses full-head RoPE, unlike the target partial RoPE')
    if config.get('attention_dropout', 0.0) != 0.0:
        raise ValueError('draft inference requires zero attention dropout')


def memory_requirement(context):
    """Persistent draft bytes; target embedding/head and temporary work excluded."""
    if type(context) is not int or not 2 <= context <= 2048:
        raise ValueError('invalid MiniMax DFlash context')
    cache = 5 * 2 * context * 32 * 128 * 2
    rope = 2 * context * 128 * 2
    return dict(weight_bytes=WEIGHT_BYTES, cache_bytes=cache,
                rope_bytes=rope, persistent_bytes=WEIGHT_BYTES + cache + rope)


def _weight_shapes(config):
    h, d = config['hidden_size'], config['head_dim']
    q, kv, f = config['num_attention_heads'], config['num_key_value_heads'], config['intermediate_size']
    shapes = {'fc.weight': (h, h * len(config['dflash_config']['target_layer_ids'])),
              'hidden_norm.weight': (h,), 'norm.weight': (h,)}
    for layer in range(config['num_hidden_layers']):
        prefix = 'layers.%d.' % layer
        shapes.update({prefix + k: v for k, v in {
            'input_layernorm.weight': (h,), 'post_attention_layernorm.weight': (h,),
            'self_attn.q_proj.weight': (q*d, h), 'self_attn.k_proj.weight': (kv*d, h),
            'self_attn.v_proj.weight': (kv*d, h), 'self_attn.o_proj.weight': (h, q*d),
            'self_attn.q_norm.weight': (d,), 'self_attn.k_norm.weight': (d,),
            'mlp.gate_proj.weight': (f, h), 'mlp.up_proj.weight': (f, h),
            'mlp.down_proj.weight': (h, f)}.items()})
    return shapes


def _yarn_frequencies(config, torch, device):
    """Checkpoint YaRN formula, including its explicit mscale ratio of one."""
    d, base = config['head_dim'], config['rope_theta']
    rope = config['rope_scaling']
    factor = rope['factor']
    original = rope['original_max_position_embeddings']
    low = max(0, math.floor(d * math.log(original / (2*math.pi*rope['beta_fast'])) / (2*math.log(base))))
    high = min(d-1, math.ceil(d * math.log(original / (2*math.pi*rope['beta_slow'])) / (2*math.log(base))))
    width = high-low if high != low else 0.001
    ramp = ((torch.arange(d//2, device=device, dtype=torch.float32)-low)/width).clamp(0, 1)
    ordinary = 1.0 / (base ** (torch.arange(0, d, 2, device=device, dtype=torch.float32)/d))
    frequencies = ordinary * (1-ramp) + ordinary / factor * ramp
    def scale(value):
        return 1.0 if factor <= 1 else 1.0 + 0.1*value*math.log(factor)
    amplitude = scale(rope['mscale']) / scale(rope['mscale_all_dim'])
    return frequencies, amplitude


class MiniMaxDFlash:
    """One request's draft weights and committed target-derived KV cache.

    ``observe(features, position)`` receives concatenated *post-layer* target
    hidden states, before final norm, for exactly the accepted target inputs.
    ``propose(anchor, position, max_drafts)`` predicts tokens AFTER the anchor,
    whose target input has not been evaluated yet. It never advances the cache.
    Both callbacks are bound with ``bind_target`` and use 2-D hidden tensors.
    """
    def __init__(self, root, context, torch, *, device='cuda'):
        root = Path(root).resolve()
        config = json.loads((root/'config.json').read_text(encoding='utf-8'))
        validate_config(config, context)
        from safetensors import safe_open
        shapes = _weight_shapes(config)
        weights = {}
        with safe_open(str(root/'model.safetensors'), framework='pt', device='cpu') as reader:
            if set(reader.keys()) != set(shapes):
                raise ValueError('unexpected MiniMax DFlash tensors; embedding/head must be shared from target')
            # Validate every shape before allocating any GPU weights.
            for name, shape in shapes.items():
                if tuple(reader.get_slice(name).get_shape()) != shape:
                    raise ValueError('invalid MiniMax DFlash tensor shape: ' + name)
            for name in shapes:
                tensor = reader.get_tensor(name)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError('expected original BF16 MiniMax DFlash weights: ' + name)
                weights[name] = tensor.to(device=device).contiguous()
        self._initialize(config, context, torch, weights, device)
        self.root = str(root)

    def _initialize(self, config, context, torch, weights, device):
        # Separate from disk loading so the cache algorithm can be tested on tiny
        # synthetic CPU tensors without touching CUDA or a downloaded checkpoint.
        self.config, self.context, self.torch = config, context, torch
        # Normalize an unspecified CUDA index to the tensors' actual device;
        # torch.device('cuda') does not compare equal to torch.device('cuda:0').
        self.device, self.weights = next(iter(weights.values())).device, weights
        self.layer_ids = tuple(config['dflash_config']['target_layer_ids'])
        self.mask_token_id = config['dflash_config']['mask_token_id']
        self.block_size = config['block_size']
        self.h, self.d = config['hidden_size'], config['head_dim']
        self.q, self.kv = config['num_attention_heads'], config['num_key_value_heads']
        self.layers = config['num_hidden_layers']
        self.eps = config['rms_norm_eps']
        self.dtype = next(iter(weights.values())).dtype
        frequencies, amplitude = _yarn_frequencies(config, torch, self.device)
        angles = torch.arange(context, device=self.device, dtype=torch.float32)[:, None] * frequencies[None, :]
        angles = torch.cat((angles, angles), dim=-1)
        self.cos = (angles.cos()*amplitude).to(self.dtype)
        self.sin = (angles.sin()*amplitude).to(self.dtype)
        # [layer, key/value, token, head, dimension]. Proposals use temporary
        # block KV, so rejected draft rows can never pollute committed state.
        self.cache = torch.empty((self.layers, 2, context, self.kv, self.d),
                                 device=self.device, dtype=self.dtype)
        self.weight_bytes = sum(w.numel()*w.element_size() for w in weights.values())
        self.cache_bytes = self.cache.numel()*self.cache.element_size()
        self.rope_bytes = 2*self.cos.numel()*self.cos.element_size()
        self.resident_bytes = self.weight_bytes + self.cache_bytes + self.rope_bytes
        self.embed_tokens = self.lm_head = None
        self.used_context = 0

    def bind_target(self, embed_tokens, lm_head):
        if not callable(embed_tokens) or not callable(lm_head):
            raise TypeError('DFlash needs callable target embeddings and output head')
        self.embed_tokens, self.lm_head = embed_tokens, lm_head

    def reset(self):
        self.used_context = 0

    def truncate(self, position):
        if type(position) is not int or not 0 <= position <= self.used_context:
            raise ValueError('invalid MiniMax DFlash committed context truncation')
        self.used_context = position

    def _norm(self, x, name):
        t = self.torch
        xf = x.float()
        normalized = xf*t.rsqrt(xf.square().mean(-1, keepdim=True)+self.eps)
        # Qwen3 RMSNorm rounds normalized activations before multiplying weight.
        return normalized.to(x.dtype)*self.weights[name]

    def _linear(self, x, name):
        return self.torch.nn.functional.linear(x, self.weights[name])

    def _rope(self, x, position):
        t, n = self.torch, x.shape[0]
        rotated = t.cat((-x[..., self.d//2:], x[..., :self.d//2]), dim=-1)
        return x*self.cos[position:position+n, None, :] + rotated*self.sin[position:position+n, None, :]

    def observe(self, features, position):
        """Append only committed target rows; no causal attention is run here."""
        if type(position) is not int or position != self.used_context:
            raise ValueError('MiniMax DFlash observations must append at committed context end')
        if (features.ndim != 2 or features.shape[1] != self.h*len(self.layer_ids)
                or features.shape[0] < 1 or position+features.shape[0] > self.context):
            raise ValueError('invalid MiniMax DFlash target feature dimensions or capacity')
        if features.device != self.device:
            raise ValueError('MiniMax DFlash target features must use the draft device')
        n = features.shape[0]
        with self.torch.inference_mode():
            projected = self._norm(self._linear(features.to(self.dtype), 'fc.weight'), 'hidden_norm.weight')
            # KV injection always uses the same projected target context at
            # every draft layer, not draft-layer outputs from preceding layers.
            for layer in range(self.layers):
                prefix = 'layers.%d.self_attn.' % layer
                key = self._linear(projected, prefix+'k_proj.weight').reshape(n, self.kv, self.d)
                key = self._rope(self._norm(key, prefix+'k_norm.weight'), position)
                value = self._linear(projected, prefix+'v_proj.weight').reshape(n, self.kv, self.d)
                self.cache[layer, 0, position:position+n].copy_(key)
                self.cache[layer, 1, position:position+n].copy_(value)
            self.used_context += n

    def _draft_hidden(self, embeddings, position):
        """Noncausal block attends to committed target KV and its own block."""
        t, n = self.torch, embeddings.shape[0]
        x = embeddings.to(self.dtype)
        for layer in range(self.layers):
            prefix = 'layers.%d.' % layer
            a = self._norm(x, prefix+'input_layernorm.weight')
            q = self._linear(a, prefix+'self_attn.q_proj.weight').reshape(n, self.q, self.d)
            q = self._rope(self._norm(q, prefix+'self_attn.q_norm.weight'), position)
            k = self._linear(a, prefix+'self_attn.k_proj.weight').reshape(n, self.kv, self.d)
            k = self._rope(self._norm(k, prefix+'self_attn.k_norm.weight'), position)
            v = self._linear(a, prefix+'self_attn.v_proj.weight').reshape(n, self.kv, self.d)
            k = t.cat((self.cache[layer, 0, :position], k), dim=0)
            v = t.cat((self.cache[layer, 1, :position], v), dim=0)
            # With this checkpoint q==kv (32 heads). No FlashAttention extension
            # is needed: Torch's CUDA SDPA is available on the RTX 3090.
            out = t.nn.functional.scaled_dot_product_attention(
                q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                v.transpose(0, 1)[None], dropout_p=0.0, is_causal=False)
            out = out[0].transpose(0, 1).reshape(n, self.q*self.d)
            x = x+self._linear(out, prefix+'self_attn.o_proj.weight')
            a = self._norm(x, prefix+'post_attention_layernorm.weight')
            gate = t.nn.functional.silu(self._linear(a, prefix+'mlp.gate_proj.weight'))
            x = x+self._linear(gate*self._linear(a, prefix+'mlp.up_proj.weight'), prefix+'mlp.down_proj.weight')
        return self._norm(x, 'norm.weight')

    def propose(self, last_token, position, max_drafts):
        if self.embed_tokens is None or self.lm_head is None:
            raise RuntimeError('bind target embedding and output callbacks before drafting')
        if type(position) is not int or position != self.used_context or position < 1:
            raise ValueError('draft anchor must immediately follow committed target context')
        if type(max_drafts) is not int or max_drafts < 0:
            raise ValueError('invalid MiniMax DFlash draft count')
        if type(last_token) is not int or not 0 <= last_token < 200064:
            raise ValueError('draft anchor is outside supported target vocabulary')
        count = min(max_drafts, self.block_size-1, self.context-position-1)
        if count <= 0:
            return []
        # Keep the trained eight-position block even when requesting fewer
        # candidates; shorten it only at the allocated context boundary.
        width = min(self.block_size, self.context-position)
        t = self.torch
        with t.inference_mode():
            ids = t.full((width,), self.mask_token_id, device=self.device, dtype=t.long)
            ids[0] = last_token
            embeddings = self.embed_tokens(ids)
            if embeddings.shape != (width, self.h) or embeddings.device != self.device:
                raise ValueError('invalid target embeddings returned to MiniMax DFlash')
            hidden = self._draft_hidden(embeddings, position)
            logits = self.lm_head(hidden[1:count+1])
            if logits.ndim != 2 or logits.shape[0] != count or logits.shape[1] < self.config['vocab_size']:
                raise ValueError('invalid target output head returned to MiniMax DFlash')
            # Actual MiniMax target has padded vocab 200064 vs draft config
            # 200055. Preserve the full target head; target verification decides
            # whether a proposal is accepted. The mask token is a draft input.
            return logits.argmax(-1).tolist()

    def close(self):
        self.weights.clear()
        self.cache = self.cos = self.sin = None
        self.embed_tokens = self.lm_head = None
        self.used_context = 0
