"""No checkpoint conversion: CUDA reads the downloaded FP4/FP8 encoding."""
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
import math
from pathlib import Path
from mana_engine.backends.shared.hf_expert_descriptor import CachedExpertPayload, ExpertProjection


class HFKernels:
    def __init__(self, torch, library_path=None):
        self.torch = torch
        path = (Path(library_path) if library_path is not None else
                native_artifact_path('build/hf/quant_cuda.dll'))
        if not path.exists():
            raise RuntimeError('Run python scripts/build_hf.py first (or --reference-kernels).')
        self.dll = ctypes.CDLL(str(path))
        p,i = ctypes.c_void_p,ctypes.c_int
        self.dll.hf_dequant.argtypes = [p,p,p,i,i,i,p]
        self.dll.hf_gemv.argtypes = [p,p,p,p,i,i,i,p]
        self.dll.hf_dequant.restype = self.dll.hf_gemv.restype = i
        self.has_expert_activation = hasattr(self.dll, 'hf_expert_activation')
        if self.has_expert_activation:
            self.dll.hf_expert_activation.argtypes = [p,p,p,i,i,ctypes.c_float,p]
            self.dll.hf_expert_activation.restype = i
        self.has_pointwise_norm = hasattr(self.dll, 'hf_rms_squared') and hasattr(self.dll, 'hf_rms_apply')
        if self.has_pointwise_norm:
            self.dll.hf_rms_squared.argtypes = [p,p,i,p]
            self.dll.hf_rms_squared.restype = i
            self.dll.hf_rms_apply.argtypes = [p,p,p,p,i,i,ctypes.c_float,i,p]
            self.dll.hf_rms_apply.restype = i
        self.has_rotary = hasattr(self.dll, 'hf_rotary')
        if self.has_rotary:
            self.dll.hf_rotary.argtypes = [p,p,p,p,i,i,i,i,i,i,i,i,i,i,i,p]
            self.dll.hf_rotary.restype = i
        self.has_grouped = hasattr(self.dll, 'hf_grouped_gemv')
        if self.has_grouped:
            self.dll.hf_grouped_gemv.argtypes = [p,p,p,i,i,i,i,i,p]
            self.dll.hf_grouped_gemv.restype = i
        self.has_grouped_gated = hasattr(self.dll, 'hf_grouped_gated')
        if self.has_grouped_gated:
            self.dll.hf_grouped_gated.argtypes = [p,p,p,i,i,i,i,i,ctypes.c_float,p]
            self.dll.hf_grouped_gated.restype = i
        self.has_ordered_sum = hasattr(self.dll, 'hf_ordered_sum')
        if self.has_ordered_sum:
            self.dll.hf_ordered_sum.argtypes = [p,p,p,p,i,i,i,p]
            self.dll.hf_ordered_sum.restype = i
        self.dll.hf_sinkhorn.argtypes = [p,p,p,p,p,p,i,i,ctypes.c_float,p]
        self.dll.hf_sinkhorn.restype = i
        # An already-loaded pre-KDA DLL remains usable during staged upgrades.
        self.has_kda = hasattr(self.dll, 'hf_kda')
        if self.has_kda:
            self.dll.hf_kda.argtypes = [p,p,p,p,p,p,p,i,i,i,p]
            self.dll.hf_kda.restype = i

    def shape(self, w, s, bits):
        t = self.torch
        if (not w.is_cuda or not s.is_cuda or w.device != s.device
                or not w.is_contiguous() or not s.is_contiguous() or w.ndim != 2):
            raise ValueError('quantized matrices must be contiguous CUDA tensors')
        n,k = w.shape
        if n < 1 or k < 1 or max(n,k) >= 2**31:
            raise ValueError('invalid quantized matrix dimensions')
        if bits == 4:
            k *= 2
            if (w.dtype not in (t.uint8,t.int8) or s.dtype not in (t.uint8,t.int8)
                    or s.numel()!=n*(k//32) or k%32 or k>=2**31):
                raise ValueError('invalid MXFP4 matrix/scales')
        elif bits == 8:
            if w.dtype != t.float8_e4m3fn or s.dtype != t.float32 or tuple(s.shape)!=((n+127)//128,(k+127)//128):
                raise ValueError('invalid FP8 matrix/scales (padded projections require segment decoding)')
        else:
            raise ValueError('unsupported quantization')
        return n,k

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError('HF CUDA kernel failed: %d'%code)

    def dequant(self, w, s, bits):
        n,k = self.shape(w,s,bits)
        with self.torch.cuda.device(w.device):
            y = self.torch.empty((n,k),device=w.device,dtype=self.torch.bfloat16)
            self.check(self.dll.hf_dequant(w.data_ptr(),s.data_ptr(),y.data_ptr(),n,k,bits,self.torch.cuda.current_stream().cuda_stream))
        return y

    def linear(self, x, w, s, bits):
        n,k = self.shape(w,s,bits)
        if not x.is_cuda or x.device != w.device or x.ndim < 1 or not x.numel():
            raise ValueError('quantized linear input must be nonempty and on the weight CUDA device')
        x = x.to(self.torch.bfloat16).contiguous()
        if x.shape[-1]!=k:
            raise ValueError('quantized linear input width mismatch')
        if x.numel()==k:
            y = x.new_empty(*x.shape[:-1],n)
            with self.torch.cuda.device(w.device):
                self.check(self.dll.hf_gemv(w.data_ptr(),s.data_ptr(),x.data_ptr(),y.data_ptr(),n,k,bits,self.torch.cuda.current_stream().cuda_stream))
            return y
        return self.torch.nn.functional.linear(x,self.dequant(w,s,bits))

    def grouped_linear(self, x, payloads, prefix):
        """Single-token expert GEMVs without concatenating encoded weights.

        ``payloads`` is the ordered list of resident expert dictionaries.
        ``x`` broadcasts [1,K] or supplies [E,K]; the result is BF16 [E,N].
        Arena leases must outlive all work queued on the current stream.
        The GPT-OSS bias keeps its separate BF16 rounding boundary.
        """
        t = self.torch
        if not self.has_grouped:
            raise RuntimeError('HF CUDA DLL lacks grouped GEMV; rebuild with scripts/build_hf.py')
        if not isinstance(payloads, (list, tuple)) or not 0 < len(payloads) <= 16:
            raise ValueError('grouped GEMV requires 1..16 resident expert payloads')
        if not x.is_cuda or x.ndim != 2 or x.shape[0] not in (1, len(payloads)):
            raise ValueError('grouped GEMV input must be CUDA [1,K] or [E,K]')
        pointers = []
        geometry = None
        for payload in payloads:
            if isinstance(payload, CachedExpertPayload):
                projection = self._cached_projection(payload, prefix)
                n, k, bits = projection.rows, projection.columns, projection.bits
                if geometry is None:
                    geometry = n, k, bits
                if (n, k, bits) != geometry or projection.device != x.device:
                    raise ValueError('grouped GEMV experts must share geometry, encoding and CUDA device')
                pointers.extend(projection.pointers)
                continue
            if prefix+'_blocks' in payload:
                w, s, bits = payload[prefix+'_blocks'], payload[prefix+'_scales'], 4
                bias = payload.get(prefix+'_bias')
            else:
                w = payload[prefix+'.weight']
                s = payload.get(prefix+'.weight_scale', payload.get(prefix+'.weight_scale_inv'))
                if s is None:
                    raise ValueError('grouped GEMV requires encoded expert scales')
                bits = 4 if w.dtype in (t.uint8, t.int8) else 8
                bias = payload.get(prefix+'.bias')
            if not w.is_contiguous():
                raise ValueError('grouped GEMV weights must be contiguous')
            w = w.reshape(w.shape[0], -1)
            n, k = self.shape(w, s, bits)
            if geometry is None:
                geometry = n, k, bits
            if (n, k, bits) != geometry or w.device != x.device:
                raise ValueError('grouped GEMV experts must share geometry, encoding and CUDA device')
            if bias is not None and (bias.device != x.device or bias.dtype != t.bfloat16
                    or tuple(bias.shape) != (n,) or not bias.is_contiguous()):
                raise ValueError('grouped GEMV bias must be contiguous BF16 CUDA [N]')
            pointers.extend((w.data_ptr(), s.data_ptr(), bias.data_ptr() if bias is not None else 0))
        n, k, bits = geometry
        if x.shape[-1] != k:
            raise ValueError('grouped GEMV input width mismatch')
        with t.cuda.device(x.device):
            x = x.to(t.bfloat16).contiguous()
            # CUDA copies this small table into the kernel launch arguments.
            # Avoid a separate tiny host-to-device transfer and pinned buffer.
            host_pointers = (ctypes.c_uint64*len(pointers))(*pointers)
            y = x.new_empty((len(payloads), n))
            self.check(self.dll.hf_grouped_gemv(host_pointers, x.data_ptr(), y.data_ptr(),
                len(payloads), n, k, bits, 0 if x.shape[0] == 1 else k,
                t.cuda.current_stream().cuda_stream))
        return y

    def _cached_projection(self, payload, prefix):
        def validate(raw):
            t = self.torch
            if prefix+'_blocks' in raw:
                w, s, bits = raw[prefix+'_blocks'], raw[prefix+'_scales'], 4
                bias = raw.get(prefix+'_bias')
            else:
                w = raw[prefix+'.weight']
                s = raw.get(prefix+'.weight_scale', raw.get(prefix+'.weight_scale_inv'))
                if s is None:
                    raise ValueError('grouped GEMV requires encoded expert scales')
                bits = 4 if w.dtype in (t.uint8, t.int8) else 8
                bias = raw.get(prefix+'.bias')
            if not w.is_contiguous():
                raise ValueError('grouped GEMV weights must be contiguous')
            w = w.reshape(w.shape[0], -1)
            n, k = self.shape(w, s, bits)
            if bias is not None and (bias.device != w.device or bias.dtype != t.bfloat16
                    or tuple(bias.shape) != (n,) or not bias.is_contiguous()):
                raise ValueError('grouped GEMV bias must be contiguous BF16 CUDA [N]')
            return ExpertProjection(n, k, bits, w.device,
                (w.data_ptr(), s.data_ptr(), bias.data_ptr() if bias is not None else 0))
        return payload.projection('cuda', prefix, validate)

    def grouped_gated_activation(self, x, payloads, architecture='gpt_oss', limit=7.0):
        """Exact single-token gate/up GEMVs and activation in one launch.

        Encoded expert slots stay independently leased by the caller. GPT-OSS
        supplies interleaved gate/up rows; MiMo/GLM supply separate projections.
        The output is contiguous BF16 [E, intermediate], with no projection
        temporaries. This optional path leaves grouped_linear unchanged.
        """
        t = self.torch
        kinds = {'gpt_oss': 0, 'mimo_v2': 1, 'minimax_m2': 1, 'glm5_next': 2}
        if not self.has_grouped_gated:
            raise RuntimeError('HF CUDA DLL lacks grouped gated activation; rebuild with scripts/build_hf.py')
        if architecture not in kinds or not math.isfinite(limit) or limit <= 0:
            raise ValueError('invalid grouped gated activation architecture or limit')
        if not isinstance(payloads, (list, tuple)) or not 0 < len(payloads) <= 16:
            raise ValueError('grouped gated activation requires 1..16 resident expert payloads')
        if not x.is_cuda or x.ndim != 2 or x.shape[0] != 1:
            raise ValueError('grouped gated activation input must be CUDA [1,K]')
        pointers, geometry = [], None
        prefixes = ('gate_up_proj',) if architecture == 'gpt_oss' else ('gate_proj', 'up_proj')
        for payload in payloads:
            expert_pointers = []
            for prefix in prefixes:
                if isinstance(payload, CachedExpertPayload):
                    projection = self._cached_projection(payload, prefix)
                    rows, k, bits = projection.rows, projection.columns, projection.bits
                    if architecture == 'gpt_oss' and rows % 2:
                        raise ValueError('GPT-OSS requires paired gate/up rows')
                    n = rows//2 if architecture == 'gpt_oss' else rows
                    if geometry is None:
                        geometry = n, k, bits
                    if (n, k, bits) != geometry or projection.device != x.device:
                        raise ValueError('grouped gated projections must share geometry, encoding and CUDA device')
                    expert_pointers.extend(projection.pointers)
                    continue
                if prefix+'_blocks' in payload:
                    w, s, bits = payload[prefix+'_blocks'], payload[prefix+'_scales'], 4
                    bias = payload.get(prefix+'_bias')
                else:
                    w = payload[prefix+'.weight']
                    s = payload.get(prefix+'.weight_scale', payload.get(prefix+'.weight_scale_inv'))
                    if s is None:
                        raise ValueError('grouped gated activation requires encoded expert scales')
                    bits = 4 if w.dtype in (t.uint8, t.int8) else 8
                    bias = payload.get(prefix+'.bias')
                if not w.is_contiguous():
                    raise ValueError('grouped gated activation weights must be contiguous')
                w = w.reshape(w.shape[0], -1)
                rows, k = self.shape(w, s, bits)
                if architecture == 'gpt_oss' and rows % 2:
                    raise ValueError('GPT-OSS requires paired gate/up rows')
                n = rows//2 if architecture == 'gpt_oss' else rows
                if geometry is None:
                    geometry = n, k, bits
                if (n, k, bits) != geometry or w.device != x.device:
                    raise ValueError('grouped gated projections must share geometry, encoding and CUDA device')
                if bias is not None and (bias.device != x.device or bias.dtype != t.bfloat16
                        or tuple(bias.shape) != (rows,) or not bias.is_contiguous()):
                    raise ValueError('grouped gated bias must be contiguous BF16 CUDA [N]')
                expert_pointers.extend((w.data_ptr(), s.data_ptr(), bias.data_ptr() if bias is not None else 0))
            pointers.extend(expert_pointers*2 if architecture == 'gpt_oss' else expert_pointers)
        n, k, bits = geometry
        if x.shape[-1] != k:
            raise ValueError('grouped gated activation input width mismatch')
        if len(payloads)*n >= 2**31:
            raise ValueError('grouped gated activation output is too large')
        with t.cuda.device(x.device):
            x = x.to(t.bfloat16).contiguous()
            host_pointers = (ctypes.c_uint64*len(pointers))(*pointers)
            result = x.new_empty((len(payloads), n))
            self.check(self.dll.hf_grouped_gated(host_pointers, x.data_ptr(), result.data_ptr(),
                len(payloads), n, k, bits, kinds[architecture], limit,
                t.cuda.current_stream().cuda_stream))
        return result

    def expert_activation(self, gate, up=None, architecture='gpt_oss', limit=7.0):
        """Fused expert activation with each original BF16 rounding boundary."""
        t = self.torch
        kinds = {'gpt_oss': 0, 'mimo_v2': 1, 'minimax_m2': 1, 'glm5_next': 2}
        if architecture not in kinds or not self.has_expert_activation:
            raise ValueError('unsupported fused expert activation')
        if (not gate.is_cuda or gate.dtype != t.bfloat16 or gate.ndim != 2
                or not gate.is_contiguous() or not gate.numel()
                or not math.isfinite(limit) or limit <= 0):
            raise ValueError('expert activation requires contiguous CUDA BF16 rows')
        if architecture == 'gpt_oss':
            if up is not None or gate.shape[1] % 2:
                raise ValueError('GPT-OSS activation requires interleaved gate/up pairs')
            shape = (gate.shape[0], gate.shape[1]//2)
        else:
            if (up is None or up.device != gate.device or up.dtype != gate.dtype
                    or up.shape != gate.shape or not up.is_contiguous()):
                raise ValueError('gate and up must have equal device, shape and BF16 dtype')
            shape = gate.shape
        count = math.prod(shape)
        if count >= 2**31:
            raise ValueError('activation is too large')
        with t.cuda.device(gate.device):
            result = t.empty(shape, device=gate.device, dtype=gate.dtype)
            self.check(self.dll.hf_expert_activation(gate.data_ptr(),up.data_ptr() if up is not None else 0,
                result.data_ptr(),count,kinds[architecture],limit,t.cuda.current_stream().cuda_stream))
        return result

    def rms_norm(self, x, weight, epsilon, scale_after_cast=False):
        """Exact existing mean reduction with fused surrounding BF16 operations.

        GPT-OSS applies weight in FP32 before its final cast. MiMo/GLM cast
        the normalized input first, then multiply by the BF16 norm weight.
        """
        t = self.torch
        if not self.has_pointwise_norm:
            raise RuntimeError('HF CUDA DLL lacks pointwise norm; rebuild with scripts/build_hf.py')
        if (not x.is_cuda or x.dtype != t.bfloat16 or not x.is_contiguous()
                or x.ndim < 1 or not 0 < x.numel() < 2**31
                or weight.device != x.device or weight.dtype != t.bfloat16
                or tuple(weight.shape) != (x.shape[-1],) or not weight.is_contiguous()
                or not math.isfinite(epsilon) or epsilon <= 0 or type(scale_after_cast) is not bool):
            raise ValueError('RMS norm requires contiguous CUDA BF16 input and BF16 [width] weight')
        with t.cuda.device(x.device):
            stream = t.cuda.current_stream().cuda_stream
            squared = t.empty(x.shape, dtype=t.float32, device=x.device)
            self.check(self.dll.hf_rms_squared(x.data_ptr(), squared.data_ptr(), x.numel(), stream))
            means = squared.mean(-1, keepdim=True)
            result = t.empty_like(x)
            self.check(self.dll.hf_rms_apply(x.data_ptr(), weight.data_ptr(), means.data_ptr(),
                result.data_ptr(), x.numel(), x.shape[-1], epsilon, int(scale_after_cast), stream))
        return result

    def rotary(self, x, cos, sin, architecture='gpt_oss'):
        """RoPE with original BF16 multiply/add boundaries and strided input.

        GPT-OSS uses [T,H,D] and [T,D/2] phases. MiMo uses [H,T,D]
        and [1,T,R] phases, and may rotate only the first R channels.
        """
        t = self.torch
        if not self.has_rotary:
            raise RuntimeError('HF CUDA DLL lacks rotary; rebuild with scripts/build_hf.py')
        if architecture not in ('gpt_oss', 'mimo_v2'):
            raise ValueError('unsupported rotary architecture')
        head_major = architecture == 'mimo_v2'
        if (not x.is_cuda or x.dtype != t.bfloat16 or x.ndim != 3 or not 0 < x.numel() < 2**31
                or any(stride < 0 or stride >= 2**31 for stride in x.stride())
                or cos.device != x.device or sin.device != x.device or cos.dtype != sin.dtype
                or cos.dtype not in (t.bfloat16, t.float32) or cos.shape != sin.shape
                or not cos.is_contiguous() or not sin.is_contiguous()):
            raise ValueError('rotary requires BF16 CUDA [T,H,D]/[H,T,D] and contiguous matching phases')
        tokens = x.shape[1 if head_major else 0]
        if ((head_major and (cos.ndim != 3 or tuple(cos.shape[:2]) != (1, tokens)))
                or (not head_major and (cos.ndim != 2 or cos.shape[0] != tokens))):
            raise ValueError('rotary phase shape does not match token axis')
        width = cos.shape[-1]
        rotary = width if head_major else width*2
        if not 0 < rotary <= x.shape[-1] or rotary % 2 or (not head_major and rotary != x.shape[-1]):
            raise ValueError('invalid rotary width')
        with t.cuda.device(x.device):
            result = t.empty(x.shape, dtype=x.dtype, device=x.device)
            self.check(self.dll.hf_rotary(x.data_ptr(), cos.data_ptr(), sin.data_ptr(), result.data_ptr(),
                x.numel(), x.shape[1], x.shape[2], rotary, width, *x.stride(), int(head_major),
                int(head_major), int(cos.dtype == t.float32), t.cuda.current_stream().cuda_stream))
        return result


    def ordered_weighted_sum(self, projected, weights, ranks, mode='fp32'):
        """Ordered single-token expert aggregation, preserving BF16 boundaries.

        MiMo ``fp32`` rounds only the final sum to BF16. GLM ``bf16_step``
        rounds each weighted expert result and each running addition to BF16.
        Ranks map the rows of ``projected`` to the original GPU router slots.
        """
        t = self.torch
        if not self.has_ordered_sum:
            raise RuntimeError('HF CUDA DLL lacks ordered sum; rebuild with scripts/build_hf.py')
        if (projected.ndim != 2 or not 0 < projected.shape[0] <= 16
                or not 0 < projected.shape[1] < 2**31 or projected.dtype != t.bfloat16
                or tuple(weights.shape) != (1, projected.shape[0]) or weights.dtype != t.float32
                or any(not value.is_cuda or value.device != projected.device or not value.is_contiguous()
                       for value in (projected, weights))):
            raise ValueError('ordered sum requires contiguous CUDA BF16 [E,H] and FP32 [1,E]')
        experts, width = projected.shape
        if (not isinstance(ranks, (list, tuple)) or len(ranks) != experts
                or any(type(rank) is not int for rank in ranks) or sorted(ranks) != list(range(experts))):
            raise ValueError('ordered sum ranks must be a permutation of expert slots')
        if mode not in ('fp32', 'bf16_step'):
            raise ValueError('ordered sum mode must be fp32 or bf16_step')
        with t.cuda.device(projected.device):
            rank_indices = (ctypes.c_int*experts)(*ranks)
            output = projected.new_empty((1, width))
            self.check(self.dll.hf_ordered_sum(projected.data_ptr(), weights.data_ptr(), rank_indices,
                output.data_ptr(), experts, width, int(mode == 'bf16_step'),
                t.cuda.current_stream().cuda_stream))
        return output

    def sinkhorn(self, mixes, scale, base, iters=20, eps=1e-6):
        """GLM/DeepSeek hc=4 coefficients; all math/output stays FP32."""
        t = self.torch
        if (mixes.ndim != 2 or mixes.shape[1] != 24 or not 0 < mixes.shape[0] < 2**31
                or tuple(scale.shape) != (3,) or tuple(base.shape) != (24,)
                or any(not v.is_cuda or v.device != mixes.device or v.dtype != t.float32
                       or not v.is_contiguous() for v in (mixes, scale, base))):
            raise ValueError('Sinkhorn requires contiguous FP32 CUDA [rows,24], [3], [24] tensors')
        if type(iters) is not int or not 1 <= iters <= 1024 or not math.isfinite(eps) or eps <= 0:
            raise ValueError('invalid Sinkhorn iteration count or epsilon')
        with t.cuda.device(mixes.device):
            pre = mixes.new_empty((mixes.shape[0], 4))
            post = t.empty_like(pre)
            comb = mixes.new_empty((mixes.shape[0], 4, 4))
            self.check(self.dll.hf_sinkhorn(mixes.data_ptr(), scale.data_ptr(), base.data_ptr(),
                pre.data_ptr(), post.data_ptr(), comb.data_ptr(), mixes.shape[0], iters, eps,
                t.cuda.current_stream().cuda_stream))
        return pre, post, comb

    def kda(self, query, key, value, log_decay, beta, state):
        """FP32 GLM recurrence; normalized inputs, state and work stay bounded.

        Updates the caller-owned FP32 state in place and returns query-dtype
        outputs. Q/K normalization matches the Torch reference, including eps
        inside sqrt; the native kernel only fuses the sequential recurrence.
        """
        t = self.torch
        values = (query, key, value, log_decay, beta, state)
        if (query.ndim != 3 or query.shape[-1] not in (2, 4, 8, 16, 32, 64, 128)
                or not 0 < query.shape[0] < 2**31 or not 0 < query.shape[1] <= 65535
                or query.dtype not in (t.bfloat16, t.float32)
                or key.shape != query.shape or value.shape != query.shape
                or key.dtype != query.dtype or value.dtype != query.dtype
                or log_decay.shape != query.shape or tuple(beta.shape) != tuple(query.shape[:2])
                or tuple(state.shape) != (query.shape[1], query.shape[2], query.shape[2])
                or state.dtype != t.float32 or log_decay.dtype != t.float32
                or beta.dtype not in (t.bfloat16, t.float32)
                or any(not x.is_cuda or x.device != query.device for x in values)
                or not state.is_contiguous()):
            raise ValueError('KDA requires CUDA [T,H,D] inputs, [T,H] beta and contiguous FP32 [H,D,D] state')
        if not self.has_kda:
            raise RuntimeError('HF CUDA DLL does not include KDA; rebuild with scripts/build_hf.py')
        with t.cuda.device(query.device):
            q, k = query.float(), key.float()
            q = q / t.sqrt(q.square().sum(-1, keepdim=True) + 1e-6)
            k = k / t.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
            q = (q * (q.shape[-1] ** -0.5)).contiguous()
            k = k.contiguous()
            v, g, b = value.float().contiguous(), log_decay.contiguous(), beta.float().contiguous()
            output = t.empty_like(q)
            self.check(self.dll.hf_kda(q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), b.data_ptr(),
                state.data_ptr(), output.data_ptr(), query.shape[0], query.shape[1], query.shape[2],
                t.cuda.current_stream().cuda_stream))
            return output.to(query.dtype)
