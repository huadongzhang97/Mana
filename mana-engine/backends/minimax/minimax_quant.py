"""Native GGML reference decoding and CUDA operations on original GGUF bytes."""
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
import math
from contextlib import contextmanager
from pathlib import Path

from mana_engine.adapters.minimax.gguf_weights import FORMATS


class QuantKernels:
    def __init__(self, torch, threads=16):
        self.torch, self.threads = torch, threads
        cpu = native_artifact_path('build/minimax/quant_cpu.dll')
        gpu = native_artifact_path('build/minimax/quant_cuda.dll')
        if not cpu.is_file() or not gpu.is_file():
            raise RuntimeError('MiniMax kernels missing; run python scripts/build_minimax.py')
        self.cpu = ctypes.CDLL(str(cpu))
        self.gpu = ctypes.CDLL(str(gpu))
        I, P = ctypes.c_int, ctypes.c_void_p
        self.cpu.tm_init()
        self.cpu.tm_dequant.argtypes = [I,P,P,I,I,I]
        self.cpu.tm_gemv.argtypes = [I,P,P,P,I,I,I]
        self.gpu.tm_cuda_dequant.argtypes = [I,P,P,ctypes.c_int64,P]
        self.gpu.tm_cuda_gemv.argtypes = [I,P,P,P,I,I,I,P]
        # Old builds remain usable until verification is explicitly enabled.
        self._gemv_rows = getattr(self.gpu, 'tm_cuda_gemv_rows', None)
        if self._gemv_rows is not None:
            self._gemv_rows.argtypes = [I,P,P,P,I,I,I,I,P]
            self._gemv_rows.restype = I
        self.verify_rows = 0
        self.verify_row_calls = self.verify_rows_processed = 0
        self.gpu.tm_cuda_moe_host.argtypes = [P,P,ctypes.c_int64,P,P,P,I,I,I,I,I,I,P]
        self._moe_rows = getattr(self.gpu, 'tm_cuda_moe_rows_host', None)
        if self._moe_rows is not None:
            self._moe_rows.argtypes = [P,P,ctypes.c_int64,P,P,P,I,I,I,I,I,I,I,P]
            self._moe_rows.restype = I
        self.verify_expert_calls = self.verify_expert_routes = 0
        self.gpu.tm_cuda_rms_apply.argtypes = [P,P,P,P,I,I,ctypes.c_float,P]
        self.gpu.tm_cuda_rope.argtypes = [P,P,P,P,I,I,I,I,P]

    def set_verify_rows(self, max_rows=16):
        """Opt into small-row quantized verification; return the previous limit."""
        if type(max_rows) is not int or (max_rows != 0 and not 2 <= max_rows <= 16):
            raise ValueError('verification rows must be 0 or an integer in 2..16')
        if max_rows and self._gemv_rows is None:
            raise RuntimeError('MiniMax verification kernels missing; rebuild with python scripts/build_minimax.py')
        previous = self.verify_rows
        self.verify_rows = max_rows
        return previous

    @contextmanager
    def verification_rows(self, max_rows=16):
        """Scope the opt-in to verification, retaining ordinary prefill behavior."""
        previous = self.set_verify_rows(max_rows)
        try:
            yield self
        finally:
            self.verify_rows = previous

    def rms_norm(self,x,weight,eps):
        t=self.torch
        if (x.ndim!=2 or x.dtype!=t.float32 or not x.is_cuda or not x.is_contiguous()
                or weight.dtype!=t.float32 or weight.numel()!=x.shape[-1] or not weight.is_contiguous()
                or weight.device!=x.device):raise ValueError('invalid RMS normalization inputs')
        variance=x.square().mean(-1,keepdim=True)
        out=t.empty_like(x)
        code=self.gpu.tm_cuda_rms_apply(x.data_ptr(),variance.data_ptr(),weight.data_ptr(),out.data_ptr(),
            *x.shape,eps,t.cuda.current_stream().cuda_stream)
        if code:raise RuntimeError('MiniMax RMS normalization failed: %d'%code)
        return out

    def rope(self,x,cos,sin,rotary):
        t=self.torch
        if (x.ndim!=3 or x.dtype!=t.float32 or not x.is_cuda or not x.is_contiguous()
                or rotary<2 or rotary>x.shape[-1] or rotary%2
                or any(v.dtype!=t.float32 or v.device!=x.device or not v.is_contiguous()
                       or v.numel()!=x.shape[0]*rotary//2 for v in (cos,sin))):
            raise ValueError('invalid partial RoPE inputs')
        out=t.empty_like(x)
        code=self.gpu.tm_cuda_rope(x.data_ptr(),cos.data_ptr(),sin.data_ptr(),out.data_ptr(),
            *x.shape,rotary,t.cuda.current_stream().cuda_stream)
        if code:raise RuntimeError('MiniMax partial RoPE failed: %d'%code)
        return out

    def experts(self,arena,slots,block,x):
        torch=self.torch
        gate,up,down=block.tensors
        if (int(gate.quantization.storage_dtype)!=12 or int(up.quantization.storage_dtype)!=12
                or x.shape[0]!=1 or not x.is_contiguous() or not 1<=len(slots)<=8
                or any(s<0 or s>=arena.shape[0] for s in slots)):
            raise ValueError('fused decode requires Q4_K gate/up and one position')
        f,h=gate.shape
        indices=(ctypes.c_int64*len(slots))(*slots)
        mid=torch.empty((len(slots),f),dtype=torch.float32,device='cuda')
        out=torch.empty((len(slots),h),dtype=torch.float32,device='cuda')
        code=self.gpu.tm_cuda_moe_host(arena.data_ptr(),indices,arena.shape[1],x.data_ptr(),
            mid.data_ptr(),out.data_ptr(),h,f,len(slots),int(down.quantization.storage_dtype),
            gate.nbytes,gate.nbytes+up.nbytes,torch.cuda.current_stream().cuda_stream)
        if code:raise RuntimeError('fused MiniMax expert kernel failed: %d' % code)
        return out

    def experts_rows(self, arena, slots, block, x):
        """Fused expert outputs for token-major flat slots: [M, topk, hidden].

        Every slot lease must stay live until this stream completes. Slot IDs
        may repeat across tokens; weights and original fused SwiGLU arithmetic
        are unchanged. This method does not combine outputs with route weights.
        """
        torch = self.torch
        if self._moe_rows is None:
            raise RuntimeError('MiniMax multi-row expert kernels missing; rebuild native kernels')
        gate, up, down = block.tensors
        if (x.ndim != 2 or not x.is_cuda or x.dtype != torch.float32 or not x.is_contiguous()
                or not 1 <= x.shape[0] <= 8 or arena.ndim != 2 or not arena.is_cuda
                or arena.dtype != torch.uint8 or not arena.is_contiguous() or arena.device != x.device
                or int(gate.quantization.storage_dtype) != 12 or int(up.quantization.storage_dtype) != 12
                or int(down.quantization.storage_dtype) not in (12, 13, 14)):
            raise ValueError('multi-row experts require CUDA F32 inputs and Q4_K gate/up')
        rows = x.shape[0]
        topk, remainder = divmod(len(slots), rows)
        if (remainder or not 1 <= topk <= 8
                or any(type(slot) is not int or slot < 0 or slot >= arena.shape[0] for slot in slots)):
            raise ValueError('expert slots must be valid token-major rows with 1..8 routes each')
        f, h = gate.shape
        down_type = int(down.quantization.storage_dtype)
        gate_bytes = f * h // 256 * 144
        down_bytes = f * h // 256 * FORMATS[down_type][1]
        if (h % 256 or f % 256 or h != x.shape[1] or up.shape != gate.shape or down.shape != (h, f)
                or gate.nbytes != gate_bytes or up.nbytes != gate_bytes or down.nbytes != down_bytes
                or arena.shape[1] < gate_bytes * 2 + down_bytes):
            raise ValueError('incompatible multi-row expert tensor shapes or arena stride')
        indices = (ctypes.c_int64 * len(slots))(*slots)
        mid = torch.empty((len(slots), f), dtype=torch.float32, device=x.device)
        out = torch.empty((rows, topk, h), dtype=torch.float32, device=x.device)
        code = self._moe_rows(arena.data_ptr(), indices, arena.shape[1], x.data_ptr(),
            mid.data_ptr(), out.data_ptr(), h, f, rows, topk, down_type,
            gate.nbytes, gate.nbytes + up.nbytes, torch.cuda.current_stream().cuda_stream)
        if code:
            raise RuntimeError('fused MiniMax multi-row expert kernel failed: %d' % code)
        self.verify_expert_calls += 1
        self.verify_expert_routes += len(slots)
        return out

    def dequant(self, data, shape, qtype):
        torch = self.torch
        if qtype not in FORMATS or data.dtype != torch.uint8 or not data.is_contiguous():
            raise ValueError('invalid quantized buffer')
        if data.numel() != math.prod(shape)//FORMATS[qtype][0]*FORMATS[qtype][1]:
            raise ValueError('quantized buffer size mismatch')
        out = torch.empty(shape, device=data.device, dtype=torch.float32)
        if data.is_cuda:
            code = self.gpu.tm_cuda_dequant(qtype,data.data_ptr(),out.data_ptr(),out.numel(),torch.cuda.current_stream().cuda_stream)
        else:
            code = self.cpu.tm_dequant(qtype,data.data_ptr(),out.data_ptr(),math.prod(shape[:-1]),shape[-1],self.threads)
        if code:
            raise RuntimeError('GGUF dequant failed: %d' % code)
        return out

    def linear(self, x, data, shape, qtype):
        torch = self.torch
        if len(shape)!=2 or x.shape[-1]!=shape[1] or x.dtype!=torch.float32 or not x.is_contiguous():
            raise ValueError('invalid quantized linear input')
        if x.device != data.device:
            raise ValueError('weights and inputs must be on the same device')
        if x.shape[0] != 1:
            if x.is_cuda and x.ndim == 2 and 2 <= x.shape[0] <= self.verify_rows:
                if self._gemv_rows is None:
                    raise RuntimeError('MiniMax verification kernels missing; rebuild native kernels')
                if (qtype not in FORMATS or data.dtype != torch.uint8 or not data.is_contiguous()
                        or shape[0] < 1 or shape[1] % FORMATS[qtype][0]
                        or data.numel() != math.prod(shape) // FORMATS[qtype][0] * FORMATS[qtype][1]):
                    raise ValueError('invalid quantized verification weights')
                out = torch.empty((x.shape[0], shape[0]), dtype=torch.float32, device=x.device)
                stride = shape[1] // FORMATS[qtype][0] * FORMATS[qtype][1]
                code = self._gemv_rows(qtype, data.data_ptr(), x.data_ptr(), out.data_ptr(),
                    *shape, stride, x.shape[0], torch.cuda.current_stream().cuda_stream)
                if code:
                    raise RuntimeError('GGUF verification GEMV failed: %d' % code)
                self.verify_row_calls += 1
                self.verify_rows_processed += x.shape[0]
                return out
            return torch.nn.functional.linear(x, self.dequant(data, shape, qtype))
        out = torch.empty((1,shape[0]),dtype=torch.float32,device=x.device)
        if x.is_cuda:
            stride = shape[1]//FORMATS[qtype][0]*FORMATS[qtype][1]
            code=self.gpu.tm_cuda_gemv(qtype,data.data_ptr(),x.data_ptr(),out.data_ptr(),*shape,stride,torch.cuda.current_stream().cuda_stream)
        else:
            code=self.cpu.tm_gemv(qtype,data.data_ptr(),x.data_ptr(),out.data_ptr(),*shape,self.threads)
        if code:
            raise RuntimeError('GGUF GEMV failed: %d' % code)
        return out
