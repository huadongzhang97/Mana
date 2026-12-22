"""CPU FFNs that consume the original HF MXFP4/FP8 expert payloads.

The caller owns host arena leases through compute(). No CUDA is used here and
no complete matrix is expanded. All intermediate projection boundaries remain
BF16; FP32 FMA lane/reduction ordering follows native/hf/quant.cu.
"""
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
import math
import os
import threading
from pathlib import Path
from mana_engine.backends.shared.hf_expert_descriptor import CachedExpertPayload, ExpertProjection


# Each CPU team DLL has one native executor. All Python owners must share its
# configuration and hold a strong library reference until the last drained close.
_TEAM_LOCK = threading.RLock()
_TEAM_OWNERS = {}


def _acquire_team(lib, threads):
    p, i = ctypes.c_void_p, ctypes.c_int
    for name, signature in (
            ('hf_cpu_team_configure', [i, i, i, i]),
            ('hf_cpu_team_diagnostics', [i]),
            ('hf_cpu_team_close', []),
            ('hf_cpu_team_stats', [p, i, i])):
        fn = getattr(lib, name, None)
        if fn is None:
            raise RuntimeError('CPU team library is missing '+name+'; rebuild scripts/build_hf_cpu_team.py')
        fn.argtypes, fn.restype = signature, i
    key, configuration = int(lib._handle), (threads, 0, 1, 64)
    with _TEAM_LOCK:
        entry = _TEAM_OWNERS.get(key)
        if entry is not None:
            if entry['configuration'] != configuration:
                raise RuntimeError('Live CPU team owners require matching thread/configuration settings')
            entry['owners'] += 1
        else:
            if lib.hf_cpu_team_configure(1, 0, 1, 64) or lib.hf_cpu_team_diagnostics(0):
                raise RuntimeError('CPU team configuration failed; an unmanaged caller may still be active')
            _TEAM_OWNERS[key] = dict(library=lib, configuration=configuration, owners=1)
    return key


def _release_team(key):
    with _TEAM_LOCK:
        entry = _TEAM_OWNERS.get(key)
        if entry is None or entry['owners'] < 1:
            raise RuntimeError('Invalid CPU team ownership')
        if entry['owners'] > 1:
            entry['owners'] -= 1
            return
        code = entry['library'].hf_cpu_team_close()
        if code:
            # Keep both ownership and DLL alive for an explicit drained retry.
            raise RuntimeError('CPU team close requires drained model/store work (status %d)' % code)
        del _TEAM_OWNERS[key]


def borrow_cpu_executor(store, torch=None):
    """Borrow a real weight-store owner, or retain the legacy adapter contract.

    Small independent adapters/tests may supply only cpu_threads/torch. Their
    previous standalone OpenMP constructor remains supported; no team lifetime
    is introduced without the explicit real-store configuration API.
    """
    getter = getattr(store, 'get_cpu_executor', None)
    if callable(getter):
        return getter()
    return HFCpuExperts(store.torch if torch is None else torch, threads=store.cpu_threads)


class HFCpuExperts:
    def __init__(self, torch, threads=16, library_path=None, *, execution='openmp'):
        if type(threads) is not int or not 1 <= threads <= 256:
            raise ValueError('CPU expert threads must be an integer in 1..256')
        if execution not in ('openmp', 'team'):
            raise ValueError('CPU expert execution must be openmp or team')
        if torch.backends.cpu.get_cpu_capability() not in ('AVX2','AVX512'):
            raise RuntimeError('HF CPU experts require AVX2 and FMA')
        self.torch, self.threads = torch, threads
        self.execution, self.closed, self._team_owner = execution, False, None
        filename = ('hf_cpu_team.dll' if execution == 'team' else 'hf_cpu.dll') if os.name == 'nt' else (
            'libhf_cpu_team.so' if execution == 'team' else 'libhf_cpu.so')
        path = (Path(library_path) if library_path is not None else
                project_path('build/hf')/filename)
        if not path.exists():
            builder = 'build_hf_cpu_team.py' if execution == 'team' else 'build_hf_cpu.py'
            raise RuntimeError('HF CPU expert library is missing; run python scripts/'+builder)
        self.library_path = str(path.resolve())
        self.lib=ctypes.CDLL(str(path))
        self.lib.hf_cpu_abi.restype=self.lib.hf_cpu_supported.restype=ctypes.c_int
        if self.lib.hf_cpu_abi()!=1:
            raise RuntimeError('unsupported HF CPU expert ABI')
        if not self.lib.hf_cpu_supported():
            raise RuntimeError('HF CPU library is incompatible with this CPU or OS vector state. Rebuild with mana-engine setup.')
        p,i=ctypes.c_void_p,ctypes.c_int
        self.lib.hf_cpu_ffn.argtypes=[p,p,p,i,i,i,i,i,ctypes.c_float,i]
        self.lib.hf_cpu_ffn.restype=i
        self.lib.hf_cpu_gemv.argtypes=[p,p,p,p,i,i,i,i]
        self.lib.hf_cpu_gemv.restype=i
        self.has_rows = hasattr(self.lib, 'hf_cpu_ffn_rows')
        if self.has_rows:
            self.lib.hf_cpu_ffn_rows.argtypes=[p,p,p,i,i,i,i,i,ctypes.c_float,i]
            self.lib.hf_cpu_ffn_rows.restype=i
        if execution == 'team':
            self._team_owner = _acquire_team(self.lib, threads)

    def close(self):
        """Release a drained owner; native consumers must stop before this call."""
        if self.closed:
            return
        if self._team_owner is not None:
            _release_team(self._team_owner)
            self._team_owner = None
        self.closed = True

    def _ensure_open(self):
        if self.closed:
            raise RuntimeError('HF CPU expert executor is closed')

    def team_stats(self):
        self._ensure_open()
        if self._team_owner is None:
            return {}
        values = (ctypes.c_uint64*16)()
        self._check(self.lib.hf_cpu_team_stats(values, 16, 0))
        names = ('calls', 'gate_wall_ns', 'down_wall_ns', 'gate_work_sum_ns',
            'down_work_sum_ns', 'gate_work_max_sum_ns', 'down_work_max_sum_ns',
            'master_gate_wait_ns', 'master_down_wait_ns', 'setup_ns', 'threads',
            'physical_pin', 'dynamic_rows', 'chunk_rows', 'scratch_bytes', 'reference_fallback_calls')
        return dict(zip(names, values))

    def _shape(self, weight, scale, bits):
        t=self.torch
        if (weight.device.type!='cpu' or scale.device.type!='cpu' or weight.ndim!=2
                or not weight.is_contiguous() or not scale.is_contiguous()):
            raise ValueError('CPU expert matrices/scales must be contiguous CPU tensors')
        rows,columns=weight.shape
        if not 0<rows<2**30 or not 0<columns<2**30:
            raise ValueError('invalid CPU expert matrix dimensions')
        if bits==4:
            columns*=2
            if (weight.dtype not in (t.uint8,t.int8) or scale.dtype not in (t.uint8,t.int8)
                    or columns%32 or scale.numel()!=rows*(columns//32)):
                raise ValueError('invalid CPU MXFP4/E8M0 encoding')
        elif bits==8:
            if (weight.dtype!=t.float8_e4m3fn or scale.dtype!=t.float32 or columns%32
                    or tuple(scale.shape)!=((rows+127)//128,(columns+127)//128)):
                raise ValueError('invalid CPU block-FP8 encoding')
        else:
            raise ValueError('unsupported CPU expert encoding')
        return rows,columns

    def _matrix(self, payload, prefix):
        t=self.torch
        if prefix+'_blocks' in payload:
            weight,scale,bits=payload[prefix+'_blocks'],payload[prefix+'_scales'],4
            bias=payload.get(prefix+'_bias')
        else:
            weight=payload[prefix+'.weight']
            scale=payload.get(prefix+'.weight_scale',payload.get(prefix+'.weight_scale_inv'))
            if scale is None:
                raise ValueError('CPU experts require original encoded scales')
            bits=4 if weight.dtype in (t.uint8,t.int8) else 8
            bias=payload.get(prefix+'.bias')
        if weight.ndim<2 or not weight.is_contiguous():
            raise ValueError('CPU expert weight must be contiguous with at least two dimensions')
        weight=weight.reshape(weight.shape[0],-1)
        rows,columns=self._shape(weight,scale,bits)
        if bias is not None and (bias.device.type!='cpu' or bias.dtype!=t.bfloat16
                or tuple(bias.shape)!=(rows,) or not bias.is_contiguous()):
            raise ValueError('CPU expert bias must be contiguous BF16 [N]')
        return weight,scale,bias,rows,columns,bits

    def _input(self, x, width):
        if (x.device.type!='cpu' or x.dtype!=self.torch.bfloat16
                or tuple(x.shape)!=(1,width) or not x.is_contiguous()):
            raise ValueError('CPU expert input must be contiguous CPU BF16 [1,H]')

    def _cached_projection(self, payload, prefix):
        def validate(raw):
            weight,scale,bias,rows,columns,bits=self._matrix(raw,prefix)
            return ExpertProjection(rows,columns,bits,weight.device,
                (weight.data_ptr(),scale.data_ptr(),bias.data_ptr() if bias is not None else 0))
        return payload.projection('cpu',prefix,validate)

    @staticmethod
    def _check(code):
        if code:
            raise RuntimeError('HF CPU expert kernel failed with code %d'%code)

    def linear(self, x, weight, scale, bits):
        """Projection-only entry point for independent encoding/lane validation."""
        self._ensure_open()
        rows,columns=self._shape(weight,scale,bits)
        self._input(x,columns)
        out=self.torch.empty((1,rows),dtype=self.torch.bfloat16,device='cpu')
        self._check(self.lib.hf_cpu_gemv(weight.data_ptr(),scale.data_ptr(),x.data_ptr(),out.data_ptr(),
                                       rows,columns,bits,self.threads))
        return out

    def compute(self, x, payloads, architecture, swiglu_limit=7.0, *, out=None):
        """Return CPU BF16 [experts,H]; route weighting belongs to the adapter.

        Optional ``out`` is a caller-owned contiguous CPU BF16 [E,H] buffer,
        including pinned memory. It is filled synchronously and returned by
        identity. The caller must finish any asynchronous consumer of ``out``
        before reusing it for another computation.
        """
        self._ensure_open()
        architectures={'gpt_oss':0,'mimo_v2':1,'minimax_m2':1,'mimo':1,'glm5_next':2,'glm_flash':2}
        if architecture not in architectures:
            raise ValueError('unsupported CPU expert architecture')
        code=architectures[architecture]
        if not math.isfinite(swiglu_limit) or swiglu_limit<=0:
            raise ValueError('CPU expert SwiGLU limit must be positive and finite')
        if not isinstance(payloads,(list,tuple)) or not 0<len(payloads)<=16:
            raise ValueError('CPU FFN requires 1..16 expert payloads')
        pointers=[]
        geometry=None
        for payload in payloads:
            if isinstance(payload,CachedExpertPayload):
                gate=self._cached_projection(payload,'gate_up_proj' if code==0 else 'gate_proj')
                up=gate if code==0 else self._cached_projection(payload,'up_proj')
                down=self._cached_projection(payload,'down_proj')
                hidden,intermediate,bits=gate.columns,down.columns,gate.bits
                if (gate.rows!=(2 if code==0 else 1)*intermediate
                        or (up.rows,up.columns,up.bits)!=(gate.rows,gate.columns,gate.bits)
                        or down.rows!=hidden or down.bits!=bits or intermediate%32
                        or len(payloads)*max(hidden,intermediate)>=2**31):
                    raise ValueError('incompatible CPU expert FFN geometry/encoding')
                current=hidden,intermediate,bits
                if geometry is not None and current!=geometry:
                    raise ValueError('CPU expert group must share FFN geometry/encoding')
                geometry=current
                for projection in (gate,up,down):
                    pointers.extend(projection.pointers)
                continue
            gate=self._matrix(payload,'gate_up_proj' if code==0 else 'gate_proj')
            up=gate if code==0 else self._matrix(payload,'up_proj')
            down=self._matrix(payload,'down_proj')
            hidden,intermediate,bits=gate[4],down[4],gate[5]
            if (gate[3]!=(2 if code==0 else 1)*intermediate or up[3:]!=gate[3:]
                    or down[3]!=hidden or down[5]!=bits or intermediate%32
                    or len(payloads)*max(hidden,intermediate)>=2**31):
                raise ValueError('incompatible CPU expert FFN geometry/encoding')
            current=hidden,intermediate,bits
            if geometry is not None and current!=geometry:
                raise ValueError('CPU expert group must share FFN geometry/encoding')
            geometry=current
            for weight,scale,bias,_,_,_ in (gate,up,down):
                pointers.extend((weight.data_ptr(),scale.data_ptr(),bias.data_ptr() if bias is not None else 0))
        hidden,intermediate,bits=geometry
        self._input(x,hidden)
        if out is None:
            output=self.torch.empty((len(payloads),hidden),dtype=self.torch.bfloat16,device='cpu')
        else:
            if (not isinstance(out,self.torch.Tensor) or out.device.type!='cpu'
                    or out.dtype!=self.torch.bfloat16 or tuple(out.shape)!=(len(payloads),hidden)
                    or not out.is_contiguous()):
                raise ValueError('CPU FFN out must be contiguous CPU BF16 [E,H]')
            output=out
        table=(ctypes.c_uint64*len(pointers))(*pointers)
        self._check(self.lib.hf_cpu_ffn(table,x.data_ptr(),output.data_ptr(),len(payloads),hidden,
                                      intermediate,bits,code,float(swiglu_limit),self.threads))
        return output

    def compute_rows(self, x, payload, architecture, swiglu_limit=7.0, *, out=None):
        """One encoded expert over 1..1024 BF16 CPU rows, without expansion.

        Four selected rows share weight/scales decoding. Each row keeps the
        single-row kernel's FMA tree, BF16 projection/bias boundaries and
        activation; this changes scheduling rather than model encoding/math.
        The caller retains the original bounded host lease through this call.
        """
        self._ensure_open()
        if not self.has_rows:
            raise RuntimeError('HF batched CPU experts require rebuilding scripts/build_hf_cpu.py')
        architectures={'gpt_oss':0,'mimo_v2':1,'minimax_m2':1,'mimo':1,'glm5_next':2,'glm_flash':2}
        if architecture not in architectures:
            raise ValueError('unsupported CPU expert architecture')
        code=architectures[architecture]
        if not math.isfinite(swiglu_limit) or swiglu_limit<=0:
            raise ValueError('CPU expert SwiGLU limit must be positive and finite')
        def projection(prefix):
            if isinstance(payload,CachedExpertPayload):
                return self._cached_projection(payload,prefix)
            weight,scale,bias,rows,columns,bits=self._matrix(payload,prefix)
            return ExpertProjection(rows,columns,bits,weight.device,
                (weight.data_ptr(),scale.data_ptr(),bias.data_ptr() if bias is not None else 0))
        gate=projection('gate_up_proj' if code==0 else 'gate_proj')
        up=gate if code==0 else projection('up_proj')
        down=projection('down_proj')
        hidden,intermediate,bits=gate.columns,down.columns,gate.bits
        if (gate.rows!=(2 if code==0 else 1)*intermediate
                or (up.rows,up.columns,up.bits)!=(gate.rows,gate.columns,gate.bits)
                or down.rows!=hidden or down.bits!=bits or intermediate%32):
            raise ValueError('incompatible CPU expert FFN geometry/encoding')
        t=self.torch
        if (not isinstance(x,t.Tensor) or x.device.type!='cpu' or x.dtype!=t.bfloat16
                or x.ndim!=2 or not 1<=x.shape[0]<=1024 or x.shape[1]!=hidden
                or not x.is_contiguous() or x.shape[0]*max(hidden,intermediate)>=2**31):
            raise ValueError('CPU expert rows input must be contiguous CPU BF16 [1..1024,H]')
        if out is None:
            output=t.empty(x.shape,dtype=t.bfloat16,device='cpu')
        else:
            if (not isinstance(out,t.Tensor) or out.device.type!='cpu' or out.dtype!=t.bfloat16
                    or tuple(out.shape)!=tuple(x.shape) or not out.is_contiguous()):
                raise ValueError('CPU FFN rows out must be contiguous CPU BF16 [rows,H]')
            output=out
        pointers=gate.pointers+up.pointers+down.pointers
        table=(ctypes.c_uint64*9)(*pointers)
        self._check(self.lib.hf_cpu_ffn_rows(table,x.data_ptr(),output.data_ptr(),x.shape[0],hidden,
            intermediate,bits,code,float(swiglu_limit),self.threads))
        return output
