"""Leased GGUF CPU misses overlapped with GPU expert upload and execution."""
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import time


class MiniMaxCpu:
    def __init__(self, torch, threads=16):
        if torch.backends.cpu.get_cpu_capability() not in ('AVX2','AVX512'):
            raise RuntimeError('MiniMax F32 CPU experts require AVX2 and FMA')
        if type(threads) is not int or not 1<=threads<=256:
            raise ValueError('CPU threads must be in 1..256')
        self.torch,self.threads=torch,threads
        path=native_artifact_path('build/minimax/cpu_ffn.dll')
        if not path.exists():
            raise RuntimeError('Build MiniMax CPU experts with scripts/build_minimax_cpu.py')
        self.dll=ctypes.CDLL(str(path))
        if not hasattr(self.dll,'tm_cpu_supported') or not self.dll.tm_cpu_supported():
            raise RuntimeError('MiniMax CPU library is incompatible with this CPU. Rebuild with mana-engine setup --all.')
        if self.dll.tm_cpu_ffn_abi()!=1:
            raise RuntimeError('unsupported MiniMax CPU ABI')
        p,i=ctypes.c_void_p,ctypes.c_int
        self.dll.tm_cpu_ffn.argtypes=[p,p,p,i,i,i,i,i]
        self.dll.tm_cpu_ffn.restype=i

    def compute(self, x, values, block, out):
        t=self.torch
        gate,up,down=block.tensors
        middle,hidden=gate.shape
        types=[int(v.quantization.storage_dtype) for v in (gate,up,down)]
        if types[:2]!=[12,12] or types[2] not in (12,13,14):
            raise ValueError('CPU experts require Q4_K gate/up and Q4_K/Q5_K/Q6_K down')
        if (tuple(up.shape)!=(middle,hidden) or tuple(down.shape)!=(hidden,middle)
                or middle%256 or hidden%256 or not 1<=len(values)<=8):
            raise ValueError('invalid CPU expert geometry')
        if (x.device.type!='cpu' or x.dtype!=t.float32 or tuple(x.shape)!=(1,hidden)
                or not x.is_contiguous() or out.device.type!='cpu' or out.dtype!=t.float32
                or tuple(out.shape)!=(len(values),hidden) or not out.is_contiguous()):
            raise ValueError('CPU expert input/output must be contiguous F32 CPU tensors')
        if any(v.device.type!='cpu' or v.dtype!=t.uint8 or not v.is_contiguous()
               or v.numel()<block.encoded_bytes for v in values):
            raise ValueError('CPU expert payloads must be complete encoded host slots')
        bases=(ctypes.c_uint64*len(values))(*(v.data_ptr() for v in values))
        code=self.dll.tm_cpu_ffn(bases,x.data_ptr(),out.data_ptr(),len(values),
                                 hidden,middle,types[2],self.threads)
        if code:
            raise RuntimeError('MiniMax CPU FFN failed (%d)'%code)
        return out


class MiniMaxHybrid:
    def __init__(self, model):
        self.model,self.t=model,model.torch
        self.cpu=MiniMaxCpu(self.t,model.cpu_threads)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='minimax-ffn')
        h=model.config['embedding_length']
        k=model.config['expert_used_count']
        self.input=self.t.empty((1,h),dtype=self.t.float32,pin_memory=True)
        self.ids=self.t.empty((1,k),dtype=self.t.int64,pin_memory=True)
        self.output=self.t.empty((k,h),dtype=self.t.float32,pin_memory=True)
        self.event=self.t.cuda.Event()
        self.ready=False
        self.closed=False
        self.cpu_experts=self.gpu_experts=0
        self.cpu_seconds=self.wait_seconds=0.

    def route(self, ids, x):
        if self.closed:
            raise RuntimeError('MiniMax hybrid is closed')
        self.ids.copy_(ids,non_blocking=True)
        self.input.copy_(x,non_blocking=True)
        self.event.record(self.t.cuda.current_stream())
        self.event.synchronize()
        # This also fences the previous layer's result upload on the same
        # stream, before a worker may overwrite the pinned output buffer.
        self.ready=True
        return self.ids.tolist()

    def _compute(self, values, block, count):
        started=time.perf_counter()
        try:
            with self.t.inference_mode():
                return self.cpu.compute(self.input,values,block,self.output[:count])
        finally:
            self.cpu_seconds+=time.perf_counter()-started

    def run(self, layer, ids, block, x):
        m,s=self.model,self.model.store
        if not self.ready or self.closed:
            raise RuntimeError('CPU input has not been prepared')
        self.ready=False
        m.decode.drain()
        s.uploader.reap(force=True)
        hits=[e for e in ids if (layer,e) in s.gpu.cache.entries]
        misses=[e for e in ids if (layer,e) not in s.gpu.cache.entries]
        cpu_ids=misses[:m.cpu_experts]
        # Keep enough free host slots for pending GPU uploads. Small budgets
        # use the existing bounded GPU pipeline without holding CPU leases.
        if s.host.slots<len(misses)+2:
            cpu_ids=[]
        gpu_ids=hits+[e for e in misses if e not in cpu_ids]
        future=None
        with ExitStack() as held:
            values=[]
            for e in cpu_ids:
                _,lease=s.acquire_host(layer,e)
                held.callback(lease.close)
                values.append(lease.value['data'])
            try:
                if cpu_ids:
                    future=self.pool.submit(self._compute,values,block,len(cpu_ids))
                result={}
                if gpu_ids:
                    projected=m.decode.run(layer,gpu_ids,block,x)
                    result.update((e,projected[row]) for row,e in enumerate(gpu_ids))
                    self.gpu_experts+=len(gpu_ids)
                if future is not None:
                    started=time.perf_counter()
                    projected=future.result()
                    self.wait_seconds+=time.perf_counter()-started
                    uploaded=projected.to(device=x.device,non_blocking=True)
                    result.update((e,uploaded[row]) for row,e in enumerate(cpu_ids))
                    self.cpu_experts+=len(cpu_ids)
                return self.t.stack([result[e] for e in ids])
            except BaseException:
                if future is not None:
                    try:
                        future.result()
                    except BaseException:
                        pass
                self.t.cuda.synchronize()
                m.decode.drain()
                raise

    def stats(self):
        return dict(cpu_experts=self.cpu_experts,gpu_experts=self.gpu_experts,
                    cpu_seconds=self.cpu_seconds,cpu_wait_seconds=self.wait_seconds)

    def close(self):
        if self.closed:
            return
        self.pool.shutdown(wait=True)
        self.t.cuda.synchronize()
        self.input=self.output=self.ids=None
        self.model=None
        self.closed=True
