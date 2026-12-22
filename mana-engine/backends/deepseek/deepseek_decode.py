"""Compact native decode and graphs around dynamic expert acquisition.

Weights keep execution leases. Only position-independent FFN envelopes are
captured; attention, routing readback and cache misses remain dynamic.
"""
import ctypes

from mana_engine.core.execution import CudaCompletion
from mana_engine.core.gpu_decode import DecodePipeline
from mana_engine.backends.deepseek.deepseek_runtime import DeepSeekBatchExecutor


class CompactExperts:
    """One-stream workspace. A result is consumed before the next submission."""
    def __init__(self,torch,kernels,arena,block,count,limit):
        self.torch,self.kernels,self.arena=torch,kernels,arena
        if not 1<=count<=8:raise ValueError('invalid expert workspace count')
        self.count,self.limit=count,limit
        offsets={};shapes={};pos=0
        for tensor in block.tensors:
            offsets[tensor.role]=pos;shapes[tensor.role]=tensor.shape;pos+=tensor.nbytes
        self.f,self.h=shapes['w1.weight']
        if (self.h%128 or self.f%128 or shapes['w3.weight']!=(self.f,self.h)
                or shapes['w2.weight']!=(self.h,self.f) or pos>arena.shape[1]):
            raise ValueError('unsupported compact expert geometry')
        self.offsets=(ctypes.c_int64*6)(*[offsets[r+s] for r in ('w1','w3','w2') for s in ('.weight','.scale')])
        self.scratch=torch.empty(self.h+4*count*self.f,dtype=torch.bfloat16,device=arena.device)
        self.parts=torch.empty((count,self.h),dtype=torch.bfloat16,device=arena.device)
        self.output=torch.empty((1,self.h),dtype=torch.float32,device=arena.device)
        self.stream=torch.cuda.current_stream().cuda_stream
        try:self.function=kernels.dll.ds_compact_experts
        except AttributeError:raise RuntimeError('Rebuild DeepSeek kernels: python scripts/build_deepseek.py') from None
        p,i=ctypes.c_void_p,ctypes.c_int
        self.function.argtypes=[p,p,p,ctypes.c_int64,p,p,p,p,p,i,i,i,ctypes.c_float,p,p]
        self.function.restype=i

    def run(self,slots,ranks,x,weights):
        t=self.torch;n=len(slots)
        if (not 1<=n<=self.count or len(ranks)!=n or x.shape!=(1,self.h)
                or x.dtype!=t.bfloat16 or not x.is_cuda or not x.is_contiguous()
                or weights.dtype!=t.float32 or not weights.is_cuda or not weights.is_contiguous()
                or weights.numel()>8 or any(r<0 or r>=weights.numel() for r in ranks)
                or any(s<0 or s>=self.arena.shape[0] for s in slots)
                or t.cuda.current_stream().cuda_stream!=self.stream):
            raise ValueError('invalid compact expert submission or CUDA stream')
        ids=(ctypes.c_int64*n)(*slots);order=(ctypes.c_int*n)(*ranks)
        self.kernels.check(self.function(self.arena.data_ptr(),ids,order,self.arena.shape[1],
            x.data_ptr(),weights.data_ptr(),self.scratch.data_ptr(),self.parts.data_ptr(),self.output.data_ptr(),
            self.h,self.f,n,self.limit,self.offsets,self.stream))
        return self.output


class CompactExecutor:
    def __init__(self,torch,kernels,store,block,count,limit):
        self.torch=torch;self.plan=CompactExperts(torch,kernels,store.gpu.data,block,count,limit)
    def supports(self,block,device):
        return device=='cuda' and block.operation=='deepseek-v4-weighted-clipped-swiglu'
    def submit(self,block,leases,inputs,device):
        x,weights,ranks=inputs
        try:
            out=self.plan.run([lease.value['slot'] for lease in leases],ranks,x,weights)
            return CudaCompletion(self.torch,out)
        except BaseException:
            self.torch.cuda.current_stream().synchronize();raise


class DeepSeekDecode(DecodePipeline):
    def __init__(self,store,kernels,torch,block,count,limit):
        self.legacy=DeepSeekBatchExecutor(store,kernels,torch,limit)
        super().__init__(store,self.legacy,torch,'deepseek')
        self.compact=CompactExecutor(torch,kernels,store,block,count,limit)
        self.mode='compact'
    def run(self,layer,experts,block,x,weights=None,ranks=None):
        if self.mode!='compact':
            self.executor=self.legacy
            return super().run(layer,experts,block,x,weights)
        self.drain();self.executor=self.compact
        return self._submit(layer,experts,block,(x,weights,ranks))

    def close(self):
        super().close()
        # The plan holds the GPU arena tensor as well as its own workspace.
        # Release those references before the store closes its arena/budget.
        self.executor=None;self.compact=None;self.legacy=None


class FFNGraphs:
    """Replay front/back envelopes in capture order in one shared memory pool."""
    def __init__(self,model):
        self.model=model;self.saved=[];self.states=[];t=model.torch
        self.stream=t.cuda.current_stream().cuda_stream
        before=t.cuda.memory_reserved();self.memory_pool=t.cuda.graph_pool_handle()
        stream=t.cuda.Stream();stream.wait_stream(t.cuda.current_stream())
        with t.inference_mode(),t.cuda.stream(stream):
            for layer in model.model.layers:
                state=dict(residual=t.zeros((1,1,model.args.hc_mult,model.args.dim),dtype=t.bfloat16,device='cuda'),
                    ids=t.zeros((1,1),dtype=t.int64,device='cuda'),
                    y=t.zeros((1,model.args.dim),dtype=t.float32,device='cuda'))
                def front(layer=layer,state=state):
                    x,post,comb=layer.hc_pre(state['residual'],layer.hc_ffn_fn,layer.hc_ffn_scale,layer.hc_ffn_base)
                    x=layer.ffn_norm(x);flat=x.view(1,model.args.dim)
                    weights,indices=layer.ffn.gate(flat,state['ids'].flatten())
                    return flat,post,comb,weights,indices
                for _ in range(2):front()
                state['front']=t.cuda.CUDAGraph()
                with t.cuda.graph(state['front'],stream=stream,pool=self.memory_pool):state['values']=front()
                def back(layer=layer,state=state):
                    x,post,comb,_,_=state['values']
                    y=(state['y']+layer.ffn.shared_experts(x)).to(x.dtype).view(1,1,model.args.dim)
                    return layer.hc_post(y,state['residual'],post,comb)
                for _ in range(2):back()
                state['back']=t.cuda.CUDAGraph()
                with t.cuda.graph(state['back'],stream=stream,pool=self.memory_pool):state['output']=back()
                self.states.append(state)
        t.cuda.current_stream().wait_stream(stream);t.cuda.synchronize()
        self.reserved_bytes=t.cuda.memory_reserved()-before

    def install(self):
        if self.saved:return
        for layer,state in zip(self.model.model.layers,self.states):
            original=layer.forward;self.saved.append((layer,original))
            def forward(x,start_pos,input_ids,layer=layer,state=state,original=original):
                if x.shape[1]!=1:return original(x,start_pos,input_ids)
                if self.model.torch.cuda.current_stream().cuda_stream!=self.stream:
                    raise ValueError('FFN graph runtime requires its original CUDA stream')
                residual=x
                x,post,comb=layer.hc_pre(x,layer.hc_attn_fn,layer.hc_attn_scale,layer.hc_attn_base)
                x=layer.attn(layer.attn_norm(x),start_pos)
                x=layer.hc_post(x,residual,post,comb)
                state['residual'].copy_(x);state['ids'].copy_(input_ids);state['front'].replay()
                flat,_,_,weights,indices=state['values']
                y=layer.ffn.expert_execute(layer.layer_id,flat,weights,indices)
                state['y'].copy_(y);state['back'].replay()
                return state['output']
            layer.forward=forward

    def uninstall(self):
        for layer,original in self.saved:layer.forward=original
        self.saved=[]

    def close(self):
        self.model.torch.cuda.synchronize();self.uninstall();self.states=[]
