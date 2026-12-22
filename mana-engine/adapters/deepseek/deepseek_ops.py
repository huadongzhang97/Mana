"""SM86 quantized operators and reference-compatible DeepSeek V4 primitives.

Formulas follow the MIT DeepSeek reference (native/deepseek/THIRD_PARTY_LICENSE.txt).
No TileLang, model-directory Python imports, weight conversion, or FP8 hardware required.
"""
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
from pathlib import Path
import torch
import torch.nn.functional as F

_kernels = None


class DeepSeekKernels:
    def __init__(self, reference=False):
        self.reference=reference
        path=native_artifact_path('build/deepseek/quant_cuda.dll')
        if not path.exists():raise RuntimeError('Run python scripts/build_deepseek.py first')
        self.dll=ctypes.CDLL(str(path))
        ptr,int_=ctypes.c_void_p,ctypes.c_int
        self.dll.ds_dequant.argtypes=[ptr,ptr,ptr,int_,int_,int_,ptr]
        self.dll.ds_gemv.argtypes=[ptr,ptr,ptr,ptr,int_,int_,int_,ptr]
        self.dll.ds_sinkhorn.argtypes=[ptr]*6+[int_,int_,ctypes.c_float,ptr]
        self.dll.ds_qat.argtypes=[ptr,ptr,ctypes.c_int64,int_,int_,ptr]
        self.dll.ds_group_gemv.argtypes=[ptr,ptr,ctypes.c_int64,ptr,ptr,int_,int_,int_,ctypes.c_int64,ctypes.c_int64,int_,ptr]
        self.dll.ds_expert_sum.argtypes=[ptr,ptr,int_,int_,ptr]
        self.dll.ds_hadamard.argtypes=[ptr,ptr,int_,int_,ctypes.c_float,ptr]
        self.dll.ds_rms_apply.argtypes=[ptr,ptr,ptr,ptr,int_,int_,ctypes.c_float,ptr]
        for name in ('ds_dequant','ds_gemv','ds_sinkhorn','ds_qat','ds_group_gemv','ds_expert_sum','ds_hadamard','ds_rms_apply'):
            getattr(self.dll,name).restype=int_

    @staticmethod
    def check(code):
        if code:raise RuntimeError('DeepSeek CUDA operator failed: %d'%code)

    def dequant(self,w,s,bits):
        n,k=w.shape;k*=2 if bits==4 else 1
        y=torch.empty((n,k),device=w.device,dtype=torch.bfloat16)
        self.check(self.dll.ds_dequant(w.data_ptr(),s.data_ptr(),y.data_ptr(),n,k,bits,
                                       torch.cuda.current_stream().cuda_stream))
        return y

    def linear(self,x,w,s,bits):
        x=x.contiguous();n,k=w.shape;k*=2 if bits==4 else 1
        if x.dtype!=torch.bfloat16 or x.shape[-1]!=k or not w.is_contiguous() or not s.is_contiguous():
            raise ValueError('invalid DeepSeek linear input')
        if x.numel()==k and not self.reference:
            y=x.new_empty(*x.shape[:-1],n)
            self.check(self.dll.ds_gemv(w.data_ptr(),s.data_ptr(),x.data_ptr(),y.data_ptr(),n,k,bits,
                                       torch.cuda.current_stream().cuda_stream))
            return y
        return F.linear(x,self.dequant(w,s,bits))

    def qat(self,x,block,bits):
        x=x.contiguous();y=torch.empty_like(x)
        if x.dtype!=torch.bfloat16 or x.shape[-1]%block:raise ValueError('invalid QAT tensor')
        self.check(self.dll.ds_qat(x.data_ptr(),y.data_ptr(),x.numel(),block,bits,
                                  torch.cuda.current_stream().cuda_stream))
        return y

    def experts(self,arena,slots,block,x,weights,limit):
        """Grouped decode with unchanged per-expert arithmetic and ordered sum."""
        count=len(slots)
        if (not 1<=count<=8 or x.ndim!=2 or x.shape[0]!=1 or x.dtype!=torch.bfloat16
                or not x.is_contiguous() or weights.numel()!=count or not arena.is_contiguous()
                or arena.dtype!=torch.uint8 or any(s<0 or s>=arena.shape[0] for s in slots)):
            raise ValueError('invalid DeepSeek expert batch')
        offsets={};pos=0
        for tensor in block.tensors:
            offsets[tensor.role]=(pos,tensor.shape);pos+=tensor.nbytes
        if pos>arena.shape[1]:raise ValueError('expert block exceeds arena slot')
        ids=(ctypes.c_int64*count)(*slots)
        def project(a,role,broadcast):
            wo,shape=offsets[role+'.weight'];so,_=offsets[role+'.scale'];n,k=shape
            if a.shape[-1]!=k:raise ValueError('invalid grouped projection width')
            out=torch.empty((count,n),device=x.device,dtype=torch.bfloat16)
            self.check(self.dll.ds_group_gemv(arena.data_ptr(),ids,arena.shape[1],a.data_ptr(),out.data_ptr(),
                n,k,count,wo,so,int(broadcast),torch.cuda.current_stream().cuda_stream))
            return out
        q=self.qat(x,128,8)
        gate=project(q,'w1',True).float();up=project(q,'w3',True).float()
        if limit>0:gate=gate.clamp_max(limit);up=up.clamp(-limit,limit)
        mid=(F.silu(gate)*up*weights.reshape(count,1)).bfloat16()
        parts=project(self.qat(mid,128,8),'w2',False)
        return self.sum_experts(parts)

    def sum_experts(self,parts):
        count,h=parts.shape
        if parts.dtype!=torch.bfloat16 or not parts.is_cuda or not parts.is_contiguous():
            raise ValueError('invalid ordered expert outputs')
        out=torch.empty((1,h),device=parts.device,dtype=torch.float32)
        self.check(self.dll.ds_expert_sum(parts.data_ptr(),out.data_ptr(),h,count,
                                          torch.cuda.current_stream().cuda_stream))
        return out


def install(kernels):
    global _kernels
    _kernels=kernels


def rms_norm(x,weight,eps):
    xf=x.float();variance=xf.square().mean(-1,keepdim=True)
    if (_kernels is not None and not _kernels.reference and x.is_cuda and x.dtype==torch.bfloat16
            and xf.is_contiguous() and weight.dtype==torch.float32 and weight.is_contiguous()):
        out=torch.empty_like(x,memory_format=torch.contiguous_format)
        _kernels.check(_kernels.dll.ds_rms_apply(xf.data_ptr(),variance.data_ptr(),weight.data_ptr(),out.data_ptr(),
                                               x.numel(),x.shape[-1],eps,torch.cuda.current_stream().cuda_stream))
        return out
    return (weight*(xf*torch.rsqrt(variance+eps))).to(x.dtype)


def act_quant(x,block_size=128,scale_fmt=None,scale_dtype=torch.float32,inplace=False):
    if x.shape[-1]%block_size:raise ValueError('activation block does not divide width')
    if inplace and scale_fmt and _kernels is not None and not _kernels.reference and x.device.type=='cuda':
        x.copy_(_kernels.qat(x,block_size,8));return x
    blocks=x.float().reshape(*x.shape[:-1],-1,block_size)
    scale=blocks.abs().amax(-1).clamp_min(1e-4)/448
    if scale_fmt is not None:scale=torch.exp2(torch.ceil(torch.log2(scale)))
    q=(blocks/scale.unsqueeze(-1)).clamp(-448,448).to(torch.float8_e4m3fn).reshape(x.shape)
    if inplace:
        x.copy_((q.float().reshape(blocks.shape)*scale.unsqueeze(-1)).reshape(x.shape))
        return x
    return q,scale


def fp4_act_quant(x,block_size=32,inplace=False):
    if not inplace:raise ValueError('FP4 activation packing is unused; only QAT simulation is supported')
    if _kernels is not None and not _kernels.reference and x.device.type=='cuda':
        x.copy_(_kernels.qat(x,block_size,4));return x
    blocks=x.float().reshape(*x.shape[:-1],-1,block_size)
    scale=torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(6*2**-126)/6)))
    v=blocks/scale.unsqueeze(-1)
    bounds=torch.tensor([.25,.75,1.25,1.75,2.5,3.5,5.],device=x.device)
    table=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.],device=x.device)
    a=v.abs().contiguous();i=torch.bucketize(a,bounds)
    # E2M1 round-to-nearest-even, including exact halfway cases.
    i=i+((i<7)&((i%2)==1)&(a==bounds[i.clamp_max(6)])).long()
    y=table[i]*v.sign()*scale.unsqueeze(-1)
    x.copy_(y.reshape(x.shape));return x


def _restore(a,s):
    return (a.float().reshape(*a.shape[:-1],-1,128)*s.float().unsqueeze(-1)).reshape(a.shape).bfloat16()


def quantize_restore(x):
    if not _kernels.reference:return _kernels.qat(x,128,8)
    q,s=act_quant(x,128,'ue8m0');return _restore(q,s)


def quantized_linear(x,w):
    return _kernels.linear(quantize_restore(x),w,w.scale,4 if w.dtype==torch.float4_e2m1fn_x2 else 8)


def fp8_gemm(a,s,w,ws,scale_dtype=None):
    return _kernels.linear(_restore(a,s),w,ws,8)


def fp4_gemm(a,s,w,ws,scale_dtype=None):
    return _kernels.linear(_restore(a,s),w,ws,4)


def grouped_linear(x,w,scale,groups):
    rank=w.shape[0]//groups
    return torch.stack([_kernels.linear(x[...,g,:],w[g*rank:(g+1)*rank],
        scale[g*rank//128:(g+1)*rank//128],8) for g in range(groups)],dim=-2)


def hadamard(x):
    n=x.shape[-1]
    if n&(n-1):raise ValueError('Hadamard width must be a power of two')
    if (_kernels is not None and not _kernels.reference and x.is_cuda
            and x.dtype==torch.bfloat16 and n<=1024):
        a=x.contiguous();out=torch.empty_like(a)
        _kernels.check(_kernels.dll.ds_hadamard(a.data_ptr(),out.data_ptr(),a.numel()//n,n,n**-.5,
                                               torch.cuda.current_stream().cuda_stream))
        return out
    y=x.float();step=1
    while step<n:
        z=y.reshape(*x.shape[:-1],-1,2,step)
        a,b=z[...,0,:],z[...,1,:]
        y=torch.stack((a+b,a-b),dim=-2).reshape(x.shape);step*=2
    return (y*n**-.5).to(x.dtype)


def hc_split_sinkhorn_reference(mixes,scale,base,hc=4,iters=20,eps=1e-6):
    pre=torch.sigmoid(mixes[...,:hc]*scale[0]+base[:hc])+eps
    post=2*torch.sigmoid(mixes[...,hc:2*hc]*scale[1]+base[hc:2*hc])
    comb=(mixes[...,2*hc:]*scale[2]+base[2*hc:]).reshape(*mixes.shape[:-1],hc,hc).softmax(-1)+eps
    comb=comb/(comb.sum(-2,keepdim=True)+eps)
    for _ in range(iters-1):
        comb=comb/(comb.sum(-1,keepdim=True)+eps)
        comb=comb/(comb.sum(-2,keepdim=True)+eps)
    return pre,post,comb


def hc_split_sinkhorn(mixes,scale,base,hc_mult=4,sinkhorn_iters=20,eps=1e-6):
    if _kernels is None or _kernels.reference or mixes.device.type!='cuda':
        return hc_split_sinkhorn_reference(mixes,scale,base,hc_mult,sinkhorn_iters,eps)
    if hc_mult!=4:raise ValueError('native Sinkhorn requires hc_mult=4')
    pre=mixes.new_empty(*mixes.shape[:-1],4);post=torch.empty_like(pre)
    comb=mixes.new_empty(*mixes.shape[:-1],4,4)
    _kernels.check(_kernels.dll.ds_sinkhorn(mixes.data_ptr(),scale.data_ptr(),base.data_ptr(),
        pre.data_ptr(),post.data_ptr(),comb.data_ptr(),mixes.numel()//24,sinkhorn_iters,eps,
        torch.cuda.current_stream().cuda_stream))
    return pre,post,comb


def sparse_attn(q,kv,attn_sink,topk_idxs,softmax_scale):
    # Reproduce reference's 64-position online softmax, including BF16 probability
    # rounding BEFORE value multiplication and the learnable no-value sink.
    b,n,h,d=q.shape
    if b!=1:raise ValueError('DeepSeek adapter currently supports one request')
    idx=topk_idxs[0].long()
    maximum=q.new_full((n,h),float('-inf'),dtype=torch.float32)
    denom=q.new_zeros((n,h),dtype=torch.float32)
    out=q.new_zeros((n,h,d),dtype=torch.float32)
    for start in range(0,idx.shape[-1],64):
        ids=idx[:,start:start+64]
        vals=kv[0,ids.clamp_min(0)].float()
        vals=vals.masked_fill((ids<0).unsqueeze(-1),0)
        scores=torch.einsum('nhd,nkd->nhk',q[0].float(),vals)*softmax_scale
        scores=scores.masked_fill((ids<0).unsqueeze(1),float('-inf'))
        new_max=torch.maximum(maximum,scores.amax(-1))
        correction=torch.exp(maximum-new_max)
        p=torch.exp(scores-new_max.unsqueeze(-1))
        denom=denom*correction+p.sum(-1)
        out=out*correction.unsqueeze(-1)+torch.einsum('nhk,nkd->nhd',p.bfloat16().float(),vals)
        maximum=new_max
    denom=denom+torch.exp(attn_sink-maximum)
    return (out/denom.unsqueeze(-1)).bfloat16().unsqueeze(0)
