"""Budgeted GGUF expert arenas, direct reads and leased CUDA execution."""
import os
import time
from concurrent.futures import Future

from mana_engine.core.budget import BudgetManager
from mana_engine.core.execution import WeightLease, CudaCompletion
from mana_engine.core.weight_runtime import BoundedCache, ShardReader
from mana_engine.core.expert_arena import ExpertArena




class MiniMaxWeights:
    def __init__(self,index,torch,kernels,ram,gpu,kv_bytes,workspace,policy,direct=True,optimized=True,gpu_policy=None):
        self.index,self.torch,self.kernels=index,torch,kernels
        self.budget=BudgetManager(ram,gpu,'MiniMax encoded weights, KV, arenas and workspace; excludes Python/libraries/driver')
        self.reservations=[]
        self.host=self.gpu=None
        self.staging=None
        self.uploader=None;self.blocks={}
        self.dense={}
        self.reader=ShardReader(index.root,direct)
        self.upload_bytes=self.expert_read_bytes=0
        self.upload_seconds=self.expert_read_seconds=0.
        self.fixed_dense_bytes=sum(t.nbytes for t in index.dense.values())
        try:
            self._allocate(kv_bytes,workspace,policy,gpu_policy)
            if optimized:
                from mana_engine.core.cuda_upload import StagedUploader
                self.uploader=StagedUploader(torch,self.staging)
        except BaseException:
            self.close()
            raise

    def _allocate(self,kv_bytes,workspace,policy,gpu_policy=None):
        index,torch=self.index,self.torch
        stride=(max(g.host_bytes for g in index.groups.values())+255)//256*256
        count=sum(g.count for g in index.groups.values())
        self.expert_rows=count
        if (self.budget.available('ram') < 128*2**20+2*stride or
                self.budget.available('gpu') < self.fixed_dense_bytes+kv_bytes+workspace+index.config['expert_used_count']*stride):
            raise MemoryError('budgets must fit dense weights, KV/workspace and the selected expert batch')
        self.reservations.append(self.budget.reserve('gpu',self.fixed_dense_bytes,'encoded dense weights'))
        self.reservations.append(self.budget.reserve('gpu',kv_bytes,'KV capacity'))
        self.reservations.append(self.budget.reserve('gpu',workspace,'compute workspace and allocator headroom'))
        host_work=128*2**20
        self.reservations.append(self.budget.reserve('ram',host_work,'I/O and pinned staging workspace'))
        self.staging=torch.empty(64*2**20,dtype=torch.uint8,pin_memory=True)
        self.host=ExpertArena(torch,self.budget,'ram',min(self.budget.available('ram'),count*stride),stride,policy)
        self.gpu=ExpertArena(torch,self.budget,'gpu',min(self.budget.available('gpu'),count*stride),stride,gpu_policy or policy)
        self.gpu_hits=self.gpu_misses=0
        self.host_hits=self.host_misses=0
        for name,t in index.dense.items():
            data=torch.empty(t.nbytes,dtype=torch.uint8,device='cuda')
            for start in range(0,t.nbytes,self.staging.numel()):
                n=min(self.staging.numel(),t.nbytes-start)
                self.reader.read_into(t.file,t.offset+start,self.staging[:n].numpy())
                data[start:start+n].copy_(self.staging[:n],non_blocking=True)
                torch.cuda.current_stream().synchronize()
            self.dense[name]=data

    def acquire(self,layer,expert):
        key=layer,expert
        block=self.blocks.get(key)
        if block is None:block=self.blocks[key]=self.index.groups[layer].block(expert)
        entry=self.gpu.cache.cache.acquire(key)
        if entry is not None:
            self.gpu.cache.cache.release(entry)
            self.gpu_hits+=1
        else:
            self.gpu_misses+=1
        def upload(destination):
            if self.uploader:self.uploader.reap(max_pending=max(1,self.host.slots-getattr(self.gpu,'loan_slots',0)-1))
            _,lease=self.acquire_host(layer,expert)
            transferred=False
            try:
                started=time.perf_counter()
                n=block.encoded_bytes
                if self.uploader:transferred=self.uploader.copy(destination,lease.value['data'],n,lease)
                else:
                    self.staging[:n].copy_(lease.value['data'][:n])
                    destination[:n].copy_(self.staging[:n],non_blocking=True)
                    self.torch.cuda.current_stream().synchronize()
                self.upload_bytes+=n
                self.upload_seconds+=time.perf_counter()-started
            finally:
                if not transferred:lease.close()
            return block
        return block,self.gpu.acquire(key,upload)

    def acquire_host(self,layer,expert):
        key=layer,expert;block=self.blocks.get(key)
        if block is None:block=self.blocks[key]=self.index.groups[layer].block(expert)
        present=key in self.host.cache.entries
        self.host_hits+=int(present);self.host_misses+=int(not present)
        def read(host):
            pos=0;before=self.reader.read_bytes;started=time.perf_counter()
            self.reader.read_packed(block.tensors,host.numpy())
            self.expert_read_bytes+=self.reader.read_bytes-before
            self.expert_read_seconds+=time.perf_counter()-started
            return block
        return block,self.host.acquire(key,read)

    def retain(self):
        self.host.retain()
        self.gpu.retain()

    def stats(self):
        if self.uploader:self.uploader.flush()
        return dict(prefill_loan_peak_bytes=getattr(self.gpu,'loan_peak_bytes',0),
            prefill_boundary_bytes=getattr(self.gpu,'loan_boundary_bytes',0),
            prefill_loan_restored_bytes=getattr(self.gpu,'loan_restored_bytes',0),
            ram_expert_capacity=self.host.slots*self.host.stride,
            gpu_expert_capacity=self.gpu.slots*self.gpu.stride,
            file_read_bytes=self.reader.read_bytes,file_read_calls=self.reader.calls,merged_read_ranges=self.reader.merged_ranges,expert_read_bytes=self.expert_read_bytes,
            file_read_seconds=self.reader.seconds,expert_read_seconds=self.expert_read_seconds,
            upload_bytes=self.upload_bytes,upload_seconds=self.upload_seconds,
            gpu_hits=self.gpu_hits,gpu_misses=self.gpu_misses,host_hits=self.host_hits,host_misses=self.host_misses,
            direct_upload_bytes=self.uploader.direct_bytes if self.uploader else 0,
            upload_device_seconds=self.uploader.device_seconds if self.uploader else 0.,
            upload_staging_seconds=self.uploader.host_copy_seconds if self.uploader else 0.)

    def close(self):
        self.torch.cuda.synchronize()
        self.dense.clear()
        if self.uploader:self.uploader.close();self.uploader=None
        self.staging=None
        if self.gpu:self.gpu.close()
        if self.host:self.host.close()
        self.reader.close()
        for r in self.reservations:r.close()


class MiniMaxExecutor:
    def __init__(self,torch,kernels,reference=False,asynchronous=False):
        self.torch,self.kernels,self.reference=torch,kernels,reference
        self.asynchronous=asynchronous

    def supports(self,block,device):
        return device=='cuda' and block.operation=='swiglu' and all(t.quantization.method in
            ('ggml-Q4_K','ggml-Q5_K','ggml-Q6_K') for t in block.tensors)

    def submit(self,block,value,inputs,device):
        # Fence before returning, including failure: ExecutionTicket can release safely.
        result=Future()
        try:
            pos=0
            matrices={}
            for t in block.tensors:
                matrices[t.role]=(value['data'][pos:pos+t.nbytes],t.shape,int(t.quantization.storage_dtype))
                pos+=t.nbytes
            def linear(x,role):
                data,shape,typ=matrices[role]
                if self.reference:
                    return self.torch.nn.functional.linear(x,self.kernels.dequant(data,shape,typ))
                return self.kernels.linear(x,data,shape,typ)
            intermediate=self.torch.nn.functional.silu(linear(inputs,'gate'))*linear(inputs,'up')
            out=linear(intermediate,'down')
            if self.asynchronous:return CudaCompletion(self.torch,out)
            self.torch.cuda.current_stream().synchronize()
            result.set_result(out)
        except BaseException:
            self.torch.cuda.current_stream().synchronize()
            raise
        return result


class MiniMaxBatchExecutor:
    def __init__(self,store,kernels,torch,asynchronous=False):
        self.store,self.kernels,self.torch=store,kernels,torch
        self.asynchronous=asynchronous

    def supports(self,block,device):
        return device=='cuda' and block.operation=='swiglu' and all(
            t.quantization.method=='ggml-Q4_K' for t in block.tensors[:2])

    def submit(self,block,leases,inputs,device):
        result=Future()
        try:
            function=self.kernels.experts if inputs.shape[0]==1 else self.kernels.experts_rows
            out=function(self.store.gpu.data,[lease.value['slot'] for lease in leases],block,inputs)
            if self.asynchronous:return CudaCompletion(self.torch,out)
            self.torch.cuda.current_stream().synchronize()
            result.set_result(out)
        except BaseException:
            self.torch.cuda.current_stream().synchronize()
            raise
        return result
