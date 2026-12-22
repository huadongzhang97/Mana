"""Bounded original-encoding DeepSeek storage and leased expert execution."""
import time
from concurrent.futures import Future

from mana_engine.core.budget import BudgetManager
from mana_engine.core.weight_runtime import ShardReader
from mana_engine.backends.minimax.minimax_runtime import ExpertArena
from mana_engine.core.execution import CudaCompletion


class DeepSeekWeights:
    def __init__(self,index,torch,dense_specs,ram,gpu,kv_bytes,workspace,policy,direct=True,optimized=True,gpu_policy=None):
        self.index,self.torch=index,torch
        self.budget=BudgetManager(ram,gpu,'DeepSeek dense weights, KV, original encoded experts and workspace; excludes libraries/driver')
        self.reservations=[];self.host=self.gpu=None;self.staging=None;self.dense={}
        self.uploader=None;self.blocks={}
        self.reader=ShardReader(index.root,direct)
        self.upload_bytes=self.expert_read_bytes=0
        self.upload_seconds=self.expert_read_seconds=0.
        self.host_hits=self.host_misses=self.gpu_hits=self.gpu_misses=0
        self.fixed_dense_bytes=sum(t.numel()*t.element_size() for t in dense_specs.values())
        try:
            stride=max(g.host_bytes for g in index.groups.values())
            count=len(index.groups)
            if (self.budget.available('ram')<128*2**20+2*stride or
                self.budget.available('gpu')<self.fixed_dense_bytes+kv_bytes+workspace+index.config['num_experts_per_tok']*stride):
                raise MemoryError('budget cannot fit dense weights, workspace, KV and selected experts')
            for n,label in ((self.fixed_dense_bytes,'resident dense weights'),(kv_bytes,'KV/state capacity'),(workspace,'compute workspace')):
                self.reservations.append(self.budget.reserve('gpu',n,label))
            self.reservations.append(self.budget.reserve('ram',128*2**20,'direct I/O and pinned staging'))
            self.staging=torch.empty(64*2**20,dtype=torch.uint8,pin_memory=True,device='cpu')
            self.host=ExpertArena(torch,self.budget,'ram',min(self.budget.available('ram'),count*stride),stride,policy)
            self.gpu=ExpertArena(torch,self.budget,'gpu',min(self.budget.available('gpu'),count*stride),stride,gpu_policy or policy)
            dtypes={'F32':torch.float32,'BF16':torch.bfloat16,'I64':torch.int64,'I32':torch.int32,
                    'F8_E4M3':torch.float8_e4m3fn,'F8_E8M0':torch.float8_e8m0fnu}
            for name,t in index.dense.items():
                spec=dense_specs[name];source_dtype=dtypes[t.dtype]
                data=torch.empty(spec.shape,device='cuda',dtype=spec.dtype)
                src_width=torch.empty((),device='meta',dtype=source_dtype).element_size()
                flat=data.flatten()
                for start in range(0,t.nbytes,self.staging.numel()):
                    n=min(self.staging.numel(),t.nbytes-start)
                    self.reader.read_into(t.file,t.offset+start,self.staging[:n].numpy())
                    flat[start//src_width:(start+n)//src_width].copy_(self.staging[:n].view(source_dtype),non_blocking=True)
                    torch.cuda.current_stream().synchronize()
                self.dense[name]=data
            if optimized:
                from mana_engine.core.cuda_upload import StagedUploader
                self.uploader=StagedUploader(torch,self.staging)
        except BaseException:
            self.close();raise

    def acquire(self,layer,expert):
        key=layer,expert
        block=self.blocks.get(key)
        if block is None:block=self.blocks[key]=self.index.groups[key].block(0)
        present=key in self.gpu.cache.entries
        self.gpu_hits+=int(present);self.gpu_misses+=int(not present)
        def upload(destination):
            if self.uploader:self.uploader.reap(max_pending=max(1,self.host.slots-getattr(self.gpu,'loan_slots',0)-1))
            _,lease=self.acquire_host(layer,expert)
            transferred=False
            try:
                started=time.perf_counter();n=block.encoded_bytes
                if self.uploader:transferred=self.uploader.copy(destination,lease.value['data'],n,lease)
                else:
                    self.staging[:n].copy_(lease.value['data'][:n])
                    destination[:n].copy_(self.staging[:n],non_blocking=True)
                    self.torch.cuda.current_stream().synchronize()
                self.upload_bytes+=n;self.upload_seconds+=time.perf_counter()-started
            finally:
                if not transferred:lease.close()
            return block
        return block,self.gpu.acquire(key,upload)

    def acquire_host(self,layer,expert):
        key=layer,expert;block=self.blocks.get(key)
        if block is None:block=self.blocks[key]=self.index.groups[key].block(0)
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
        self.host.retain();self.gpu.retain()

    def stats(self):
        if self.uploader:self.uploader.flush()
        return dict(prefill_loan_peak_bytes=getattr(self.gpu,'loan_peak_bytes',0),
                    prefill_boundary_bytes=getattr(self.gpu,'loan_boundary_bytes',0),
                    prefill_loan_restored_bytes=getattr(self.gpu,'loan_restored_bytes',0),
                    file_read_bytes=self.reader.read_bytes,file_read_calls=self.reader.calls,merged_read_ranges=self.reader.merged_ranges,expert_read_bytes=self.expert_read_bytes,
                    file_read_seconds=self.reader.seconds,expert_read_seconds=self.expert_read_seconds,
                    upload_bytes=self.upload_bytes,upload_seconds=self.upload_seconds,
                    gpu_hits=self.gpu_hits,gpu_misses=self.gpu_misses,host_hits=self.host_hits,host_misses=self.host_misses,
                    direct_upload_bytes=self.uploader.direct_bytes if self.uploader else 0,
                    upload_device_seconds=self.uploader.device_seconds if self.uploader else 0.,
                    upload_staging_seconds=self.uploader.host_copy_seconds if self.uploader else 0.)

    def close(self):
        self.torch.cuda.synchronize();self.dense.clear()
        if self.uploader:self.uploader.close();self.uploader=None
        self.staging=None
        if self.gpu:self.gpu.close()
        if self.host:self.host.close()
        self.reader.close()
        for r in self.reservations:r.close()


class DeepSeekExecutor:
    def __init__(self,torch,kernels,limit,asynchronous=False):
        self.torch,self.kernels,self.limit=torch,kernels,limit
        self.asynchronous=asynchronous

    def supports(self,block,device):
        return device=='cuda' and block.operation=='deepseek-v4-weighted-clipped-swiglu'

    def submit(self,block,value,inputs,device):
        from mana_engine.adapters.deepseek.deepseek_ops import quantize_restore
        torch=self.torch;x,route_weights=inputs
        result=Future()
        try:
            matrices={};pos=0
            for t in block.tensors:
                shape=t.shape if t.role.endswith('.scale') else (t.shape[0],t.shape[1]//2)
                matrices[t.role]=value['data'][pos:pos+t.nbytes].reshape(shape)
                pos+=t.nbytes
            quant=quantize_restore
            def linear(x,role):return self.kernels.linear(x,matrices[role+'.weight'],matrices[role+'.scale'],4)
            q=quant(x)
            gate=linear(q,'w1').float();up=linear(q,'w3').float()
            if self.limit>0:gate=gate.clamp_max(self.limit);up=up.clamp(-self.limit,self.limit)
            # Route weights belong BEFORE down projection's activation quantizer.
            mid=(torch.nn.functional.silu(gate)*up*route_weights).bfloat16()
            out=linear(quant(mid),'w2')
            if self.asynchronous:return CudaCompletion(torch,out)
            torch.cuda.current_stream().synchronize();result.set_result(out)
        except BaseException:
            torch.cuda.current_stream().synchronize();raise
        return result


class DeepSeekBatchExecutor:
    def __init__(self,store,kernels,torch,limit,asynchronous=False):
        self.store,self.kernels,self.torch,self.limit=store,kernels,torch,limit
        self.asynchronous=asynchronous

    def supports(self,block,device):
        return device=='cuda' and block.operation=='deepseek-v4-weighted-clipped-swiglu'

    def submit(self,block,leases,inputs,device):
        result=Future();x,weights=inputs
        try:
            out=self.kernels.experts(self.store.gpu.data,[lease.value['slot'] for lease in leases],
                                     block,x,weights,self.limit)
            if self.asynchronous:return CudaCompletion(self.torch,out)
            self.torch.cuda.current_stream().synchronize();result.set_result(out)
        except BaseException:
            self.torch.cuda.current_stream().synchronize();raise
        return result
