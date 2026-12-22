"""Bounded double-buffered H2D copies with explicit staging lifetimes.

GPU destinations belong to leased arenas. Their owners must fence consumers
before recycling a slot. Uploads join the current compute stream via events;
the host only waits when reusing one of the two pinned staging slots.
"""
import time
from bisect import bisect_right


class RegisteredPrefix:
    """Pin already committed RAM pages in place, within the existing arena.

    No additional weight copy and no preloading of unused expert slots. CUDA
    registration is released before the underlying VirtualArena is destroyed.
    """
    def __init__(self,torch,arena,limit,chunk_bytes=64*2**20):
        if arena.virtual is None:raise ValueError('registered host prefix requires a virtual host arena')
        if chunk_bytes<4096 or chunk_bytes%4096 or limit<0:raise ValueError('invalid bounded registration size')
        self.torch,self.arena=torch,arena
        self.chunk=chunk_bytes;self.limit=min(int(limit),arena.slots*arena.stride)//self.chunk*self.chunk
        self.bytes=0;self.regions=[];self.ends=[];self.seconds=0.

    def grow(self):
        end=min(self.limit,self.arena.virtual.committed//self.chunk*self.chunk)
        if end<=self.bytes:return
        pointer=self.arena.virtual.address+self.bytes;started=time.perf_counter()
        code=int(self.torch.cuda.cudart().cudaHostRegister(pointer,end-self.bytes,1))
        self.seconds+=time.perf_counter()-started
        if code:raise RuntimeError('bounded host registration failed: %d'%code)
        self.regions.append(pointer);self.ends.append(self.arena.virtual.address+end);self.bytes=end

    def contains(self,source,n):
        return self.arena.virtual.address<=source.data_ptr() and source.data_ptr()+n<=self.arena.virtual.address+self.bytes

    def segments(self,source,n):
        # A single CUDA memcpy must not span separately registered mappings.
        pointer=source.data_ptr();region=bisect_right(self.regions,pointer)-1;offset=0
        while offset<n:
            take=min(n-offset,self.ends[region]-pointer-offset)
            if take<=0:raise ValueError('invalid registered upload range')
            yield offset,take
            offset+=take;region+=1

    def close(self):
        while self.regions:
            code=int(self.torch.cuda.cudart().cudaHostUnregister(self.regions[-1]))
            if code:raise RuntimeError('bounded host unregister failed: %d'%code)
            self.regions.pop()
            self.ends.pop()
        self.bytes=0


class StagedUploader:
    def __init__(self, torch, staging):
        if staging.device.type!='cpu' or not staging.is_pinned() or not staging.is_contiguous():
            raise ValueError('upload staging must be contiguous pinned CPU memory')
        self.torch=torch
        self.buffers=staging.reshape(2,-1)
        self.stream=torch.cuda.Stream()
        self.starts=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.ends=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.active=[False,False]
        self.next=0
        self.device_seconds=0.
        self.reuse_wait_seconds=0.
        self.host_copy_seconds=0.
        self.registered=None;self.use_registered=True;self.pending=[];self.direct_bytes=0

    def reap(self,max_pending=8,force=False):
        while self.pending:
            start,end,owner=self.pending[0]
            if not force and len(self.pending)<max_pending and not end.query():break
            end.synchronize();self.device_seconds+=start.elapsed_time(end)/1000
            owner.close();self.pending.pop(0)

    def _finish(self, slot):
        if self.active[slot]:
            started=time.perf_counter()
            self.ends[slot].synchronize()
            self.reuse_wait_seconds+=time.perf_counter()-started
            self.device_seconds+=self.starts[slot].elapsed_time(self.ends[slot])/1000
            self.active[slot]=False

    def copy(self, destination, source, n,owner=None):
        if (n<=0 or n>self.buffers.shape[1] or n>source.numel() or n>destination.numel()
                or source.dtype!=self.torch.uint8 or destination.dtype!=self.torch.uint8
                or source.device.type!='cpu' or destination.device.type!='cuda'
                or not source.is_contiguous() or not destination.is_contiguous()):
            raise ValueError('invalid bounded expert upload')
        if self.registered:
            self.registered.grow()
            if self.use_registered and self.registered.contains(source,n):
                start=self.torch.cuda.Event(enable_timing=True);end=self.torch.cuda.Event(enable_timing=True)
                try:
                    with self.torch.cuda.stream(self.stream):
                        start.record(self.stream)
                        for offset,take in self.registered.segments(source,n):
                            destination[offset:offset+take].copy_(source[offset:offset+take],non_blocking=True)
                        end.record(self.stream)
                    self.torch.cuda.current_stream().wait_event(end)
                    self.direct_bytes+=n
                    if owner is None:
                        end.synchronize();self.device_seconds+=start.elapsed_time(end)/1000
                        return False
                    self.pending.append((start,end,owner))
                    return True
                except BaseException:
                    self.stream.synchronize();raise
        slot=self.next;self.next=1-slot
        self._finish(slot)
        buffer=self.buffers[slot,:n]
        started=time.perf_counter()
        buffer.copy_(source[:n])
        self.host_copy_seconds+=time.perf_counter()-started
        try:
            with self.torch.cuda.stream(self.stream):
                self.starts[slot].record(self.stream)
                destination[:n].copy_(buffer,non_blocking=True)
                self.ends[slot].record(self.stream)
            self.active[slot]=True
            self.torch.cuda.current_stream().wait_event(self.ends[slot])
        except BaseException:
            self.stream.synchronize()
            raise

    def flush(self):
        for slot in range(2):self._finish(slot)
        self.reap(force=True)

    def registration_stats(self):
        r=self.registered
        return dict(limit_bytes=r.limit if r else 0,registered_bytes=r.bytes if r else 0,
                    register_seconds_total=r.seconds if r else 0.,direct_upload_bytes_total=self.direct_bytes,
                    allocation_scope='existing host arena; no additional weight copy')

    def close(self):
        self.stream.synchronize()
        self.flush()
        if self.registered:self.registered.close();self.registered=None
        self.buffers=None
