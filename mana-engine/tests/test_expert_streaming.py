"""Force real asynchronous arena eviction with only two host expert slots."""
from mana_engine.layout import native_artifact_path
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


class StreamingArenaTests(unittest.TestCase):
    registered=False
    decode_mode=None
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        cls.t=load_torch()
        root=Path(__file__).resolve().parents[1]
        if not cls.t.cuda.is_available() or not all(native_artifact_path(f'build/{b}/quant_cuda.dll').exists() for b in ('minimax','deepseek')):
            raise unittest.SkipTest('optional native CUDA kernels not available')

    def test_minimax_eviction_preserves_pending_batch_weights(self):
        from mana_engine.core.weights import Quantization, TensorLayout, WeightGroup
        from mana_engine.backends.minimax.minimax_runtime import MiniMaxWeights, MiniMaxBatchExecutor
        from mana_engine.backends.minimax.minimax_quant import QuantKernels
        from mana_engine.core.execution import WeightLease, submit_expert
        t=self.t;q=QuantKernels(t);t.manual_seed(871)
        h,f,count=512,256,24;tensors=[];pos=0
        for role in ('gate','up','down'):
            size=h*f//256*144;shape=(h,f) if role=='down' else (f,h)
            tensors.append(TensorLayout(role,'experts.bin',pos,size,size,shape,Quantization('ggml-Q4_K','12',256)))
            pos+=size
        packed=t.randint(0,256,(count,pos),dtype=t.uint8)
        scales=t.tensor([.001],dtype=t.float16).view(t.uint8)
        for row in packed:
            b=row.view(-1,144);b[:,:2]=scales;b[:,2:4]=scales
        from dataclasses import replace
        # This fixture interleaves complete experts in one file; each tensor's
        # expert stride is the complete encoded expert, not one projection.
        group=WeightGroup('test','expert',0,count,tuple(replace(v,stride=pos) for v in tensors),pos,pos,'swiglu')
        reference=packed.cuda();x=t.randn(1,h,device='cuda')
        with tempfile.TemporaryDirectory() as directory:
            Path(directory,'experts.bin').write_bytes(packed.numpy().tobytes())
            index=SimpleNamespace(root=Path(directory),groups={0:group},dense={},config={'expert_used_count':8})
            store=MiniMaxWeights(index,t,q,128*2**20+2*pos,8*pos,0,0,'retained',direct=False)
            if self.registered:
                from mana_engine.core.cuda_upload import RegisteredPrefix
                store.uploader.registered=RegisteredPrefix(t,store.host,2*pos,chunk_bytes=4096)
            executor=MiniMaxBatchExecutor(store,q,t)
            from mana_engine.core.gpu_decode import DecodePipeline
            pipeline=DecodePipeline(store,executor,t,'minimax');pipeline.mode=self.decode_mode
            try:
                for order in (list(range(8)),list(range(8,16)),[0,16,1,17,2,18,3,19],list(range(7,-1,-1))):
                    leases=[]
                    try:
                        if self.decode_mode:
                            actual=pipeline.run(0,order,group.block(0),x)
                            pipeline.drain()
                        else:
                            for e in order:
                                block,lease=store.acquire(0,e);leases.append(lease)
                            owner=WeightLease(leases,lambda:[lease.close() for lease in leases])
                            with submit_expert(executor,block,owner,x,'cuda') as ticket:actual=ticket.result()
                        expected=q.experts(reference,order,group.block(0),x)
                        self.assertTrue(t.equal(actual,expected))
                    finally:
                        t.cuda.synchronize()
                        for lease in leases:lease.close()
                    store.retain()
                self.assertGreater(store.host.cache.evictions,0)
                self.assertGreater(store.gpu.cache.evictions,0)
                self.assertLessEqual(store.host.cache.used,2*pos)
                self.assertTrue(all(e.pins==0 for e in store.gpu.cache.entries.values()))
                if self.registered:
                    store.uploader.flush()
                    self.assertGreater(store.uploader.direct_bytes,0)
                    self.assertTrue(all(e.pins==0 for e in store.host.cache.entries.values()))
            finally:pipeline.close();store.close()

    def test_deepseek_eviction_preserves_original_scales_and_order(self):
        from mana_engine.core.weights import Quantization, TensorLayout, WeightGroup
        from mana_engine.backends.deepseek.deepseek_runtime import DeepSeekWeights, DeepSeekBatchExecutor
        from mana_engine.adapters.deepseek.deepseek_ops import DeepSeekKernels, install
        from mana_engine.core.execution import WeightLease, submit_expert
        t=self.t;k=DeepSeekKernels();install(k);t.manual_seed(872)
        h,f,count=512,256,18;tensors=[];pos=0
        for role in ('w1','w2','w3'):
            n,c=(h,f) if role=='w2' else (f,h)
            for suffix,shape,size in [('weight',(n,c),n*c//2),('scale',(n,c//32),n*c//32)]:
                tensors.append(TensorLayout(role+'.'+suffix,'experts.bin',pos,size,size,shape,
                    Quantization('deepseek-mxfp4','uint8',32)))
                pos+=size
        packed=t.randint(0,256,(count,pos),dtype=t.uint8)
        offset=0
        for tensor in tensors:
            if tensor.role.endswith('.scale'):packed[:,offset:offset+tensor.nbytes].random_(120,125)
            offset+=tensor.nbytes
        from dataclasses import replace
        groups={(0,e):WeightGroup(str(e),'expert',0,1,tuple(replace(v,offset=v.offset+e*pos) for v in tensors),
            pos,pos,'deepseek-v4-weighted-clipped-swiglu') for e in range(count)}
        reference=packed.cuda();x=t.randn(1,h,device='cuda').bfloat16();weights=t.rand(1,6,device='cuda')
        with tempfile.TemporaryDirectory() as directory:
            Path(directory,'experts.bin').write_bytes(packed.numpy().tobytes())
            index=SimpleNamespace(root=Path(directory),groups=groups,dense={},config={'num_experts_per_tok':6})
            store=DeepSeekWeights(index,t,{},128*2**20+2*pos,6*pos,0,0,'retained',direct=False)
            if self.registered:
                from mana_engine.core.cuda_upload import RegisteredPrefix
                store.uploader.registered=RegisteredPrefix(t,store.host,2*pos,chunk_bytes=4096)
            executor=DeepSeekBatchExecutor(store,k,t,1.5)
            from mana_engine.core.gpu_decode import DecodePipeline
            pipeline=DecodePipeline(store,executor,t,'deepseek');pipeline.mode=self.decode_mode
            try:
                for order in (list(range(6)),list(range(6,12)),[0,12,1,13,2,14],list(range(5,-1,-1))):
                    leases=[]
                    try:
                        if self.decode_mode:
                            actual=pipeline.run(0,order,groups[0,0].block(0),x,weights)
                            pipeline.drain()
                        else:
                            for e in order:
                                block,lease=store.acquire(0,e);leases.append(lease)
                            owner=WeightLease(leases,lambda:[lease.close() for lease in leases])
                            with submit_expert(executor,block,owner,(x,weights),'cuda') as ticket:actual=ticket.result()
                        expected=k.experts(reference,order,groups[0,0].block(0),x,weights,1.5)
                        self.assertTrue(t.equal(actual,expected))
                    finally:
                        t.cuda.synchronize()
                        for lease in leases:lease.close()
                    store.retain()
                self.assertGreater(store.host.cache.evictions,0)
                self.assertGreater(store.gpu.cache.evictions,0)
                self.assertLessEqual(store.host.cache.used,2*pos)
                self.assertTrue(all(e.pins==0 for e in store.gpu.cache.entries.values()))
                if self.registered:
                    store.uploader.flush()
                    self.assertGreater(store.uploader.direct_bytes,0)
                    self.assertTrue(all(e.pins==0 for e in store.host.cache.entries.values()))
            finally:pipeline.close();store.close()


class RegisteredStreamingTests(StreamingArenaTests):
    registered=True

    def test_upload_spanning_two_registered_mappings(self):
        from mana_engine.core.cuda_upload import RegisteredPrefix, StagedUploader
        from mana_engine.core.virtual_arena import VirtualArena
        from mana_engine.core.execution import WeightLease
        t=self.t;arena=VirtualArena(128*1024);uploader=StagedUploader(t,t.empty(64*1024,dtype=t.uint8,pin_memory=True))
        registration=RegisteredPrefix(t,SimpleNamespace(virtual=arena,slots=2,stride=64*1024),128*1024,chunk_bytes=64*1024)
        uploader.registered=registration
        host=source=None
        try:
            arena.commit_through(64*1024);registration.grow()
            arena.commit_through(128*1024);registration.grow()
            host=t.frombuffer(arena.buffer,dtype=t.uint8);host.copy_((t.arange(host.numel())%251).byte())
            source=host[48*1024:80*1024];out=t.empty_like(source,device='cuda');released=[]
            owner=WeightLease(source,lambda:released.append(True))
            self.assertTrue(uploader.copy(out,source,source.numel(),owner))
            self.assertEqual(released,[])
            uploader.flush();self.assertEqual(released,[True]);self.assertTrue(t.equal(out.cpu(),source))
        finally:
            uploader.close();source=host=None;arena.close()


class RegisteredAsyncStreamingTests(RegisteredStreamingTests):
    decode_mode='async'


class AsyncStreamingTests(StreamingArenaTests):
    decode_mode='async'


if __name__=='__main__':unittest.main()
