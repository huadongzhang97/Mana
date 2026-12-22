from mana_engine.layout import native_artifact_path, project_path
import unittest
import threading
import ctypes
from pathlib import Path
from types import SimpleNamespace


class MiniMaxCpuTests(unittest.TestCase):
    def test_hybrid_orders_outputs_and_drains_failures_before_releasing_weights(self):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.minimax.minimax_hybrid import MiniMaxHybrid
        t=load_torch()
        if not t.cuda.is_available():
            self.skipTest('CUDA required')
        for failure,slots in ((None,16),('cpu',16),('gpu',16),(None,2)):
            leases=[]
            ready=threading.Event()
            class Lease:
                def __init__(self,e):
                    self.value={'data':t.tensor([e],dtype=t.uint8)}
                    self.closed=False
                def close(self):
                    self.closed=True
            def acquire(layer,e):
                lease=Lease(e)
                leases.append(lease)
                return None,lease
            def gpu(layer,ids,block,x):
                ready.set()
                if failure=='gpu':
                    raise RuntimeError('injected GPU failure')
                return t.stack([t.full((256,),e+1.,device='cuda') for e in ids])
            store=SimpleNamespace(host=SimpleNamespace(slots=slots),
                gpu=SimpleNamespace(cache=SimpleNamespace(entries={(0,1):object()})),
                uploader=SimpleNamespace(reap=lambda **kw:None),acquire_host=acquire)
            model=SimpleNamespace(torch=t,cpu_threads=1,cpu_experts=2,store=store,
                config={'embedding_length':256,'expert_used_count':3},
                decode=SimpleNamespace(drain=lambda:None,run=gpu))
            hybrid=MiniMaxHybrid(model)
            def compute(x,values,block,out):
                self.assertTrue(ready.wait(5),'GPU branch was not enqueued alongside CPU work')
                self.assertTrue(all(not lease.closed for lease in leases))
                if failure=='cpu':
                    raise RuntimeError('injected CPU failure')
                for i,value in enumerate(values):
                    out[i].fill_(int(value[0])+1.)
                return out
            hybrid.cpu=SimpleNamespace(compute=compute)
            try:
                x=t.ones(1,256,device='cuda')
                ids=hybrid.route(t.tensor([[2,1,0]],device='cuda'),x)[0]
                if failure:
                    with self.assertRaisesRegex(RuntimeError,'injected'):
                        hybrid.run(0,ids,None,x)
                else:
                    out=hybrid.run(0,ids,None,x)
                    t.testing.assert_close(out.cpu(),t.tensor([3.,2.,1.])[:,None].expand(3,256))
                self.assertTrue(all(lease.closed for lease in leases))
                if slots==2:
                    self.assertEqual(leases,[])
            finally:
                hybrid.close()

    def test_original_formats_and_cuda_expert_comparison(self):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.minimax.minimax_hybrid import MiniMaxCpu
        from mana_engine.backends.minimax.minimax_quant import QuantKernels
        t=load_torch()
        if not t.cuda.is_available() or not (native_artifact_path('build/minimax/cpu_ffn.dll')).exists():
            self.skipTest('MiniMax CPU/CUDA kernels required')
        q=QuantKernels(t)
        t.manual_seed(20261020)
        h,f,n=512,768,3
        for down_type in (12,13,14):
            tensors=[]
            for role,shape,typ in [('gate',(f,h),12),('up',(f,h),12),('down',(h,f),down_type)]:
                size=shape[0]*shape[1]//256*{12:144,13:176,14:210}[typ]
                tensors.append(SimpleNamespace(role=role,shape=shape,nbytes=size,
                    quantization=SimpleNamespace(storage_dtype=str(typ))))
            stride=sum(v.nbytes for v in tensors)
            block=SimpleNamespace(tensors=tensors,encoded_bytes=stride)
            arena=t.randint(0,256,(n,stride),dtype=t.uint8)
            for row in arena:
                offset=0
                for tensor in tensors:
                    typ=int(tensor.quantization.storage_dtype)
                    blocks=row[offset:offset+tensor.nbytes].view(-1,{12:144,13:176,14:210}[typ])
                    half=t.tensor([.001],dtype=t.float16).view(t.uint8)
                    if typ==14:
                        blocks[:,-2:]=half
                    else:
                        blocks[:,:2]=half
                        blocks[:,2:4]=half
                    offset+=tensor.nbytes
            x=t.randn(1,h)*.2
            order=[2,0,1]
            device_arena,device_x=arena.cuda(),x.cuda()
            expected=q.experts(device_arena,order,block,device_x).cpu()
            pointer_kernel=q.gpu.tm_cuda_moe_pointers
            pointer_kernel.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*6+[ctypes.c_void_p]
            pointers=(ctypes.c_uint64*n)(*(device_arena[e].data_ptr() for e in order))
            mid=t.empty((n,f),device='cuda')
            output=t.empty((n,h),device='cuda')
            self.assertEqual(pointer_kernel(pointers,device_x.data_ptr(),mid.data_ptr(),output.data_ptr(),
                h,f,n,down_type,tensors[0].nbytes,tensors[0].nbytes+tensors[1].nbytes,
                t.cuda.current_stream().cuda_stream),0)
            t.testing.assert_close(output.cpu(),expected,atol=0,rtol=0)
            # The persistent path uses device-side descriptor selection and
            # mixed CPU/GPU rows, including every supported down encoding.
            from mana_engine.backends.shared.compiled_decoder import address
            root=Path(__file__).resolve().parents[1]
            t.ops.load_library(str(native_artifact_path('build/hf/decode_runtime.dll')))
            ops=t.ops.mana_engine_decode
            device=ctypes.CDLL(str(native_artifact_path('build/hf/decode_device.dll')))
            backend=MiniMaxCpu(t,2)
            pinned=arena.pin_memory()
            offsets=t.tensor([[0,-1,-1,tensors[0].nbytes,-1,-1,
                               tensors[0].nbytes+tensors[1].nbytes,-1,-1]],dtype=t.int64)
            host=t.zeros((1,n,10),dtype=t.int64);gpu=t.zeros_like(host)
            for e in range(n):
                base=pinned[e].data_ptr()
                host[0,e]=t.tensor([base+int(v) if v>=0 else 0 for v in offsets[0]]+[base])
            base=device_arena[0].data_ptr()
            gpu[0,0]=t.tensor([base+int(v) if v>=0 else 0 for v in offsets[0]]+[base])
            ctx=ops.create([0,1,n,h,f,n,2,2,t.cuda.current_device(),stride,1100000],
                [address(backend.dll.tm_cpu_ffn),0,0,0,address(q.gpu.tm_cuda_moe_pointers)],
                offsets,t.tensor([stride]),t.tensor([down_type]))
            try:
                ops.configure_handoff(ctx,[address(q.gpu.tm_cuda_moe_device),address(device.tm_decode_select),address(device.tm_decode_join)])
                ops.publish(ctx,host,gpu)
                routes=t.tensor([order],device='cuda');weights=t.tensor([[.2,.3,.5]],device='cuda')
                results=[]
                for persistent in (False,True):
                    ops.set_handoff(ctx,persistent);ops.set_transfer_graph(ctx,persistent)
                    ops.begin(ctx,0)
                    results.append(ops.experts(ctx,0,device_x,routes,weights,0).clone())
                    ops.end(ctx)
                t.testing.assert_close(results[1],results[0],rtol=0,atol=0)
            finally:ops.close(ctx)
            previous=None
            for threads in (1,4,16):
                cpu=MiniMaxCpu(t,threads)
                actual=cpu.compute(x,[arena[e] for e in order],block,t.empty(n,h))
                # CPU libm and CUDA expf need not have identical final bits.
                # Cancellation can magnify relative error on near-zero rows;
                # check whole-vector error as well as scaled maximum error.
                difference=actual-expected
                self.assertTrue(t.isfinite(actual).all().item())
                self.assertLess(float(difference.norm()/expected.norm()),2e-6)
                self.assertLess(float(difference.abs().max()/expected.abs().max()),2e-6)
                if previous is not None:
                    t.testing.assert_close(actual,previous,atol=0,rtol=0)
                previous=actual.clone()
                with self.assertRaises(ValueError):
                    cpu.compute(x.bfloat16(),[arena[e] for e in order],block,t.empty(n,h))


if __name__=='__main__':
    unittest.main()
