"""Native mixed CPU/GPU dispatch, encoded staging, faults and GGUF pointers."""
from mana_engine.layout import native_artifact_path, project_path
import ctypes
import os
import unittest
from types import SimpleNamespace
from pathlib import Path
from mana_engine.core.weight_runtime import load_torch
from mana_engine.backends.shared.compiled_decoder import address, CompiledDecoder
from mana_engine.backends.shared.hf_expert_descriptor import CachedExpertPayload

t=load_torch()


@unittest.skipUnless(t.cuda.is_available(),'CUDA required')
class NativeExpertTests(unittest.TestCase):
    @t.inference_mode()
    def test_original_hf_encodings_mixed_dispatch_and_fault(self):
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        from mana_engine.backends.shared.hf_quant import HFKernels
        t.ops.load_library(str(native_artifact_path('build/hf/decode_runtime.dll')))
        ops=t.ops.mana_engine_decode
        cpu,gpu=HFCpuExperts(t,threads=2),HFKernels(t)
        device_kernels=ctypes.CDLL(str(native_artifact_path('build/hf/decode_device.dll')))
        t.manual_seed(892)
        try:
            for family,arch,bits in ((1,'mimo_v2',4),(2,'glm5_next',8),(1,'minimax_m2',8)):
                payloads,blocks,descriptors=[],[],[]
                h=f=128
                for e in range(3):
                    data={}
                    for name in ('gate_proj','up_proj','down_proj'):
                        if bits==4:
                            data[name+'_blocks']=t.randint(0,256,(f,h//2),dtype=t.uint8)
                            data[name+'_scales']=t.full((f,h//32),123,dtype=t.uint8)
                        else:
                            data[name+'.weight']=(t.randn(f,h)*.2).to(t.float8_e4m3fn)
                            data[name+'.weight_scale_inv']=t.full((1,1),.25)
                    block=t.cat([v.view(t.uint8).flatten() for v in data.values()]).pin_memory()
                    views,pos={},0
                    for name,value in data.items():
                        length=value.numel()*value.element_size()
                        views[name]=block[pos:pos+length].view(value.dtype).reshape(value.shape)
                        pos+=length
                    payload=CachedExpertPayload(views)
                    desc=[]
                    for name in ('gate_proj','up_proj','down_proj'):
                        desc.extend(cpu._cached_projection(payload,name).pointers)
                    descriptors.append(desc+[block.data_ptr()])
                    blocks.append(block)
                    payloads.append(payload)
                stride=blocks[0].numel()
                offsets=t.tensor([[p-blocks[0].data_ptr() if p else -1 for p in descriptors[0][:9]]])
                resident=blocks[0].cuda()
                host=t.tensor([descriptors],dtype=t.int64)
                device=t.zeros_like(host)
                device[0,0]=t.tensor([resident.data_ptr()+int(v) if v>=0 else 0 for v in offsets[0]]+
                                      [resident.data_ptr()])
                functions=[address(cpu.lib.hf_cpu_ffn)]+[address(getattr(gpu.dll,n)) for n in
                    ('hf_grouped_gated','hf_grouped_gemv','hf_ordered_sum')]+[0]
                ids=t.tensor([[2,0]],device='cuda')
                weights=t.tensor([[.35,.65]],device='cuda')
                x=(t.randn(1,h)*.4).bfloat16().cuda()
                gp=[CachedExpertPayload({n:v.cuda() for n,v in p.items()}) for p in payloads]
                expected_gpu=gpu.grouped_linear(gpu.grouped_gated_activation(x,[gp[0],gp[2]],architecture=arch,limit=1.1),
                    [gp[0],gp[2]],'down_proj')
                # Fully resident host tables can enqueue layer N+1 while layer
                # N still awaits host-submitted DMA. Cold graph creation must
                # drain that work, but subsequent replays must not add fences.
                cold=ops.create([family,2,3,h,f,2,0,2,0,stride,1100000,bits,2 if arch=='minimax_m2' else family],functions,
                    offsets.repeat(2,1),t.tensor([stride,stride]),t.tensor([0,0]))
                try:
                    ops.configure_handoff(cold,[address(getattr(gpu.dll,'hf_device_ffn_fp8_silu' if arch=='minimax_m2' else 'hf_device_ffn')),address(device_kernels.tm_decode_select),
                        address(device_kernels.tm_decode_join),address(device_kernels.tm_decode_select_only)])
                    ops.set_handoff(cold,True);ops.set_copy_engine(cold,True)
                    ops.set_transfer_graph(cold,True);ops.set_deferred(cold,True)
                    ops.publish(cold,host.repeat(2,1,1),device.repeat(2,1,1))
                    reference=gpu.ordered_weighted_sum(expected_gpu,weights,[1,0],
                        mode='bf16_step' if arch in ('glm5_next','minimax_m2') else 'fp32')
                    for repeat in range(3):
                        ops.begin(cold,0)
                        first=ops.experts(cold,0,x,ids,weights,0)
                        second=ops.experts(cold,1,x,ids,weights,0)
                        ops.end(cold)
                        t.testing.assert_close(first,reference,atol=0,rtol=0)
                        t.testing.assert_close(second,reference,atol=0,rtol=0)
                        self.assertEqual(ops.handoff_stats(cold)[6],2)
                finally:ops.close(cold)
                for quota,persistent,dma in ((q,p,d) for p,d in ((False,False),(True,False),(True,True)) for q in (0,1,2)):
                    shared_segment=None;shared_handle=0
                    if family==2:
                        from mana_engine.backends.shared.hf_decode_graph import CudaGraphSegment
                        shared_segment=CudaGraphSegment(t,lambda value:value*.125,keep_graph=True)
                        shared_output=shared_segment(x)
                        shared_handle=ops.graph_create(shared_segment.graph.raw_cuda_graph(),
                            list(shared_segment.static_inputs),[shared_output])
                    context=ops.create([family,1,3,h,f,2,quota,2,0,stride,1100000,bits,2 if arch=='minimax_m2' else family],functions,
                        offsets,t.tensor([stride]),t.tensor([0]))
                    try:
                        ops.configure_handoff(context,[address(getattr(gpu.dll,'hf_device_ffn_fp8_silu' if arch=='minimax_m2' else 'hf_device_ffn')),address(device_kernels.tm_decode_select),
                                                       address(device_kernels.tm_decode_join),address(device_kernels.tm_decode_select_only)])
                        ops.set_handoff(context,persistent)
                        ops.set_copy_engine(context,dma)
                        ops.set_transfer_graph(context,persistent)
                        ops.publish(context,t.zeros_like(host),t.zeros_like(device))
                        ops.begin(context,0)
                        self.assertEqual(ops.experts(context,0,x,ids,weights,shared_handle).numel(),0)
                        self.assertEqual(ops.fault(context),[0,2,0])
                        ops.end(context)
                        ops.publish(context,host,device)
                        ops.begin(context,0)
                        actual=ops.experts(context,0,x,ids,weights,shared_handle)
                        ops.end(context)
                        projected=expected_gpu.clone()
                        if quota:
                            projected[1]=cpu.compute(x.cpu(),[payloads[2]],arch,1.1)[0].cuda()
                        expected=gpu.ordered_weighted_sum(projected,weights,[1,0],
                            mode='bf16_step' if arch in ('glm5_next','minimax_m2') else 'fp32')
                        if shared_handle:expected=expected+x*.125
                        t.testing.assert_close(actual,expected,atol=0,rtol=0)
                        self.assertEqual(ops.stats(context)[1],int(quota>0))
                        if persistent:
                            for route in ((1,2),(2,1),(0,1),(0,2)):
                                ids.copy_(t.tensor([route],device='cuda'))
                                ordered=sorted(range(2),key=lambda i:route[i])
                                ps=[gp[route[i]] for i in ordered]
                                changed=gpu.grouped_linear(gpu.grouped_gated_activation(x,ps,
                                    architecture=arch,limit=1.1),ps,'down_proj')
                                used=0
                                for row,rank in enumerate(ordered):
                                    if route[rank]!=0 and used<quota:
                                        changed[row]=cpu.compute(x.cpu(),[payloads[route[rank]]],arch,1.1)[0].cuda()
                                        used+=1
                                changed=gpu.ordered_weighted_sum(changed,weights,ordered,
                                    mode='bf16_step' if arch in ('glm5_next','minimax_m2') else 'fp32')
                                if shared_handle:changed=changed+x*.125
                                ops.begin(context,0)
                                replay=ops.experts(context,0,x,ids,weights,shared_handle)
                                ops.end(context)
                                t.testing.assert_close(replay,changed,atol=0,rtol=0)
                            ids.copy_(t.tensor([[2,0]],device='cuda'))
                            for revised in (0,2,1,quota):
                                ops.configure_cpu(context,revised,address(cpu.lib.hf_cpu_ffn))
                                revised_rows=expected_gpu.clone()
                                if revised:
                                    revised_rows[1]=cpu.compute(x.cpu(),[payloads[2]],arch,1.1)[0].cuda()
                                revised_expected=gpu.ordered_weighted_sum(revised_rows,weights,[1,0],
                                    mode='bf16_step' if arch in ('glm5_next','minimax_m2') else 'fp32')
                                if shared_handle:revised_expected=revised_expected+x*.125
                                ops.begin(context,0)
                                with self.assertRaisesRegex(RuntimeError,'live'):
                                    ops.configure_cpu(context,0,address(cpu.lib.hf_cpu_ffn))
                                revised_actual=ops.experts(context,0,x,ids,weights,shared_handle)
                                ops.end(context)
                                t.testing.assert_close(revised_actual,revised_expected,atol=0,rtol=0)
                            with self.assertRaisesRegex(RuntimeError,'invalid'):
                                ops.configure_cpu(context,3,address(cpu.lib.hf_cpu_ffn))
                            if dma:
                                ids.copy_(t.tensor([[2,2]],device='cuda'))
                                ops.begin(context,0)
                                ops.experts(context,0,x,ids,weights,shared_handle)
                                with self.assertRaisesRegex(RuntimeError,'duplicate persistent route'):
                                    ops.end(context)
                                ids.copy_(t.tensor([[2,0]],device='cuda'))
                                ops.begin(context,0)
                                replay=ops.experts(context,0,x,ids,weights,shared_handle)
                                ops.end(context)
                                t.testing.assert_close(replay,expected,atol=0,rtol=0)
                            if persistent and dma and quota>=1 and os.environ.get('MANA_ENGINE_HF_SUPPLY','1')!='0':
                                self.assertGreater(ops.handoff_stats(context)[7],0)
                            ops.set_deferred(context,True)
                            ops.publish(context,t.zeros_like(host),t.zeros_like(device))
                            ops.begin(context,0);ops.token_begin(context)
                            self.assertEqual(ops.experts(context,0,x,ids,weights,shared_handle).numel(),h)
                            self.assertFalse(ops.token_complete(context))
                            ops.token_rollback(context);ops.end(context)
                            self.assertEqual(ops.trace(context),[])
                            self.assertEqual(ops.fault(context),[0,2,0])
                            ops.publish(context,host,device)
                            ops.begin(context,0);ops.token_begin(context)
                            resumed=ops.experts(context,0,x,ids,weights,shared_handle)
                            self.assertTrue(ops.token_complete(context));ops.end(context)
                            t.testing.assert_close(resumed,expected,atol=0,rtol=0)
                    finally:
                        ops.close(context)
                        if shared_handle:ops.close(shared_handle)
                        if shared_segment:shared_segment.close()
                # A real bounded arena must replace only the unneeded slot,
                # keeping every other exported address leased across the fault.
                from mana_engine.core.budget import BudgetManager
                from mana_engine.backends.minimax.minimax_runtime import ExpertArena
                budget=BudgetManager(2**20,2**20)
                host_arena=ExpertArena(t,budget,'ram',2*stride,stride,'retained')
                gpu_arena=ExpertArena(t,budget,'gpu',2*stride,stride,'retained')
                from mana_engine.core.cuda_upload import RegisteredPrefix
                registration=RegisteredPrefix(t,host_arena,2*stride,chunk_bytes=4096)
                def acquire(key):
                    return host_arena.acquire(key,lambda dest:dest.copy_(blocks[key[1]]))
                for expert in (0,1):
                    acquire((0,expert)).close()
                    registration.grow()
                gpu_arena.acquire((0,0),lambda dest:dest.copy_(resident)).close()
                context=ops.create([family,1,3,h,f,2,0,2,0,stride,1100000,bits,2 if arch=='minimax_m2' else family],functions,
                    offsets,t.tensor([stride]),t.tensor([0]))
                ops.configure_handoff(context,[address(getattr(gpu.dll,'hf_device_ffn_fp8_silu' if arch=='minimax_m2' else 'hf_device_ffn')),address(device_kernels.tm_decode_select),
                                               address(device_kernels.tm_decode_join),address(device_kernels.tm_decode_select_only)])
                ops.set_handoff(context,True);ops.set_transfer_graph(context,True)
                ops.set_copy_engine(context,True)
                ops.set_registration(context,registration.regions,registration.ends)
                owner=CompiledDecoder.__new__(CompiledDecoder)
                owner.family,owner.t,owner.ops,owner.ctx=family,t,ops,context
                owner.store=SimpleNamespace(host=host_arena,gpu=gpu_arena,_acquire_host=acquire,upload_bytes=0)
                owner.layers,owner.experts,owner.topk=1,3,2
                owner.active,owner.pins,owner.faults=False,{},0
                owner.committed_upload_bytes=0
                owner._spec={'sparse':[True]}
                owner._descriptor=lambda value,key: [value['data'].data_ptr()+int(v) if v>=0 else 0
                    for v in offsets[0]]+[value['data'].data_ptr()]
                try:
                    host_arena.retain()
                    gpu_arena.retain()
                    owner._publish()
                    saved=host_arena.cache.entries[0,0]
                    ops.begin(context,0)
                    self.assertEqual(ops.experts(context,0,x,ids,weights,0).numel(),0)
                    ops.end(context)
                    owner._resolve()
                    self.assertIs(host_arena.cache.entries[0,0],saved)
                    self.assertGreater(saved.pins,0)
                    self.assertNotIn((0,1),host_arena.cache.entries)
                    self.assertIn((0,2),host_arena.cache.entries)
                    ops.begin(context,0)
                    result=ops.experts(context,0,x,ids,weights,0)
                    ops.end(context)
                    expected_all_gpu=gpu.ordered_weighted_sum(expected_gpu,weights,[1,0],
                        mode='bf16_step' if arch in ('glm5_next','minimax_m2') else 'fp32')
                    t.testing.assert_close(result,expected_all_gpu,atol=0,rtol=0)
                    owner._commit()
                    self.assertEqual(host_arena.cache.history[0,2],1,
                        'fault admission and completed expert must count as one demand')
                finally:
                    owner.release()
                    ops.close(context)
                    registration.close()
                    gpu_arena.close()
                    host_arena.close()
        finally:
            cpu.close()


class NativeCacheCommitTests(unittest.TestCase):
    def test_partial_token_keeps_previous_retention_boundary(self):
        from mana_engine.core.budget import BudgetManager
        from mana_engine.core.weight_runtime import BoundedCache
        budget=BudgetManager(100,100)
        caches=[BoundedCache(budget,tier,20,'test',adaptive=True) for tier in ('ram','gpu')]
        for layer in (0,1):
            caches[0].acquire((layer,0),1,lambda:object()).close()
        for cache in caches:
            cache.freeze_retention()
        pins=[caches[0].cache.acquire((layer,0)) for layer in (0,1)]
        trace=[0,0]
        owner=CompiledDecoder.__new__(CompiledDecoder)
        owner.ops=SimpleNamespace(trace=lambda _:trace,stats=lambda _:[0]*8)
        owner.ctx,owner.topk=0,1
        owner._spec={'sparse':[True,True]}
        owner.committed_upload_bytes=0
        owner.loaded_accesses=set()
        owner.store=SimpleNamespace(host=SimpleNamespace(cache=caches[0]),
                                    gpu=SimpleNamespace(cache=caches[1]),upload_bytes=0)
        try:
            before=len(caches[0].recent)
            owner._commit()
            self.assertEqual(len(caches[0].recent),before)
            self.assertFalse(caches[0]._retention_dirty,
                'a mid-token SSD fault must not materialize a new retained set')
            trace[:]=[1,0]
            owner._commit()
            self.assertEqual(len(caches[0].recent),before+1)
            self.assertEqual(dict(caches[0].recent[-1]),{(0,0):1,(1,0):1})
        finally:
            for entry in pins:
                caches[0].cache.release(entry)
            for cache in caches:
                cache.close()


if __name__=='__main__':
    unittest.main()
