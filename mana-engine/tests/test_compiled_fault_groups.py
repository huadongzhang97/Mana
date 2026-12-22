"""Group rollback must preserve completed groups and recover bounded missing routes."""
from mana_engine.layout import native_artifact_path, project_path
import ctypes,unittest
from pathlib import Path
from mana_engine.core.weight_runtime import load_torch
from mana_engine.backends.shared.compiled_decoder import address
t=load_torch()

@unittest.skipUnless(t.cuda.is_available(),'CUDA required')
class FaultGroupTests(unittest.TestCase):
    @t.inference_mode()
    def test_group_fault_replays_only_group_and_preserves_sliding_history(self):
        for family in (0,1,2):
            with self.subTest(attention_family=family):self.exercise_group(family)

    @t.inference_mode()
    def test_group_larger_than_host_capacity_keeps_making_progress(self):
        for family in (0,1,2):
            with self.subTest(attention_family=family):
                self.exercise_group(family,one_slot=True)

    def exercise_group(self,family,one_slot=False):
        from mana_engine.backends.shared.hf_quant import HFKernels
        from mana_engine.backends.shared.hf_decode_graph import CudaGraphSegment
        t.ops.load_library(str(native_artifact_path('build/hf/decode_runtime.dll').resolve()))
        from mana_engine.backends.shared.compiled_decode_program import DecodeProgram
        ops=t.ops.mana_engine_decode;gpu=HFKernels(t)
        kernels=ctypes.CDLL(str(native_artifact_path('build/hf/decode_device.dll').resolve()))
        # Exact finite FP8 zero experts; attention and residuals still evolve.
        layers,h,m,experts=6,128,128,2
        blocks=[];desc=[]
        for layer in range(layers):
            block=t.zeros(3*(h*m+4),device='cuda',dtype=t.uint8);blocks.append(block)
            row=[]
            for part in range(3):
                off=part*(h*m+4);block[off+h*m:off+h*m+4].view(t.float32).fill_(1.)
                row.extend([block.data_ptr()+off,block.data_ptr()+off+h*m,0])
            desc.append(row+[block.data_ptr()])
        functions=[0]+[address(getattr(gpu.dll,n)) for n in ('hf_grouped_gated','hf_grouped_gemv','hf_ordered_sum')]+[0]
        # family 2 expert math with a family 1 attention/control program.
        ctx=ops.create([2,layers,experts,h,m,1,0,1,0,blocks[0].numel(),7000000],functions,
            t.full((layers,9),-1,dtype=t.int64),t.full((layers,),blocks[0].numel(),dtype=t.int64),t.zeros(layers,dtype=t.int64))
        ops.configure_handoff(ctx,[address(gpu.dll.hf_device_ffn),address(kernels.tm_decode_select),address(kernels.tm_decode_join),address(kernels.tm_decode_select_only)])
        ops.set_handoff(ctx,True);ops.set_transfer_graph(ctx,True)
        ops.set_copy_engine(ctx,True);ops.set_incremental_refresh(ctx,True)
        empty=t.empty(0,device='cuda');segments=[];handles=[]
        def graph(fn,inputs):
            seg=CudaGraphSegment(t,fn,keep_graph=True);out=seg(*inputs)
            out=list(out) if isinstance(out,tuple) else [out]
            handle=ops.graph_create(seg.graph.raw_cuda_graph(),list(seg.static_inputs),out)
            segments.append(seg);handles.append(handle);return handle
        token=t.zeros(1,device='cuda',dtype=t.int64);x=t.full((1,h),.03,device='cuda',dtype=t.bfloat16)
        phase=t.ones((1,1,h),device='cuda',dtype=t.bfloat16)
        embedding=graph(lambda ids:t.ones((1,h),device=ids.device,dtype=t.bfloat16)*(ids.to(t.bfloat16)[:,None]+1)*.01,[token])
        phase_handle=graph(lambda ids:(t.ones((1,1,h),device=ids.device,dtype=t.bfloat16),t.zeros((1,1,h),device=ids.device,dtype=t.bfloat16)),[token])
        head=graph(lambda value:(value[:,:16].float(),value),[x])
        recurrent=t.zeros((layers,1,h),device='cuda',dtype=t.float32)
        conv=t.zeros_like(recurrent)
        saved_recurrent=t.zeros_like(recurrent);saved_conv=t.zeros_like(conv)
        def checkpoint(ids):
            saved_recurrent.copy_(recurrent);saved_conv.copy_(conv)
            return ids
        def rollback(ids):
            recurrent.copy_(saved_recurrent);conv.copy_(saved_conv)
            return ids
        graphs=[]
        for layer in range(layers):
            if family==2:
                # Stateful graph bodies exercise the same rollback contract as
                # GLM conv/recurrent buffers, including replay of a failed group.
                def attention(value,layer=layer):
                    conv[layer].mul_(.5).add_(value.float()*.1)
                    recurrent[layer].mul_(.75).add_(conv[layer])
                    return recurrent[layer].to(value.dtype)
                pre=graph(lambda value:(value+0,value,value),[x])
                attn=graph(attention,[x])
                post=graph(lambda residual,value,a,b:(residual+value,residual,a,b,
                    t.zeros((1,1),device=residual.device,dtype=t.int64),
                    t.ones((1,1),device=residual.device)),[x,x,x,x])
                after=graph(lambda residual,value,a,b:residual+value,[x,x,x,x])
                graphs.append([pre,post,after,attn,0,0,0])
                continue
            pre=graph(lambda value,cos,sin:(value.reshape(1,1,h)*.1,value.reshape(1,1,h)*.2,value.reshape(1,1,h)*.3),[x,phase,phase])
            post=graph(lambda residual,attention:(residual+attention,residual,
                t.zeros((1,1),device=residual.device,dtype=t.int64),t.ones((1,1),device=residual.device)),[x,x])
            graphs.append([pre,post,0,0,0,0,0])
        spec=dict(family=family,layer_count=layers,context=20,ctx=ctx,pool_size=1,index_topk=1,index_dim=1,
            dequant_fn=0,gemv_fn=0,embedding=embedding,head=head,phase0=phase_handle,phase1=phase_handle,
            checkpoint=0,rollback=0,graphs=graphs,geometry=[[1,1,h,h,3]]*layers,sparse=[True]*layers,
            kv=empty,cos=empty,sin=empty,empty=empty)
        for name in ('keys','values','sinks','latents','index_keys','index_gates','pooled','apes','kv_weights','kv_scales'):spec[name]=[empty]*layers
        if family==2:
            spec['geometry']=[[1,1,h,h,-1]]*layers
            spec['checkpoint']=graph(checkpoint,[token])
            spec['rollback']=graph(rollback,[token])
        if family==0:
            spec['kv']=t.zeros((layers,2,1,20,h),device='cuda',dtype=t.bfloat16)
            spec['cos']=t.ones((20,h),device='cuda',dtype=t.bfloat16)
            spec['sin']=t.zeros_like(spec['cos'])
        program=t.jit.script(DecodeProgram(spec));program.fault_group=2
        length=6 if one_slot else 4
        host=t.zeros((layers,experts,10),dtype=t.int64);device=t.zeros_like(host)
        for layer in range(layers):device[layer,0]=t.tensor(desc[layer])
        def reset():
            recurrent.zero_();conv.zero_()
            if family==0:
                program.kv.zero_();program.kv[:,0,:,0].fill_(.02);program.kv[:,1,:,0].fill_(.04)
            program.keys=[t.full((1,1,h),.02,device='cuda',dtype=t.bfloat16) for _ in range(layers)]
            program.values=[t.full((1,1,h),.04,device='cuda',dtype=t.bfloat16) for _ in range(layers)]
            program.transactional=True;program.resume_group=-1;program.pending=-1
            program.start(t.arange(16,device='cuda',dtype=t.float32),1)
            ops.set_deferred(ctx,True)
        try:
            reset();ops.publish(ctx,host,device);ops.begin(ctx,0)
            self.assertEqual(program.run(length,[]),0);ops.end(ctx)
            expected=program.logits.clone();expected_kv=program.kv.clone();keys=[v.clone() for v in program.keys];values=[v.clone() for v in program.values]
            expected_recurrent=recurrent.clone();expected_conv=conv.clone()
            ids=list(program.output_ids)
            reset();missing=device.clone();missing[3,0].zero_();ops.publish(ctx,host,missing)
            if one_slot:
                missing[2,0].zero_();ops.publish(ctx,host,missing)
            fences_before=ops.handoff_stats(ctx)[5]
            ops.begin(ctx,0)
            self.assertEqual(program.run(length,[]),1);ops.end(ctx)
            self.assertEqual(program.resume_group,2)
            self.assertEqual(ops.trace(ctx),[0,0,1,0])
            self.assertEqual(ops.fault(ctx),[2 if one_slot else 3,0])
            # Force exactly the production recovery policy: failed group is
            # resumed with per-layer faults, next group becomes deferred again.
            host_block=t.empty_like(blocks[3],device='cpu',pin_memory=True)
            faults=0
            while True:
                faults+=1
                self.assertLessEqual(faults,2*(length-1),'bounded host cache must make forward progress')
                fault_layer=ops.fault(ctx)[0]
                program.transactional=False;ops.set_deferred(ctx,False)
                # The previous native segment has drained before reusing the
                # sole host payload slot. Both layers of the group cannot fit.
                host_block.copy_(blocks[fault_layer].cpu())
                descriptor=[host_block.data_ptr()+p-blocks[fault_layer].data_ptr() if p else 0 for p in desc[fault_layer]]
                if one_slot:
                    single=host.clone();single[fault_layer,0]=t.tensor(descriptor)
                    ops.publish(ctx,single,missing)
                else:
                    ops.update_host(ctx,t.tensor([fault_layer*experts]),t.tensor([descriptor]))
                ops.begin(ctx,0)
                status=program.run(length,[])
                ops.end(ctx)
                if status==0:break
                self.assertEqual(status,1)
                self.assertTrue(one_slot)
            self.assertTrue(program.transactional)
            if one_slot:
                self.assertEqual(faults,2*(length-1))
                self.assertTrue(program.blocked_groups[1])
            else:
                self.assertEqual(list(program.blocked_groups[:3]),[False,True,False])
                self.assertEqual(ops.handoff_stats(ctx)[5]-fences_before,7)
            self.assertEqual(list(program.output_ids),ids)
            t.testing.assert_close(program.logits,expected,atol=0,rtol=0)
            t.testing.assert_close(recurrent,expected_recurrent,atol=0,rtol=0)
            t.testing.assert_close(conv,expected_conv,atol=0,rtol=0)
            if family==0:t.testing.assert_close(program.kv,expected_kv,atol=0,rtol=0)
            for actual,reference in zip(list(program.keys)+list(program.values),keys+values):
                t.testing.assert_close(actual,reference,atol=0,rtol=0)
            reset()
            self.assertEqual(list(program.blocked_groups),[False]*layers,
                'request start must clear every learned fallback, including after optimized JIT warmup')
        finally:
            ops.close(ctx)
            for handle in handles:ops.close(handle)
            for seg in segments:seg.close()
if __name__=='__main__':unittest.main()
