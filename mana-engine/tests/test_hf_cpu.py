"""CPU-only encoding, CUDA-lane-order and complete expert FFN checks."""
from mana_engine.layout import project_path
import ctypes
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest


class HFCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        cls.t=load_torch()
        file=project_path('build/hf')/('hf_cpu.dll' if os.name=='nt' else 'libhf_cpu.so')
        if cls.t.backends.cpu.get_cpu_capability() not in ('AVX2','AVX512') or not file.exists():
            raise unittest.SkipTest('optional native AVX2 CPU expert library is unavailable')
        cls.cpu=HFCpuExperts(cls.t,threads=2)
        cls.previous_threads=cls.t.get_num_threads()
        cls.t.set_num_threads(1)
        cls.mathlib=ctypes.CDLL('ucrtbase.dll' if os.name=='nt' else 'libm.so.6')
        cls.fma=cls.mathlib.fmaf
        cls.fma.argtypes=[ctypes.c_float]*3
        cls.fma.restype=ctypes.c_float

    @classmethod
    def tearDownClass(cls):
        cls.t.set_num_threads(cls.previous_threads)

    def decode(self,w,s,bits):
        t=self.t
        if bits==4:
            w=w.reshape(w.shape[0],-1).view(t.uint8)
            codes=t.stack((w&15,w>>4),dim=-1).reshape(w.shape[0],-1).long()
            table=t.tensor([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype=t.float64)
            scale=t.exp2(s.double().reshape(w.shape[0],-1)-127).repeat_interleave(32,-1)
            scale=t.where(s.reshape(w.shape[0],-1).repeat_interleave(32,-1)==255,float('nan'),scale)
            return (table[codes]*scale).float()
        scale=s.repeat_interleave(128,0).repeat_interleave(128,1)[:w.shape[0],:w.shape[1]]
        return (w.float()*scale).bfloat16().float()

    def warp_projection(self,x,w,s,bits,bias=None):
        t=self.t
        decoded=self.decode(w,s,bits).tolist();inputs=x.float().reshape(-1).tolist()
        result=[]
        for row in decoded:
            lanes=[0.]*32
            for column,value in enumerate(row):
                lane=column%32
                lanes[lane]=self.fma(value,inputs[column],lanes[lane])
            for distance in (16,8,4,2,1):
                before=lanes[:]
                for lane in range(32-distance):
                    lanes[lane]=ctypes.c_float(before[lane]+before[lane+distance]).value
            result.append(lanes[0])
        result=t.tensor([result],dtype=t.bfloat16)
        return result+bias if bias is not None else result

    def matrix(self,rows,columns,bits):
        t=self.t
        if bits==4:
            return (t.randint(0,256,(rows,columns//2),dtype=t.uint8),
                    t.randint(121,125,(rows,columns//32),dtype=t.uint8))
        return ((t.randn(rows,columns)*.2).to(t.float8_e4m3fn),
                t.rand((rows+127)//128,(columns+127)//128)*.4+.1)

    def payload(self,architecture,hidden=64,intermediate=32):
        t=self.t;payload={}
        bits=8 if architecture=='glm5_next' else 4
        if architecture=='gpt_oss':
            for prefix,n,k in [('gate_up_proj',2*intermediate,hidden),('down_proj',hidden,intermediate)]:
                w,s=self.matrix(n,k,bits)
                payload[prefix+'_blocks']=w.reshape(n,k//32,16)
                payload[prefix+'_scales']=s
                payload[prefix+'_bias']=(t.randn(n)*.1).bfloat16()
        else:
            for prefix,n,k in [('gate_proj',intermediate,hidden),('up_proj',intermediate,hidden),
                               ('down_proj',hidden,intermediate)]:
                w,s=self.matrix(n,k,bits)
                payload[prefix+'.weight']=w
                payload[prefix+('.weight_scale' if bits==4 else '.weight_scale_inv')]=s
        return payload

    def expert_reference(self,x,payload,architecture,limit):
        t=self.t
        def linear(value,prefix):
            if architecture=='gpt_oss':
                return self.warp_projection(value,payload[prefix+'_blocks'],payload[prefix+'_scales'],4,
                                            payload[prefix+'_bias'])
            bits=8 if architecture=='glm5_next' else 4
            return self.warp_projection(value,payload[prefix+'.weight'],
                payload[prefix+('.weight_scale' if bits==4 else '.weight_scale_inv')],bits)
        if architecture=='gpt_oss':
            from mana_engine.adapters.gpt_oss.gpt_oss import interleaved_swiglu
            activated=interleaved_swiglu(linear(x,'gate_up_proj'),t,limit)
        else:
            gate,up=linear(x,'gate_proj'),linear(x,'up_proj')
            if architecture=='glm5_next':
                gate=gate.clamp(max=limit);up=up.clamp(min=-limit,max=limit)
            activated=t.nn.functional.silu(gate)*up
        return linear(activated,'down_proj')

    def test_gemv_matches_independent_scalar_cuda_warp_fma_order(self):
        t=self.t;t.manual_seed(810)
        for bits in (4,8):
            w,s=self.matrix(13,320,bits)
            x=t.randn(1,320).bfloat16()
            t.testing.assert_close(self.cpu.linear(x,w,s,bits),self.warp_projection(x,w,s,bits),
                                   atol=0,rtol=0,equal_nan=True)

    def test_mxfp4_all_codes_exponent_endpoints_and_nan(self):
        t=self.t
        codes=t.arange(16,dtype=t.uint8).repeat(2)
        w=(codes[::2]|(codes[1::2]<<4))[None].repeat(8,1)
        s=t.tensor([0,1,100,126,127,128,254,255],dtype=t.uint8)[:,None]
        x=t.linspace(-.25,.25,32)[None].bfloat16()
        t.testing.assert_close(self.cpu.linear(x,w,s,4),self.warp_projection(x,w,s,4),
                               atol=0,rtol=0,equal_nan=True)

    def test_fp8_all_codes_and_partial_scale_blocks(self):
        t=self.t;t.manual_seed(811)
        w=t.arange(256,dtype=t.uint8)[:,None].repeat(1,160).view(t.float8_e4m3fn)
        s=t.tensor([[.7,1.3],[.25,2.]])
        x=t.randn(1,160).bfloat16()
        t.testing.assert_close(self.cpu.linear(x,w,s,8),self.warp_projection(x,w,s,8),
                               atol=0,rtol=0,equal_nan=True)

    def test_complete_grouped_ffn_matches_warp_math_and_torch_activation(self):
        t=self.t;t.manual_seed(812)
        for architecture in ('gpt_oss','mimo_v2','glm5_next'):
            payloads=[self.payload(architecture) for _ in range(3)]
            x=(t.randn(1,64)*.5).bfloat16()
            actual=self.cpu.compute(x,payloads,architecture,swiglu_limit=7.)
            expected=t.cat([self.expert_reference(x,p,architecture,7.) for p in payloads])
            t.testing.assert_close(actual,expected,atol=0,rtol=0,equal_nan=True)

    def test_cpu_thread_counts_preserve_exact_outputs(self):
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        t=self.t;t.manual_seed(813)
        x=t.randn(1,64).bfloat16();payloads=[self.payload('mimo_v2') for _ in range(4)]
        one=HFCpuExperts(t,threads=1).compute(x,payloads,'mimo_v2')
        sixteen=HFCpuExperts(t,threads=16).compute(x,payloads,'mimo_v2')
        t.testing.assert_close(one,sixteen,atol=0,rtol=0)

    def test_caller_owned_output_reuse_preserves_identity_and_all_architectures(self):
        t=self.t;t.manual_seed(814)
        out=t.empty(2,64,dtype=t.bfloat16)
        address=out.data_ptr()
        for architecture in ('gpt_oss','mimo_v2','glm5_next'):
            payloads=[self.payload(architecture) for _ in range(2)]
            for _ in range(2):
                x=t.randn(1,64).bfloat16()
                expected=self.cpu.compute(x,payloads,architecture)
                result=self.cpu.compute(x,payloads,architecture,out=out)
                self.assertIs(result,out)
                self.assertEqual(result.data_ptr(),address)
                t.testing.assert_close(result,expected,atol=0,rtol=0,equal_nan=True)

    def test_caller_owned_output_rejects_invalid_buffer_before_execution(self):
        t=self.t;x=t.zeros(1,64,dtype=t.bfloat16)
        payloads=[self.payload('mimo_v2') for _ in range(2)]
        invalid=[t.empty(2,64),t.empty(1,64,dtype=t.bfloat16),
                 t.empty(64,2,dtype=t.bfloat16).T,
                 t.empty(2,64,dtype=t.bfloat16,device='meta'),object()]
        for out in invalid:
            with self.assertRaisesRegex(ValueError,'out'):
                self.cpu.compute(x,payloads,'mimo_v2',out=out)

    def test_reject_invalid_input_shapes_and_encodings(self):
        t=self.t
        p=self.payload('mimo_v2');x=t.zeros(1,64,dtype=t.bfloat16)
        for inputs in (x.float(),x.repeat(2,1),x[:,::2]):
            with self.assertRaisesRegex(ValueError,'input'):
                self.cpu.compute(inputs,[p],'mimo_v2')
        with self.assertRaisesRegex(ValueError,'architecture'):
            self.cpu.compute(x,[p],'unsupported')
        with self.assertRaisesRegex(ValueError,'payloads'):
            self.cpu.compute(x,[],'mimo_v2')
        with self.assertRaisesRegex(ValueError,'limit'):
            self.cpu.compute(x,[p],'mimo_v2',float('inf'))
        bad=dict(p);bad['gate_proj.weight_scale']=bad['gate_proj.weight_scale'].float()
        with self.assertRaisesRegex(ValueError,'MXFP4'):
            self.cpu.compute(x,[bad],'mimo_v2')

    def test_batched_rows_preserve_each_single_row_exactly(self):
        t=self.t;t.manual_seed(815)
        if not self.cpu.has_rows:
            self.skipTest('batched CPU ABI has not been rebuilt')
        for architecture in ('gpt_oss','mimo_v2','glm5_next'):
            payload=self.payload(architecture)
            for rows in (1,2,3,4,5,9,17,65):
                x=(t.randn(rows,64)*.8).bfloat16()
                actual=self.cpu.compute_rows(x,payload,architecture)
                expected=t.cat([self.cpu.compute(row[None],[payload],architecture) for row in x])
                t.testing.assert_close(actual,expected,atol=0,rtol=0,equal_nan=True)

    def test_batched_rows_cached_payload_and_owned_output(self):
        from mana_engine.backends.shared.hf_expert_descriptor import CachedExpertPayload
        t=self.t;t.manual_seed(816)
        if not self.cpu.has_rows:
            self.skipTest('batched CPU ABI has not been rebuilt')
        for architecture in ('gpt_oss','mimo_v2','glm5_next'):
            raw=self.payload(architecture);cached=CachedExpertPayload(raw)
            x=t.randn(11,64).bfloat16();out=t.empty_like(x)
            expected=self.cpu.compute_rows(x,raw,architecture)
            actual=self.cpu.compute_rows(x,cached,architecture,out=out)
            self.assertIs(actual,out)
            t.testing.assert_close(actual,expected,atol=0,rtol=0,equal_nan=True)

    def test_batched_rows_rejects_invalid_geometry_before_native_call(self):
        t=self.t;payload=self.payload('gpt_oss');x=t.zeros(5,64,dtype=t.bfloat16)
        if not self.cpu.has_rows:
            self.skipTest('batched CPU ABI has not been rebuilt')
        for value in (x.float(),x[:,::2],x[:0],x.repeat(205,1),x[0]):
            with self.assertRaisesRegex(ValueError,'input'):
                self.cpu.compute_rows(value,payload,'gpt_oss')
        for out in (t.empty_like(x,dtype=t.float32),t.empty(4,64,dtype=t.bfloat16),object()):
            with self.assertRaisesRegex(ValueError,'out'):
                self.cpu.compute_rows(x,payload,'gpt_oss',out=out)


class CpuFeatureGuardTests(unittest.TestCase):
    def test_missing_avx2_rejected_before_dll_loading(self):
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        fake=SimpleNamespace(backends=SimpleNamespace(cpu=SimpleNamespace(get_cpu_capability=lambda:'DEFAULT')))
        with self.assertRaisesRegex(RuntimeError,'AVX2'):
            HFCpuExperts(fake,library_path='missing-library')
        for threads in (0,257,True,1.5):
            with self.assertRaisesRegex(ValueError,'threads'):
                HFCpuExperts(fake,threads=threads)


if __name__=='__main__':
    unittest.main()
