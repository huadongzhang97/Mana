"""Tiny original-format CUDA comparisons and unaligned expert shard reads."""
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path


class HFQuantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        cls.torch=load_torch()
        if not cls.torch.cuda.is_available():
            raise unittest.SkipTest('CUDA unavailable')
        from mana_engine.backends.shared.hf_quant import HFKernels
        cls.k=HFKernels(cls.torch)

    def fp4_reference(self,w,s):
        t=self.torch
        codes=t.stack((w&15,w>>4),dim=-1).reshape(w.shape[0],-1).long()
        table=t.tensor([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],device=w.device,dtype=t.float64)
        scales=t.exp2(s.double()-127).repeat_interleave(32,-1)
        scales=t.where(s.repeat_interleave(32,-1)==255,float('nan'),scales)
        return (table[codes]*scales).bfloat16()

    def assert_bfloat_accurate(self,actual,reference):
        t=self.torch
        ref=reference.bfloat16()
        # Different FP32 reduction trees can move a result one BF16 step.
        adjacent=t.nextafter(ref,t.full_like(ref,float('inf')))
        tolerance=(adjacent.float()-ref.float()).abs()*2+2e-4
        difference=(actual.float()-ref.float()).abs()
        self.assertTrue(bool((difference<=tolerance).all().item()),
                        'maximum absolute difference %g'%difference.max().item())

    def test_mxfp4_every_code_signed_zero_and_exponent_endpoints(self):
        t=self.torch
        codes=t.arange(16,device='cuda',dtype=t.uint8).repeat(2)
        packed=(codes[::2]|(codes[1::2]<<4))[None].repeat(8,1)
        s=t.tensor([0,1,100,126,127,128,254,255],device='cuda',dtype=t.uint8)[:,None]
        actual=self.k.dequant(packed,s,4)
        expected=self.fp4_reference(packed,s)
        t.testing.assert_close(actual,expected,atol=0,rtol=0,equal_nan=True)
        self.assertTrue(t.signbit(actual[4,8]).item())
        self.assertTrue(t.isnan(actual[-1]).all().item())

    def test_mxfp4_gemv_and_multiple_input_rows(self):
        t=self.torch;t.manual_seed(91)
        w=t.randint(0,256,(19,160),device='cuda',dtype=t.uint8)
        s=t.randint(123,129,(19,10),device='cuda',dtype=t.uint8)
        x=t.randn(1,320,device='cuda').bfloat16()
        decoded=self.fp4_reference(w,s)
        actual=self.k.linear(x,w,s,4)
        expected=x.double()@decoded.double().T
        self.assert_bfloat_accurate(actual,expected)
        batch=t.cat((x,x*.5,x*-.75),dim=0)
        result=self.k.linear(batch,w,s,4)
        self.assert_bfloat_accurate(result,batch.double()@decoded.double().T)

    def test_fp8_partial_last_scale_blocks_and_gemv(self):
        t=self.torch;t.manual_seed(94)
        w=(t.randn(259,129,device='cuda')*.3).to(t.float8_e4m3fn)
        s=t.tensor([[.25,.7],[1.1,1.8],[.33,2.]],device='cuda')
        expanded=s.repeat_interleave(128,0).repeat_interleave(128,1)[:259,:129]
        expected=(w.float()*expanded).bfloat16()
        actual=self.k.dequant(w,s,8)
        t.testing.assert_close(actual,expected,atol=0,rtol=0)
        x=t.randn(1,129,device='cuda').bfloat16()
        self.assert_bfloat_accurate(self.k.linear(x,w,s,8),x.double()@expected.double().T)

    def test_decode_all_fp4_exponents_and_fp8_codes(self):
        t=self.torch
        codes=t.arange(16,device='cuda',dtype=t.uint8).repeat(2)
        packed=(codes[::2]|(codes[1::2]<<4))[None].repeat(256,1)
        scales=t.arange(256,device='cuda',dtype=t.uint8)[:,None]
        t.testing.assert_close(self.k.dequant(packed,scales,4),self.fp4_reference(packed,scales),
                               atol=0,rtol=0,equal_nan=True)
        fp8=t.arange(256,device='cuda',dtype=t.uint8).view(t.float8_e4m3fn)[None].repeat(129,1)
        scale8=t.tensor([[.7,1.3],[.25,2.]],device='cuda')
        expanded=scale8.repeat_interleave(128,0).repeat_interleave(128,1)[:129]
        expected=(fp8.float()*expanded).bfloat16()
        t.testing.assert_close(self.k.dequant(fp8,scale8,8),expected,atol=0,rtol=0,equal_nan=True)

    def test_grouped_gpt_bias_and_broadcast_preserve_separate_rounding(self):
        t=self.torch;t.manual_seed(731)
        payloads=[]
        for _ in range(4):
            payloads.append(dict(
                gate_up_proj_blocks=t.randint(0,256,(31,10,16),device='cuda',dtype=t.uint8),
                gate_up_proj_scales=t.randint(122,129,(31,10),device='cuda',dtype=t.uint8),
                gate_up_proj_bias=(t.randn(31,device='cuda')*3).bfloat16()))
        for rows in (1,4):
            x=t.randn(rows,320,device='cuda').bfloat16()
            expected=t.cat([self.k.linear(x[min(i,rows-1):min(i,rows-1)+1],
                p['gate_up_proj_blocks'].reshape(31,160),p['gate_up_proj_scales'],4)
                +p['gate_up_proj_bias'] for i,p in enumerate(payloads)],dim=0)
            actual=self.k.grouped_linear(x,payloads,'gate_up_proj')
            t.testing.assert_close(actual,expected,atol=0,rtol=0)

    def test_grouped_fp8_and_mxfp4_generic_payloads(self):
        t=self.torch;t.manual_seed(732)
        for bits in (4,8):
            payloads=[]
            for _ in range(3):
                if bits==4:
                    w=t.randint(0,256,(19,160),device='cuda',dtype=t.uint8)
                    s=t.randint(121,129,(19,10),device='cuda',dtype=t.uint8)
                    payloads.append({'down_proj.weight':w,'down_proj.weight_scale':s})
                else:
                    w=t.randn(19,320,device='cuda').to(t.float8_e4m3fn)
                    s=t.tensor([[.7,1.3,.25]],device='cuda')
                    payloads.append({'down_proj.weight':w,'down_proj.weight_scale_inv':s})
            x=t.randn(3,320,device='cuda').bfloat16()
            expected=t.cat([self.k.linear(x[i:i+1],p['down_proj.weight'],
                p.get('down_proj.weight_scale',p.get('down_proj.weight_scale_inv')),bits)
                for i,p in enumerate(payloads)],dim=0)
            t.testing.assert_close(self.k.grouped_linear(x,payloads,'down_proj'),expected,atol=0,rtol=0)

    def test_grouped_rejects_incompatible_experts_and_inputs(self):
        t=self.torch
        payload={'up_proj.weight':t.zeros(2,16,device='cuda',dtype=t.uint8),
                 'up_proj.weight_scale':t.full((2,1),127,device='cuda',dtype=t.uint8)}
        x=t.ones(1,32,device='cuda',dtype=t.bfloat16)
        with self.assertRaisesRegex(ValueError,'payloads'):
            self.k.grouped_linear(x,[],'up_proj')
        with self.assertRaisesRegex(ValueError,'width'):
            self.k.grouped_linear(x[:,:31],[payload],'up_proj')
        with self.assertRaisesRegex(ValueError,'input'):
            self.k.grouped_linear(x.cpu(),[payload],'up_proj')
        bad=dict(payload);bad['up_proj.bias']=t.zeros(2,device='cuda')
        with self.assertRaisesRegex(ValueError,'bias'):
            self.k.grouped_linear(x,[bad],'up_proj')
        wider={'up_proj.weight':t.zeros(3,16,device='cuda',dtype=t.uint8),
               'up_proj.weight_scale':t.full((3,1),127,device='cuda',dtype=t.uint8)}
        with self.assertRaisesRegex(ValueError,'geometry'):
            self.k.grouped_linear(x,[payload,wider],'up_proj')

    def ordered_sum_reference(self, projected, weights, ranks, mode):
        t=self.torch
        result=t.zeros((1,projected.shape[1]),device=projected.device,
                       dtype=t.float32 if mode=='fp32' else t.bfloat16)
        for row,rank in enumerate(ranks):
            product=projected[row:row+1]*weights[0,rank:rank+1]
            if mode=='bf16_step':
                product=product.bfloat16()
            result.add_(product)
        return result.bfloat16()

    def test_ordered_weighted_sum_exact_modes_and_slot_permutations(self):
        t=self.torch;t.manual_seed(734)
        for experts in (1,4,8,16):
            for width in (17,513,4096):
                projected=(t.randn(experts,width,device='cuda')*
                           t.exp2(t.randint(-30,30,(experts,width),device='cuda').float())).bfloat16()
                weights=t.randn(1,experts,device='cuda')
                ranks=list(reversed(range(experts)))
                for mode in ('fp32','bf16_step'):
                    expected=self.ordered_sum_reference(projected,weights,ranks,mode)
                    actual=self.k.ordered_weighted_sum(projected,weights,ranks,mode)
                    t.testing.assert_close(actual,expected,atol=0,rtol=0)

    def test_ordered_weighted_sum_preserves_per_step_rounding_and_nonfinite(self):
        t=self.torch
        projected=t.tensor([[256.,1.,float('inf'),0.],
                            [1.,-1.,-float('inf'),-0.],
                            [-256.,.00390625,1.,0.]],device='cuda',dtype=t.bfloat16)
        weights=t.ones(1,3,device='cuda')
        fp32=self.k.ordered_weighted_sum(projected,weights,[0,1,2],'fp32')
        bf16=self.k.ordered_weighted_sum(projected,weights,[0,1,2],'bf16_step')
        self.assertEqual(fp32[0,0].item(),1.)
        self.assertEqual(bf16[0,0].item(),0.)
        for mode,actual in (('fp32',fp32),('bf16_step',bf16)):
            expected=self.ordered_sum_reference(projected,weights,[0,1,2],mode)
            t.testing.assert_close(actual,expected,atol=0,rtol=0,equal_nan=True)
            self.assertEqual(t.signbit(actual[0,3]).item(),t.signbit(expected[0,3]).item())

    def test_ordered_weighted_sum_validates_shapes_ranks_mode_before_launch(self):
        t=self.torch
        projected=t.ones(3,17,device='cuda',dtype=t.bfloat16)
        weights=t.ones(1,3,device='cuda')
        for ranks in ([0,0,2],[0,1,3],[0,1],[False,1,2],t.arange(3)):
            with self.assertRaisesRegex(ValueError,'ranks'):
                self.k.ordered_weighted_sum(projected,weights,ranks)
        for p,w in ((projected.float(),weights),(projected,weights.bfloat16()),
                    (projected[:,::2],weights),(projected.cpu(),weights),
                    (projected,weights.squeeze(0))):
            with self.assertRaisesRegex(ValueError,'requires'):
                self.k.ordered_weighted_sum(p,w,[0,1,2])
        with self.assertRaisesRegex(ValueError,'mode'):
            self.k.ordered_weighted_sum(projected,weights,[0,1,2],'unordered')

    def test_reject_cpu_input_and_invalid_encoding_before_native_call(self):
        t=self.torch
        w=t.zeros(2,16,device='cuda',dtype=t.uint8)
        s=t.full((2,1),127,device='cuda',dtype=t.uint8)
        with self.assertRaisesRegex(ValueError,'CUDA device'):
            self.k.linear(t.zeros(1,32),w,s,4)
        with self.assertRaisesRegex(ValueError,'MXFP4'):
            self.k.dequant(w.to(t.float8_e4m3fn),s,4)
        with self.assertRaisesRegex(ValueError,'MXFP4'):
            self.k.dequant(w,s.float(),4)
        with self.assertRaisesRegex(ValueError,'width'):
            self.k.linear(t.zeros(1,31,device='cuda'),w,s,4)
        with self.assertRaisesRegex(ValueError,'contiguous'):
            self.k.dequant(w,s.cpu(),4)


class HFShardSliceTests(unittest.TestCase):
    def test_fused_expert_slices_unaligned_direct_reads_preserve_bytes(self):
        from mana_engine.backends.shared.hf_runtime import HFIndex
        from mana_engine.core.weight_runtime import ShardReader
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            config=dict(model_type='gpt_oss',num_hidden_layers=1,num_local_experts=2,max_position_embeddings=128)
            (root/'config.json').write_text(json.dumps(config),encoding='utf-8')
            tensors={};payload=bytearray();source={}
            shapes={'gate_up_proj_blocks':('U8',(2,3,1,16)),
                    'gate_up_proj_scales':('U8',(2,3,1)),
                    'gate_up_proj_bias':('BF16',(2,3)),
                    'down_proj_blocks':('U8',(2,2,1,16)),
                    'down_proj_scales':('U8',(2,2,1)),
                    'down_proj_bias':('BF16',(2,2))}
            for i,(short,(dtype,shape)) in enumerate(shapes.items()):
                size=math.prod(shape)*(2 if dtype=='BF16' else 1)
                blob=bytes((17*i+j)%256 for j in range(size))
                name='model.layers.0.mlp.experts.'+short
                tensors[name]=dict(dtype=dtype,shape=shape,data_offsets=[len(payload),len(payload)+size])
                source[short]=blob;payload.extend(blob)
            header=json.dumps(tensors,separators=(',',':')).encode()
            header+=b' '*((-len(header))%8)
            shard='model.safetensors'
            (root/shard).write_bytes(struct.pack('<Q',len(header))+header+payload)
            (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{n:shard for n in tensors}}),encoding='utf-8')
            index=HFIndex(root)
            self.assertEqual(len(index.groups),2)
            reader=ShardReader(root,direct=True)
            try:
                for expert in range(2):
                    for short,spec in index.groups[0,expert].items():
                        out=bytearray(spec.nbytes)
                        reader.read_into(spec.file,spec.offset,out)
                        expected=source[short][expert*spec.nbytes:(expert+1)*spec.nbytes]
                        self.assertEqual(bytes(out),expected)
                self.assertEqual(reader.logical_bytes,len(payload))
                self.assertGreater(reader.read_bytes,reader.logical_bytes)
            finally:
                reader.close()


if __name__=='__main__':
    unittest.main()
