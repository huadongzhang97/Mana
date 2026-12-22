from mana_engine.layout import native_artifact_path, project_path
import json
import struct
import tempfile
import unittest
from pathlib import Path

from mana_engine.adapters.minimax.gguf_weights import read_header, FORMATS


def fixture(path,offset=0,truncated=False):
    def s(text):
        value=text.encode();return struct.pack('<Q',len(value))+value
    header=b'GGUF'+struct.pack('<IQQ',3,1,2)
    header+=s('general.architecture')+struct.pack('<I',8)+s('minimax-m2')
    header+=s('test.array')+struct.pack('<IIQiii',9,5,3,1,2,3)
    header+=s('weight')+struct.pack('<IQQIQ',2,256,2,12,offset)
    header+=bytes((-len(header))%32)
    data=header+bytes(288-(1 if truncated else 0))
    path.write_bytes(data)
    return len(header)


class HeaderTests(unittest.TestCase):
    def test_quantized_rows_and_header(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'small.gguf';start=fixture(p)
            m,t,sha=read_header(p)
            self.assertEqual(m['test.array'],[1,2,3])
            self.assertEqual(t[0].shape,(2,256))
            self.assertEqual(t[0].nbytes,288)
            self.assertEqual(t[0].rows(1,1).offset,start+144)
            self.assertEqual(len(sha),64)
            with self.assertRaises(ValueError):t[0].rows(2,1)

    def test_truncated_payload_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'small.gguf';fixture(p,truncated=True)
            with self.assertRaisesRegex(ValueError,'truncated'):read_header(p)

    def test_misaligned_tensor_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'small.gguf';fixture(p,offset=1)
            with self.assertRaisesRegex(ValueError,'misaligned'):read_header(p)

    def test_header_allocation_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'small.gguf'
            p.write_bytes(b'GGUF'+struct.pack('<IQQQ',3,0,1,2**40))
            with self.assertRaisesRegex(ValueError,'allocation limit'):read_header(p)


class NativeQuantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        if not (native_artifact_path('build/minimax/quant_cuda.dll')).exists():
            raise unittest.SkipTest('optional MiniMax native kernels not built')
        from mana_engine.core.weight_runtime import load_torch
        cls.torch=load_torch()
        if not cls.torch.cuda.is_available():raise unittest.SkipTest('CUDA unavailable')
        from mana_engine.backends.minimax.minimax_quant import QuantKernels
        cls.kernels=QuantKernels(cls.torch)

    def test_block_layouts_against_ggml(self):
        torch,q=self.torch,self.kernels
        torch.manual_seed(7401)
        for typ in (8,12,13,14):
            rows,cols=7,512
            block,width,_=FORMATS[typ]
            data=torch.randint(0,256,(rows*cols//block,width),dtype=torch.uint8)
            half=torch.tensor([.003],dtype=torch.float16).view(torch.uint8)
            if typ==14:data[:,-2:]=half
            else:
                data[:,:2]=half
                if typ in (12,13):data[:,2:4]=half
            data=data.flatten()
            cpu=q.dequant(data,(rows,cols),typ)
            gpu=q.dequant(data.cuda(),(rows,cols),typ).cpu()
            self.assertTrue(torch.equal(cpu,gpu),typ)
            x=torch.randn((1,cols),device='cuda')
            actual=q.linear(x,data.cuda(),(rows,cols),typ).cpu()
            expected=x.cpu()@cpu.T
            self.assertTrue(torch.allclose(actual,expected,atol=2e-4,rtol=2e-5),typ)

    def test_partial_neox_rope_preserves_tail(self):
        from mana_engine.adapters.minimax.minimax import apply_rope
        t=self.torch
        x=t.tensor([[[1.,2.,3.,4.,5.,6.]]])
        actual=apply_rope(x,t.zeros((1,1,2)),t.ones((1,1,2)),4,t)
        self.assertTrue(t.equal(actual,t.tensor([[[-3.,-4.,1.,2.,5.,6.]]])))

    def test_native_norm_and_rope_bitwise_match_elementwise_paths(self):
        from mana_engine.adapters.minimax.minimax import rms_norm, apply_rope
        t,q=self.torch,self.kernels;t.manual_seed(8409)
        for rows,width in ((1,3072),(43,1536),(7,129),(1,512)):
            x=t.randn(rows,width,device='cuda')*3;weight=t.randn(width,device='cuda')
            self.assertTrue(t.equal(q.rms_norm(x,weight,1e-6),rms_norm(x,weight,1e-6,t)))
        for rows,heads,width,rotary in ((1,24,128,64),(43,8,128,64),(3,2,16,16)):
            x=t.randn(rows,heads,width,device='cuda')
            angles=t.randn(rows,1,rotary//2,device='cuda');cs=angles.cos();sn=angles.sin()
            self.assertTrue(t.equal(q.rope(x,cs,sn,rotary),apply_rope(x,cs,sn,rotary,t)))

    def test_fused_experts_against_separate_projections(self):
        from mana_engine.core.weights import Quantization, TensorLayout, WeightGroup
        t,q=self.torch,self.kernels
        t.manual_seed(5521)
        for down_type in (12,13,14):
            h,f,n=512,256,3
            tensors=[];pos=0
            for role,typ in [('gate',12),('up',12),('down',down_type)]:
                block,width,name=FORMATS[typ];size=h*f//block*width
                shape=(h,f) if role=='down' else (f,h)
                tensors.append(TensorLayout(role,'test.gguf',pos,size,size,shape,Quantization('ggml-'+name,str(typ),block)))
                pos+=size
            arena=t.empty((n,pos),dtype=t.uint8)
            for row in arena:
                start=0
                for tensor in tensors:
                    typ=int(tensor.quantization.storage_dtype);width=FORMATS[typ][1]
                    b=row[start:start+tensor.nbytes].view(-1,width)
                    b.copy_(t.randint(0,256,b.shape,dtype=t.uint8))
                    half=t.tensor([.001],dtype=t.float16).view(t.uint8)
                    if typ==14:b[:,-2:]=half
                    else:b[:,:2]=half;b[:,2:4]=half
                    start+=tensor.nbytes
            block=WeightGroup('test','expert',0,n,tuple(tensors),pos,pos,'swiglu').block(0)
            gpu=arena.cuda();x=t.randn((1,h),device='cuda');order=[2,0,1]
            actual=q.experts(gpu,order,block,x)
            # Resident/missing partitioning must preserve each expert's output.
            split=t.cat([q.experts(gpu,[slot],block,x) for slot in order])
            self.assertTrue(t.equal(actual,split))
            expected=[]
            for slot in order:
                data={};start=0
                for tensor in tensors:
                    data[tensor.role]=q.dequant(gpu[slot,start:start+tensor.nbytes],tensor.shape,int(tensor.quantization.storage_dtype))
                    start+=tensor.nbytes
                mid=t.nn.functional.silu(x@data['gate'].T)*(x@data['up'].T)
                expected.append(mid@data['down'].T)
            self.assertTrue(t.allclose(actual,t.cat(expected),atol=1e-3,rtol=2e-4))


class VirtualArenaTests(unittest.TestCase):
    @unittest.skipUnless(__import__('os').name=='nt','Windows virtual memory')
    def test_commit_bounds_and_reuse(self):
        from mana_engine.core.virtual_arena import VirtualArena
        arena=VirtualArena(10001)
        try:
            self.assertEqual(arena.committed,0)
            arena.commit_through(4097)
            arena.buffer[4096]=123
            committed=arena.committed
            arena.commit_through(1)
            self.assertEqual(arena.committed,committed)
            self.assertEqual(arena.buffer[4096],123)
            arena.commit_through(arena.size)
            arena.buffer[10000]=251
            self.assertEqual(arena.buffer[10000],251)
            with self.assertRaises(ValueError):arena.commit_through(arena.size+1)
        finally:arena.close()
        arena.close()
        with self.assertRaises(ValueError):arena.commit_through(1)


class UploadPipelineTests(unittest.TestCase):
    def test_ring_reuse_and_compute_stream_dependency(self):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.core.cuda_upload import StagedUploader
        t=load_torch()
        if not t.cuda.is_available():self.skipTest('CUDA unavailable')
        staging=t.empty(8192,dtype=t.uint8,pin_memory=True)
        uploader=StagedUploader(t,staging)
        source=t.empty(4096,dtype=t.uint8)
        destinations=t.empty((17,4096),dtype=t.uint8,device='cuda')
        stream=t.cuda.Stream();outputs=[]
        try:
            with t.cuda.stream(stream):
                for i in range(17):
                    source.fill_(i+1)
                    uploader.copy(destinations[i],source,4096)
                    outputs.append(destinations[i].clone())
                # CPU source can be reused immediately after the staging copy.
                source.zero_()
            stream.synchronize();uploader.flush()
            for i,out in enumerate(outputs):self.assertTrue(t.equal(out.cpu(),t.full((4096,),i+1,dtype=t.uint8)))
            self.assertGreater(uploader.device_seconds,0)
            with self.assertRaises(ValueError):uploader.copy(destinations[0],source,4097)
        finally:uploader.close()


if __name__=='__main__':unittest.main()
