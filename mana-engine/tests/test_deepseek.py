from mana_engine.layout import native_artifact_path, project_path
import json
import struct
import tempfile
import unittest
from pathlib import Path


class DeepSeekCliTests(unittest.TestCase):
    def test_default_cli_loads_native_model(self):
        import argparse
        from unittest.mock import patch
        from mana_engine.adapters.deepseek.deepseek_cli import add_commands, run_command

        parser = argparse.ArgumentParser()
        add_commands(parser.add_subparsers(dest='command'))
        args = parser.parse_args(['deepseek-run', '--model', 'fixture-weights', '--ram-gib', '64'])
        with patch('mana_engine.adapters.deepseek.native.load_deepseek', side_effect=StopIteration) as load:
            with self.assertRaises(StopIteration):
                run_command(args)
        load.assert_called_once()
        self.assertEqual(load.call_args.args[1], 64)
        self.assertEqual(load.call_args.kwargs['cpu_threads'], 16)

    def test_cli_rejects_external_executor_controls(self):
        import argparse
        import contextlib
        import io
        from mana_engine.adapters.deepseek.deepseek_cli import add_commands

        parser = argparse.ArgumentParser()
        add_commands(parser.add_subparsers(dest='command'))
        for flag in (['--backend', 'external'], ['--hybrid-mtp', '1'], ['--hybrid-fast']):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit) as raised:
                    parser.parse_args(['deepseek-run', '--model', 'fixture-weights', *flag])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn('unrecognized arguments', error.getvalue())


class DeepSeekIndexTests(unittest.TestCase):
    @staticmethod
    def fixture(root,wrong_scale=False):
        config=dict(model_type='deepseek_v4',expert_dtype='fp4',scoring_func='sqrtsoftplus',hidden_act='silu',
            attention_bias=False,norm_topk_prob=True,tie_word_embeddings=False,hc_mult=4,num_key_value_heads=1,
            n_shared_experts=1,compress_ratios=[0],num_hidden_layers=1,num_nextn_predict_layers=0,
            hidden_size=128,moe_intermediate_size=128,n_routed_experts=2,num_experts_per_tok=1,
            quantization_config=dict(activation_scheme='dynamic',fmt='e4m3',quant_method='fp8',scale_fmt='ue8m0',weight_block_size=[128,128]))
        Path(root,'config.json').write_text(json.dumps(config))
        header={};offset=0
        for expert in range(2):
            for role in ('w1','w2','w3'):
                for suffix,dtype,shape in [('weight','I8',[128,64]),('scale','I8' if wrong_scale else 'F8_E8M0',[128,4])]:
                    n=shape[0]*shape[1]
                    header['layers.0.ffn.experts.%d.%s.%s'%(expert,role,suffix)]=dict(dtype=dtype,shape=shape,data_offsets=[offset,offset+n])
                    offset+=n
        encoded=json.dumps(header).encode()
        Path(root,'weights.safetensors').write_bytes(struct.pack('<Q',len(encoded))+encoded+bytes(offset))
        index=dict(metadata=dict(total_size=offset),weight_map={name:'weights.safetensors' for name in header})
        Path(root,'model.safetensors.index.json').write_text(json.dumps(index))

    def test_original_expert_descriptor_and_truncation(self):
        from mana_engine.adapters.deepseek.deepseek_weights import DeepSeekIndex
        with tempfile.TemporaryDirectory() as root:
            self.fixture(root);index=DeepSeekIndex(root)
            descriptor=index.descriptor();descriptor.validate_files(root)
            from mana_engine.core.weight_adapters import describe_weights
            self.assertEqual(describe_weights(root).architecture,'deepseek_v4')
            self.assertEqual(len(descriptor.groups),2)
            self.assertEqual(descriptor.groups[1].block(0).tensors[0].shape,(128,128))
            p=Path(root,'weights.safetensors');p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError,'invalid tensor'):DeepSeekIndex(root)

    def test_scale_dtype_and_shard_path_rejected(self):
        from mana_engine.adapters.deepseek.deepseek_weights import DeepSeekIndex
        with tempfile.TemporaryDirectory() as root:
            self.fixture(root,wrong_scale=True)
            with self.assertRaisesRegex(ValueError,'MXFP4 layout'):DeepSeekIndex(root)
            p=Path(root,'model.safetensors.index.json');index=json.loads(p.read_text())
            index['weight_map']={k:'../weights.safetensors' for k in index['weight_map']}
            p.write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError,'escapes'):DeepSeekIndex(root)

    def test_wrong_architecture_rejected_before_payload_access(self):
        from mana_engine.adapters.deepseek.deepseek_weights import DeepSeekIndex
        with tempfile.TemporaryDirectory() as root:
            Path(root,'config.json').write_text('{"model_type":"deepseek_v3"}')
            with self.assertRaisesRegex(ValueError,'model_type'):DeepSeekIndex(root)

    def test_original_chat_template_parity(self):
        from mana_engine.adapters.deepseek.deepseek_encoding import encode_messages
        messages=[dict(role='system',content='Be brief.'),dict(role='user',content='2+2?'),
                  dict(role='assistant',content='4'),dict(role='user',content='谢谢')]
        prefix='<｜begin▁of▁sentence｜>Be brief.<｜User｜>2+2?<｜Assistant｜></think>4<｜end▁of▁sentence｜><｜User｜>谢谢<｜Assistant｜>'
        for mode in ('chat','thinking'):
            self.assertEqual(encode_messages(messages,thinking_mode=mode),prefix+('<think>' if mode=='thinking' else '</think>'))


class DeepSeekOperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (native_artifact_path('build/deepseek/quant_cuda.dll')).exists():
            raise unittest.SkipTest('optional DeepSeek CUDA kernels not built')
        from mana_engine.core.weight_runtime import load_torch
        cls.t=load_torch()
        if not cls.t.cuda.is_available():raise unittest.SkipTest('CUDA unavailable')
        from mana_engine.adapters.deepseek import deepseek_ops as ops
        cls.ops=ops;cls.k=ops.DeepSeekKernels();ops.install(cls.k)
        cls.t.backends.cuda.matmul.allow_tf32=False

    def test_fp4_all_codes_and_per_row_scales(self):
        t,k=self.t,self.k
        # All 16 codes, both nibbles and independent 1x32 scales.
        raw=t.arange(256,dtype=t.uint8).repeat(128,1).cuda()
        scales=t.arange(120,136,dtype=t.uint8).repeat(128,1).cuda()
        table=t.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],device='cuda')
        codes=t.stack((raw&15,raw>>4),-1).long().flatten(1)
        expected=table[codes]*t.exp2(scales.float()-127).repeat_interleave(32,-1)
        self.assertTrue(t.equal(k.dequant(raw,scales,4).float(),expected))
        t.manual_seed(881);x=t.randn(1,512,device='cuda').bfloat16()
        actual=k.linear(x,raw,scales,4).float()
        expected=(x.float()@expected.T).bfloat16().float()
        self.assertTrue(t.allclose(actual,expected,atol=.5,rtol=.008))

    def test_fp8_block_scales_and_native_gemv(self):
        t,k=self.t,self.k;t.manual_seed(882)
        raw=(t.randn(256,256,device='cuda')*3).to(t.float8_e4m3fn)
        scales=t.tensor([[123,125],[124,122]],dtype=t.uint8,device='cuda')
        expected=raw.float()*t.exp2(scales.float()-127).repeat_interleave(128,0).repeat_interleave(128,1)
        self.assertTrue(t.equal(k.dequant(raw,scales,8).float(),expected))
        x=t.randn(1,256,device='cuda').bfloat16()
        target=(x.float()@expected.T).bfloat16().float()
        self.assertTrue(t.allclose(k.linear(x,raw,scales,8).float(),target,atol=.015625,rtol=.008))

    def test_grouped_experts_bitwise_match_ordered_serial_execution(self):
        from mana_engine.core.weights import Quantization, TensorLayout, WeightGroup
        from mana_engine.backends.deepseek.deepseek_runtime import DeepSeekExecutor
        t,k=self.t,self.k;t.manual_seed(982)
        h,f,count=512,256,6
        tensors=[];pos=0
        for role in ('w1','w2','w3'):
            n,c=(h,f) if role=='w2' else (f,h)
            for suffix,shape,size in [('weight',(n,c),n*c//2),('scale',(n,c//32),n*c//32)]:
                tensors.append(TensorLayout(role+'.'+suffix,'test',pos,size,size,shape,
                    Quantization('deepseek-mxfp4','uint8',32)))
                pos+=size
        block=WeightGroup('test','expert',0,count,tuple(tensors),pos,pos,'deepseek-v4-weighted-clipped-swiglu').block(0)
        arena=t.randint(0,256,(count,pos),device='cuda',dtype=t.uint8)
        offset=0
        for tensor in block.tensors:
            if tensor.role.endswith('.scale'):arena[:,offset:offset+tensor.nbytes].random_(120,125)
            offset+=tensor.nbytes
        x=t.randn(1,h,device='cuda').bfloat16();weights=t.rand(1,count,device='cuda')*.5
        order=[5,2,0,4,1,3]
        for limit in (0.,1.5):
            expected=t.zeros_like(x,dtype=t.float32);executor=DeepSeekExecutor(t,k,limit)
            for rank,slot in enumerate(order):
                expected+=executor.submit(block,{'data':arena[slot]},(x,weights[:,rank,None]),'cuda').result()
            actual=k.experts(arena,order,block,x,weights,limit)
            self.assertTrue(t.equal(actual,expected),(limit,(actual-expected).abs().max().item()))
        with self.assertRaises(ValueError):k.experts(arena,[-1],block,x,weights[:,:1],0.)

    def test_activation_rounding_and_scale(self):
        t=self.t
        x=t.tensor([.25,.75,1.25,1.75,2.5,3.5,5.,6.]*4,device='cuda').bfloat16()
        self.ops.fp4_act_quant(x,inplace=True)
        self.assertEqual(x[:8].tolist(),[0,1,1,2,2,4,4,6])
        y=t.zeros((2,128),device='cuda',dtype=t.bfloat16);y[0,0]=448;y[1,0]=450
        q,s=self.ops.act_quant(y,128,'ue8m0')
        self.assertEqual(s.flatten().tolist(),[1,2])
        self.assertTrue(t.equal(self.ops.act_quant(y.clone(),128,'ue8m0',inplace=True),self.ops._restore(q,s)))

    def test_native_qat_matches_reference_random_and_zero(self):
        t=self.t;t.manual_seed(886)
        for bits,block in ((8,128),(8,64),(4,32)):
            x=(t.randn(7,block*3,device='cuda')*.03).bfloat16();x[0]=0
            actual=self.k.qat(x,block,bits)
            self.k.reference=True
            try:
                if bits==4:expected=self.ops.fp4_act_quant(x.clone(),block,True)
                else:expected=self.ops.act_quant(x.clone(),block,'ue8m0',inplace=True)
            finally:self.k.reference=False
            self.assertTrue(t.equal(actual,expected),(bits,block))

    def test_sinkhorn_matches_reference_and_stochastic_constraints(self):
        t=self.t;t.manual_seed(883)
        mixes=t.randn(1,9,24,device='cuda');scale=t.randn(3,device='cuda');base=t.randn(24,device='cuda')
        self.ops.install(self.k)
        actual=self.ops.hc_split_sinkhorn(mixes,scale,base)
        expected=self.ops.hc_split_sinkhorn_reference(mixes,scale,base)
        for a,b in zip(actual,expected):self.assertTrue(t.allclose(a,b,atol=5e-7,rtol=2e-6))
        self.assertTrue(t.allclose(actual[2].sum(-2),t.ones(1,9,4,device='cuda'),atol=3e-6,rtol=0))

    def test_hadamard_against_explicit_orthogonal_matrix(self):
        t=self.t;t.manual_seed(884)
        h=t.ones(1,1,device='cuda')
        for _ in range(7):h=t.cat((t.cat((h,h),1),t.cat((h,-h),1)),0)
        x=t.randn(3,128,device='cuda').bfloat16()
        self.assertTrue(t.equal(self.ops.hadamard(x),(x.float()@h/128**.5).bfloat16()))

    def test_attention_sink_masks_and_online_blocks(self):
        t=self.t
        q=t.zeros((1,2,3,128),device='cuda',dtype=t.bfloat16)
        kv=t.ones((1,70,128),device='cuda',dtype=t.bfloat16)
        indices=t.arange(70,device='cuda').repeat(1,2,1);indices[:,0,1:]=-1
        actual=self.ops.sparse_attn(q,kv,t.zeros(3,device='cuda'),indices,128**-.5)
        self.assertTrue(t.equal(actual[:,0],t.full_like(actual[:,0],.5)))
        self.assertTrue(t.equal(actual[:,1],t.full_like(actual[:,1],70/71)))

    def test_compression_and_sliding_window_prefill_incremental_parity(self):
        from mana_engine.adapters.deepseek import _deepseek_arch as arch
        t=self.t;t.manual_seed(885)
        self.k.reference=True
        try:
            with t.inference_mode(),t.device('cuda'),arch.set_dtype(t.bfloat16):
                for ratio,n in ((0,17),(4,21),(128,131)):
                    args=arch.ModelArgs(max_batch_size=1,max_seq_len=160,dim=128,n_heads=2,
                        q_lora_rank=128,head_dim=128,rope_head_dim=64,o_groups=2,o_lora_rank=128,
                        window_size=8,compress_ratios=(ratio,),index_n_heads=2,index_head_dim=128,index_topk=2)
                    arch.default_dtype=t.float8_e4m3fn;arch.scale_fmt='ue8m0';arch.scale_dtype=t.float8_e8m0fnu
                    attn=arch.Attention(0,args)
                    for name,p in attn.named_parameters():
                        if p.dtype==t.float8_e8m0fnu:p.view(t.uint8).fill_(122)
                        elif p.dtype==t.float8_e4m3fn:p.copy_(t.randn(p.shape).clamp(-3,3))
                        elif name.endswith('norm.weight'):p.fill_(1)
                        else:p.copy_(t.randn(p.shape)*.03)
                    x=(t.randn(1,n,128)*.2).bfloat16()
                    batch=attn(x,0).clone()
                    for name,b in attn.named_buffers():
                        if not name.endswith('freqs_cis'):b.fill_(float('-inf') if name.endswith('score_state') else 0)
                    parts=[attn(x[:,i:i+1],i) for i in range(n)]
                    incremental=t.cat(parts,dim=1)
                    error=(incremental.float()-batch.float()).abs().max().item()
                    self.assertLess(error,.01,(ratio,error))
        finally:
            self.k.reference=False
            arch.precompute_freqs_cis.cache_clear()


if __name__=='__main__':unittest.main()
