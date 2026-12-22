"""Short functional checks for the V4.1 split-GGUF adapter."""
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

from mana_engine.adapters.deepseek41.weights import DeepSeek41Index, FORMATS, locate_shards
from mana_engine.adapters.minimax.gguf_weights import read_header
from mana_engine.backends.deepseek41.runtime import capacity, render_prompt, DeepSeek41Model


def fixture(path, malformed=False, expert_types=(19,19,19)):
    def string(s):
        x=s.encode('utf-8');return struct.pack('<Q',len(x))+x
    def value(v):
        if isinstance(v,str):return struct.pack('<I',8)+string(v)
        if isinstance(v,list):
            typ=8 if v and isinstance(v[0],str) else 4
            body=b''.join(string(x) if typ==8 else struct.pack('<I',x) for x in v)
            return struct.pack('<IIQ',9,typ,len(v))+body
        return struct.pack('<II',4,v)
    c={'block_count':1,'expert_count':2,'expert_used_count':1,'embedding_length':256,
       'expert_feed_forward_length':256,'embedding_length_per_layer_input':256,
       'ple.head_vocab_sizes':[7],'ple.head_offsets':[0],'ple.ngram_size':2,
       'ple.heads_per_ngram':1,'ple.layers':[0],'engram.token_map':[0,1,2,3],'context_length':1024}
    meta={'general.architecture':'deepseek41','split.no':0,'split.count':1,'split.tensors.count':4,
          'tokenizer.ggml.tokens':['<s>','</s>','a','b'],**{'deepseek41.'+k:v for k,v in c.items()}}
    tensors=[('blk.0.ffn_'+r+'_exps.weight',[256,256,2],typ) for r,typ in zip(('gate','up','down'),expert_types)]
    tensors.append(('per_layer_token_embd.weight',[256,8],20))
    if malformed:tensors[0]=(tensors[0][0],[256,512,2],19)
    header=b'GGUF'+struct.pack('<IQQ',3,len(tensors),len(meta))
    for key,v in meta.items():header+=string(key)+value(v)
    offset=0;payload=b''
    for name,shape,typ in tensors:
        count=1
        for n in shape:count*=n
        block,width,_=FORMATS[typ];size=count//block*width
        header+=string(name)+struct.pack('<I',len(shape))+struct.pack('<'+'Q'*len(shape),*shape)+struct.pack('<IQ',typ,offset)
        padding=(-size)%32;payload+=bytes(size+padding);offset+=size+padding
    path.write_bytes(header+bytes((-len(header))%32)+payload)


class DeepSeek41Tests(unittest.TestCase):
    def test_quantization_is_per_tensor_and_descriptor_spans_are_valid(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.gguf';fixture(p)
            meta,tensors,_=read_header(p,FORMATS)
            self.assertEqual({t.qtype for t in tensors},{19,20})
            index=DeepSeek41Index(p);index.descriptor().validate_files(index.root)
            self.assertEqual(index.summary()['engram_bytes'],8*144)
            self.assertEqual(index.summary()['expert_bytes'],3*2*256*256//256*50)
            self.assertEqual(index.summary()['model_context_limit'],1024)
            self.assertEqual(index.groups[0].block(1).tensors[0].offset,
                index.tensors['blk.0.ffn_gate_exps.weight'].offset+256*256//256*50)
            self.assertFalse(index.summary()['draft_weights_present'])
            spans=[]
            for group in index.groups.values():
                for e in range(group.count):
                    for tensor in group.block(e).tensors:
                        spans.append(((tensor.offset+tensor.nbytes+4095)//4096-tensor.offset//4096)*4096)
            self.assertEqual(index.summary()['expert_ram_full_bytes'],sum(spans))
            self.assertEqual(index.summary()['expert_ram_full_entries'],6)
            self.assertGreater(sum(spans),index.summary()['expert_bytes'])

    def test_iq3_mixed_expert_formats_preserve_block_sizes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.gguf';fixture(p,expert_types=(11,21,39))
            index=DeepSeek41Index(p);index.descriptor().validate_files(index.root)
            expected=(2*256*256//256*110)*2+2*256*256//32*17
            self.assertEqual(index.summary()['expert_bytes'],expected)
            self.assertEqual(index.tensors['blk.0.ffn_gate_exps.weight'].qtype,11)
            self.assertEqual(index.tensors['blk.0.ffn_up_exps.weight'].qtype,21)
            self.assertEqual(index.tensors['blk.0.ffn_down_exps.weight'].qtype,39)
            block=index.groups[0].block(1)
            self.assertEqual([t.nbytes for t in block.tensors],[256*110,256*110,2048*17])

    def test_host_capacity_respects_commit_as_well_as_physical_memory(self):
        index=SimpleNamespace(summary=lambda:dict(expert_ram_full_bytes=210*2**30,dense_encoded_bytes=8*2**30))
        with patch('mana_engine.backends.deepseek41.runtime.available_memory',return_value=dict(physical=200*2**30,commit=160*2**30)):
            p=capacity(index,None,8,'gpu')
        self.assertEqual(p['ram_cache_bytes'],148*2**30)
        self.assertEqual(p['ram_cache_limit_bytes'],210*2**30)

    def test_fixed_capacity_is_explicit_and_never_silently_resized(self):
        index=SimpleNamespace(summary=lambda:dict(expert_ram_full_bytes=20*2**30,dense_encoded_bytes=2*2**30))
        with patch('mana_engine.backends.deepseek41.runtime.available_memory',return_value=dict(physical=14*2**30,commit=8*2**30)):
            self.assertEqual(capacity(index,12,8,'gpu')['ram_cache_bytes'],0)
            plan=capacity(index,12,8,'gpu',fixed_ram_budget=True)
            self.assertEqual(plan['ram_cache_bytes'],12*2**30)
            self.assertFalse(plan['ram_adaptive'])
            self.assertEqual(capacity(index,40,8,'gpu',fixed_ram_budget=True)['ram_cache_bytes'],20*2**30)
            with self.assertRaisesRegex(ValueError,'explicit cache'):capacity(index,None,8,'gpu',fixed_ram_budget=True)
        for kwargs in ({}, {'adaptive_ram':False}, {'adaptive_ram':False,'ram_gib':12}):
            with self.assertRaisesRegex(ValueError,'both process quotas'):
                DeepSeek41Model('not-loaded',fixed_ram_budget=True,**kwargs)

    def test_workspace_headroom_profile_is_limited_to_windows_deepseek4_mxfp4(self):
        index=SimpleNamespace(meta={'general.architecture':'deepseek4'},
            summary=lambda:dict(expert_ram_full_bytes=140*2**30,dense_encoded_bytes=8*2**30,
                                encodings_bytes={'MXFP4':139*2**30}))
        with patch('mana_engine.backends.deepseek41.runtime.os.name','nt'),patch(
                'mana_engine.backends.deepseek41.runtime.available_memory',return_value=dict(physical=220*2**30)):
            self.assertEqual(capacity(index,None,10,'gpu')['gpu_reserve_bytes'],3*2**30)
            index.meta['general.architecture']='deepseek41'
            self.assertEqual(capacity(index,None,10,'gpu')['gpu_reserve_bytes'],1536*2**20)

    def test_bad_expert_shape_rejected_before_model_load(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.gguf';fixture(p,True)
            with self.assertRaisesRegex(ValueError,'expert layout'):DeepSeek41Index(d)

    def test_ambiguous_quantizations_require_selection(self):
        with tempfile.TemporaryDirectory() as d:
            for q in ('UD-IQ1_S','UD-IQ2_XXS'):
                p=Path(d)/q;p.mkdir();fixture(p/'model.gguf')
            with self.assertRaisesRegex(ValueError,'select one'):locate_shards(d)

    def test_minimax_keeps_rejecting_unimplemented_iq_encodings(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.gguf';fixture(p)
            with self.assertRaisesRegex(ValueError,'unsupported GGUF'):read_header(p)

    def test_budget_counts_only_cache_and_reserves_runtime_headroom(self):
        index=SimpleNamespace(groups={0:None},summary=lambda:dict(expert_bytes=40*2**30,expert_ram_full_bytes=40*2**30+8192,dense_encoded_bytes=6*2**30))
        with patch('mana_engine.backends.deepseek41.runtime.available_memory',return_value=dict(physical=32*2**30)):
            self.assertEqual(capacity(index,None,6,'gpu')['ram_cache_bytes'],20*2**30)
            self.assertEqual(capacity(index,8,6,'cpu')['gpu_cache_bytes'],0)
            plan=capacity(index,31,6,'gpu')
            self.assertEqual(plan['ram_cache_bytes'],20*2**30)
            self.assertEqual(plan['ram_cache_limit_bytes'],31*2**30)
            self.assertTrue(plan['ram_adaptive'])
            self.assertEqual(capacity(index,0,6,'gpu')['ram_cache_bytes'],0)
            with self.assertRaises(ValueError):capacity(index,float('nan'),6,'gpu')
        with patch('mana_engine.backends.deepseek41.runtime.available_memory',return_value=dict(physical=128*2**30)):
            self.assertEqual(capacity(index,None,6,'gpu')['ram_cache_limit_bytes'],40*2**30+8192)
        with patch('mana_engine.backends.deepseek41.runtime.available_memory',return_value=dict(physical=4*2**30)):
            self.assertEqual(capacity(index,None,6,'gpu')['ram_cache_bytes'],0)

    def test_automatic_gpu_sizing_defers_to_actual_native_context(self):
        index=SimpleNamespace(summary=lambda:dict(expert_ram_full_bytes=40*2**30,dense_encoded_bytes=6*2**30))
        with patch('mana_engine.backends.deepseek41.runtime.available_memory',return_value=dict(physical=64*2**30)), \
             patch('mana_engine.backends.deepseek41.runtime.subprocess.run',return_value=SimpleNamespace(stdout='10240')):
            plan=capacity(index,None,None,'gpu')
            self.assertTrue(plan['gpu_cache_auto'])
            self.assertEqual(plan['gpu_initial_free_bytes'],10*2**30)
            self.assertEqual(plan['gpu_cache_bytes'],256*2**20)
            self.assertFalse(capacity(index,None,1,'gpu')['gpu_cache_auto'])
            with self.assertRaises(MemoryError):capacity(index,None,0.1,'gpu')

    def test_hybrid_quota_rejected_before_hardware_loading(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.gguf';fixture(p)
            for value in (-1,7,1.5,True,'auto'):
                with self.assertRaisesRegex(ValueError,'CPU expert quota'):
                    DeepSeek41Model(p,cpu_experts=value)
            with self.assertRaisesRegex(ValueError,'CPU expert quota'):
                DeepSeek41Model(p,cpu_experts=1,expert_execution='cpu')

    def test_cli_generation_result_is_not_a_process_exit_code(self):
        from mana_engine.cli import main
        with patch('sys.argv', ['mana_engine', 'run', 'deepseek41']), \
                patch('mana_engine.cli.run_deepseek41_command', return_value={'text': '4'}) as worker:
            self.assertIsNone(main())
            worker.assert_called_once()

    def test_hybrid_cli_preserves_explicit_opt_out(self):
        import argparse
        from mana_engine.adapters.deepseek41.cli import add_commands
        parser=argparse.ArgumentParser();add_commands(parser.add_subparsers(dest='command'))
        self.assertEqual(parser.parse_args(['deepseek41-run','--cpu-experts','0']).cpu_experts,0)
        self.assertIsNone(parser.parse_args(['deepseek41-run','--cpu-experts','auto']).cpu_experts)

    def test_worker_close_releases_pipes_and_is_idempotent(self):
        import io
        model=DeepSeek41Model.__new__(DeepSeek41Model)
        model.process=SimpleNamespace(poll=lambda:0,stdin=io.StringIO(),stdout=io.StringIO())
        model.stderr=io.StringIO()
        model.close();model.close()
        self.assertTrue(model.process.stdin.closed)
        self.assertTrue(model.process.stdout.closed)
        self.assertTrue(model.stderr.closed)

    def test_demand_loaded_cache_gets_long_shutdown_grace(self):
        import io
        for budget,preloaded,expected in [(192,0,120),(8,0,15),(8,64,120)]:
            with self.subTest(budget=budget,preloaded=preloaded):
                model=DeepSeek41Model.__new__(DeepSeek41Model)
                model.process=SimpleNamespace(poll=lambda:None,stdin=io.StringIO(),
                    stdout=io.StringIO(),wait=Mock())
                model.stderr=io.StringIO()
                model.plan={'ram_cache_bytes':budget*2**30}
                model.ready={'expert_preload':{'resident_bytes':preloaded*2**30}}
                model.close()
                model.process.wait.assert_called_once_with(timeout=expected)

    def test_prompt_uses_embedded_template_and_raw_does_not_inject_tokens(self):
        index=SimpleNamespace(meta={'tokenizer.chat_template':'{{ bos_token }}{{ messages[0].content }}{{ enable_thinking }}',
            'tokenizer.ggml.tokens':['BOS'],'tokenizer.ggml.bos_token_id':0})
        self.assertEqual(render_prompt(index,'hello'),'BOShelloFalse')
        self.assertEqual(render_prompt(index,'hello',raw=True),'hello')


if __name__=='__main__':unittest.main()
