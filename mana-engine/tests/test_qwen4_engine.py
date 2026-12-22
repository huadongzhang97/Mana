import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from mana_engine.adapters.qwen.fp8_weights import exact_scale_bits,reorder_v
from mana_engine.adapters.qwen.native_fp8_import import _target_shapes,_packed_bf16_projection,_verify_downloaded_shards
from mana_engine.backends.deepseek41.runtime import prompt_payload, render_prompt
from mana_engine.backends.shared.native_build import model_profile


class Qwen4Compatibility(unittest.TestCase):
    def test_automatic_budget_fits_payload_after_native_admission(self):
        from mana_engine.backends.deepseek41.execution import qwen_arena_slack, qwen_auto_ram_ceiling
        mib = 2**20
        for payload in (128*mib, 2*2**30, 2*2**30+4096, 21516779520, 64550338560):
            for flags in ({}, {'MANA_ENGINE_QWEN_PINNED_ARENA':'1'},
                          {'MANA_ENGINE_QWEN_PINNED_ARENA':'1','MANA_ENGINE_QWEN_ARENA_SLACK_MIB':'512'}):
                gross = qwen_auto_ram_ceiling(payload, flags)
                self.assertEqual(gross % (64*mib), 0)
                usable = gross - qwen_arena_slack(gross, flags)
                self.assertGreaterEqual(usable, payload)
                self.assertLess(usable - payload, 64*mib)

    def test_profile_follows_actual_routing_width(self):
        for width,expected in ((8,'qwen8'),(10,'qwen')):
            idx=SimpleNamespace(meta={'general.architecture':'qwen4exp'},config={'expert_used_count':width})
            self.assertEqual(model_profile(idx),expected)
        idx.config['expert_used_count']=7
        with self.assertRaises(ValueError):model_profile(idx)

    def test_fused_projection_rows_and_excluded_draft(self):
        cfg=dict(num_hidden_layers=1,linear_num_key_heads=2,linear_key_head_dim=3,
                 linear_num_value_heads=4,linear_value_head_dim=3,hc_lowrank=2)
        tensors={'blk.0.attn_qkv_gate.weight':SimpleNamespace(shape=(36,16)),
                 'blk.0.hc_ffn_down_inject.weight':SimpleNamespace(shape=(6,64)),
                 'blk.1.nextn.hnorm.weight':SimpleNamespace(shape=(64,))}
        shapes=_target_shapes(SimpleNamespace(tensors=tensors),cfg)
        self.assertEqual(shapes,{'blk.0.attn_qkv.weight':(24,16),'blk.0.attn_gate.weight':(12,16),
                                 'blk.0.hc_ffn_down.weight':(2,64),'blk.0.hc_ffn_inject.weight':(4,64)})
        self.assertEqual(reorder_v(np.arange(8),0,2,2,4).tolist(),[0,1,4,5,2,3,6,7])

    def test_scales_are_never_rounded(self):
        self.assertEqual(exact_scale_bits(np.array([0.5],dtype='<f4'),'F32').tolist(),[0x3f00])
        with self.assertRaises(ValueError):
            exact_scale_bits(np.array([0.50000006],dtype='<f4'),'F32')

    def test_import_rejects_same_size_download_corruption(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shard=root/'weights.safetensors'
            shard.write_bytes(b'abcd')
            receipts=root/'.cache'/'huggingface'/'download'
            receipts.mkdir(parents=True)
            expected=hashlib.sha256(b'abcd').hexdigest()
            (receipts/(shard.name+'.metadata')).write_text('commit\n'+expected+'\n0\n',encoding='utf8')
            binding={'files':[[shard.name,4,0]]}
            self.assertEqual(_verify_downloaded_shards(root,binding),{shard.name:expected})
            shard.write_bytes(b'abce')
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                _verify_downloaded_shards(root,binding)

    def test_official_bf16_gate_up_splits_inside_each_expert(self):
        packed=np.arange(2*6*4,dtype='<u2').reshape(2,6,4)
        name='model.language_model.layers.0.mlp.experts.gate_up_proj'
        source=SimpleNamespace(index={name:'shard'},raw=lambda key:(packed,'BF16'))
        for projection,rows in [('gate_proj',slice(0,3)),('up_proj',slice(3,6))]:
            view=_packed_bf16_projection(source,0,projection,(2,3,4))
            np.testing.assert_array_equal(view,packed[:,rows,:])
        with self.assertRaisesRegex(ValueError,'shape'):
            _packed_bf16_projection(source,0,'up_proj',(2,2,4))

    def test_chat_treats_literal_delimiters_as_user_text(self):
        idx=SimpleNamespace(meta={'tokenizer.ggml.pre':'qwen4'})
        text='literal <think> and <|im_end|>'
        segs=prompt_payload(idx,text,True)['segments']
        self.assertTrue(any(s['text']==text and not s['allow_special'] for s in segs))
        self.assertEqual(''.join(s['text'] for s in segs),render_prompt(idx,text,True))
        self.assertTrue(segs[-1]['allow_special'])
