import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
from mana_engine.backends.deepseek41.runtime import validate_mtp

class ProductMtpTests(unittest.TestCase):
 def fixture(self):
  meta={'general.architecture':'deepseek4','deepseek4.nextn_predict_layers':1,'deepseek4.embedding_length':4096,'deepseek4.expert_count':256,'deepseek4.expert_used_count':6,'deepseek4.hyper_connection.count':4,'tokenizer.ggml.tokens':['a']}
  tensors=[SimpleNamespace(name='blk.43.ffn_gate_exps.weight',offset=4096,nbytes=8192,shape=(2,32,128),qtype=39),SimpleNamespace(name='blk.43.nextn.eh_proj.weight',offset=12288,nbytes=128,shape=(16,4),qtype=0)]
  return meta,tensors
 def test_draft_experts_have_independent_paging_namespace_and_budget(self):
  meta,tensors=self.fixture()
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'head.gguf';p.write_bytes(b'fixture')
   with patch('mana_engine.adapters.minimax.gguf_weights.read_header',return_value=(meta,tensors,'header')):
    result=validate_mtp(p,SimpleNamespace(meta=meta))
   self.assertEqual(result['expert_ram_full_bytes'],8192)
   self.assertEqual(result['dense_bytes'],128)
   self.assertEqual(result['expert_tensors'][0]['name'],'dspark.blk.43.ffn_gate_exps.weight')
 def test_hyper_connection_geometry_mismatch_is_rejected(self):
  meta,tensors=self.fixture();target=dict(meta);target['deepseek4.hyper_connection.count']=8
  with patch('mana_engine.adapters.minimax.gguf_weights.read_header',return_value=(meta,tensors,'header')):
   with self.assertRaisesRegex(ValueError,'hyper_connection'):validate_mtp('draft.gguf',SimpleNamespace(meta=target))
 def test_original_weight_facade_preserves_draft_controls(self):
  from mana_engine.adapters.deepseek.native import DeepSeekNativeModel
  with patch('mana_engine.adapters.deepseek.native.DeepSeekTokenizer'),patch('mana_engine.adapters.deepseek.native.NativeGGUFModel') as factory:
   m=DeepSeekNativeModel('source',mtp_model='draft.gguf',draft_tokens=2,draft_gpu_gib=1)
   self.assertEqual(factory.call_args.kwargs['mtp_model'],'draft.gguf')
   self.assertEqual(factory.call_args.kwargs['draft_tokens'],2)
   self.assertEqual(factory.call_args.kwargs['draft_gpu_gib'],1)
   m.close()
