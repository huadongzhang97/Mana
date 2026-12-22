"""GGUF header integrity and shared-pager admission; no GPU or large files."""
import json,struct,tempfile,unittest
from pathlib import Path
from mana_engine.core.gguf_index import NativeGGUFIndex,FORMATS
from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel

def fixture(path,arch='minimax-m2',count=2,fp8_metadata=None,metadata_overrides=None,routed=True,metadata_only=False,tensor_experts=2):
 def string(x):
  value=x.encode();return struct.pack('<Q',len(value))+value
 metadata={'general.architecture':arch,arch+'.expert_count':count,arch+'.expert_used_count':1,arch+'.context_length':8192}
 rows=[('blk.0.ffn_'+role+'_exps.weight',[256,256,tensor_experts],typ) for role,typ in [('gate',16),('up',19),('down',23)]]
 if metadata_overrides:
  metadata.update(metadata_overrides)
 if not routed:
  rows=[('token_embd.weight',[256,256,1],1)]
 if fp8_metadata is not None:
  metadata.update(fp8_metadata)
  rows[0]=(rows[0][0],rows[0][1],44)
  rows.append(('per_layer_token_embd.weight',[256,256,2],1))
 if metadata_only:
  rows=[]
 header=b'GGUF'+struct.pack('<IQQ',3,len(rows),len(metadata))
 for key,value in metadata.items():
  header+=string(key)+(struct.pack('<I',8)+string(value) if isinstance(value,str) else struct.pack('<II',4,value))
 payload=b''
 for name,shape,typ in rows:
  block,width,_=FORMATS[typ];size=shape[0]*shape[1]*shape[2]//block*width
  header+=string(name)+struct.pack('<I',3)+struct.pack('<QQQ',*shape)+struct.pack('<IQ',typ,len(payload))
  payload+=bytes(size+(-size)%32)
 path.write_bytes(header+bytes((-len(header))%32)+payload)

class SharedGGUFTests(unittest.TestCase):
 def test_fp8_version_and_ple_scale_share_one_producer(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'model.gguf'
   for producer in ('mana_engine','mana','exporter'):
    fixture(p,fp8_metadata={producer+'.fp8_block128.version':1,producer+'.ple_scale_bf16':0x3f80})
    self.assertIsNotNone(NativeGGUFIndex(p).engram)
   fixture(p,fp8_metadata={'mana.fp8_block128.version':1,'exporter.ple_scale_bf16':0x3f80})
   with self.assertRaisesRegex(ValueError,'scale'):NativeGGUFIndex(p)
   fixture(p,fp8_metadata={'mana.fp8_block128.version':1,'exporter.fp8_block128.version':1})
   with self.assertRaisesRegex(ValueError,'ambiguous'):NativeGGUFIndex(p)
 def test_original_offsets_formats_and_page_padding_are_retained(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'model.gguf';fixture(p);i=NativeGGUFIndex(p)
   self.assertEqual(i.architecture,'minimax-m2')
   self.assertEqual({t.qtype for t in i.experts},{16,19,23})
   self.assertEqual(i.summary()['model_context_limit'],8192)
   self.assertGreaterEqual(i.summary()['expert_ram_full_bytes'],i.summary()['expert_bytes'])
   self.assertEqual(i.runtime_manifest()['tensors'][0]['offset'],i.experts[0].offset)
 def test_mismatched_expert_axis_and_unknown_architecture_fail(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'model.gguf';fixture(p,count=3)
   with self.assertRaisesRegex(ValueError,'expert geometry'):NativeGGUFIndex(p)
   fixture(p,arch='not_a_supported_model')
   with self.assertRaisesRegex(ValueError,'architecture'):NativeGGUFIndex(p)
 def test_truncation_is_detected_without_loading_payloads(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'model.gguf';fixture(p);p.write_bytes(p.read_bytes()[:-5])
   with self.assertRaisesRegex(ValueError,'truncated'):NativeGGUFIndex(p)
 def test_vocab_metadata_is_ignored_but_mixed_weight_shards_are_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp)
   weight=folder/'model.gguf';fixture(weight,arch='deepseek4')
   vocab=folder/'tokenizer.gguf';fixture(vocab,arch='deepseek4',metadata_only=True)
   self.assertEqual(NativeGGUFIndex(folder).first_shard,weight)
   with self.assertRaisesRegex(ValueError,'weight shard'):
    NativeGGUFIndex(vocab)
   fixture(folder/'another-model.gguf',arch='deepseek4')
   with self.assertRaisesRegex(ValueError,'mixed GGUF shard set'):
    NativeGGUFIndex(folder)
 def test_metadata_only_first_shard_is_retained(self):
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp)
   first=folder/'weights-00001-of-00002.gguf'
   split={'split.count':2,'split.tensors.count':3}
   fixture(first,metadata_only=True,metadata_overrides=dict(split,**{'split.no':0}))
   index_path=folder/'weights-00002-of-00002.gguf'
   fixture(index_path,metadata_overrides=dict(split,**{'split.no':1}))
   index=NativeGGUFIndex(folder)
   self.assertEqual(index.first_shard,first)
   self.assertEqual(set(index.files),{first.name,index_path.name})
 def test_dspark_cannot_leak_into_other_architectures(self):
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'model.gguf';fixture(path)
   with self.assertRaisesRegex(ValueError,'DSpark is specific'):NativeGGUFModel(path,dspark_model='draft.gguf')
if __name__=='__main__':unittest.main()

class GGUFDefaultTests(unittest.TestCase):
    def test_measured_prefill_default_preserves_explicit_architecture_boundaries(self):
        from types import SimpleNamespace
        from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel
        model=object.__new__(NativeGGUFModel)
        model.index=SimpleNamespace(meta={'general.architecture':'minimax-m2'})
        self.assertEqual(model._default_chunk(6144,'gpu',None,1),1024)
        self.assertEqual(model._default_chunk(256,'gpu',None,1),256)
        model.index.meta['general.architecture']='mimo2'
        self.assertEqual(model._default_chunk(6144,'gpu',None,1),512)


class DeepSeekPrefillWorkspaceTests(unittest.TestCase):
    def test_default_obeys_context_and_keeps_draft_cpu_workspace_profiles(self):
        from types import SimpleNamespace
        model=object.__new__(NativeGGUFModel)
        model.index=SimpleNamespace(meta={'general.architecture':'deepseek41'})
        self.assertEqual(model._default_chunk(8192,'gpu',None,1),4096)
        self.assertEqual(model._default_chunk(256,'gpu',None,1),256)
        self.assertEqual(model._default_chunk(8192,'gpu','draft.gguf',0),512)
        self.assertEqual(model._default_chunk(8192,'gpu','draft.gguf',1),1024)
        self.assertEqual(model._default_chunk(8192,'cpu',None,1),1024)
