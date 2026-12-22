"""Real original-MXFP4 prefill and native decode at macro/singleton boundaries."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from tests import test_hf_gpt_native_model_cuda as tiny


@unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'real CUDA reuse gate is opt-in')
class ReuseCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tiny.GptNativeModelCudaTests.setUpClass.__func__(cls)
        cls.config['max_position_embeddings'] = 2048
        (cls.root/'config.json').write_text(json.dumps(cls.config), encoding='utf-8')

    assert_bits_equal = tiny.GptNativeModelCudaTests.assert_bits_equal
    drain = tiny.GptNativeModelCudaTests.drain
    assert_unpinned = tiny.GptNativeModelCudaTests.assert_unpinned

    @contextmanager
    def model(self, reuse):
        from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel, dense_names
        from mana_engine.backends.shared.hf_runtime import HFIndex, HFWeights
        index = HFIndex(self.root)
        sizes = {sum(spec.nbytes for spec in group.values()) for group in index.groups.values()}
        size = next(iter(sizes)); stride = (size+255)//256*256
        names = dense_names(self.config)
        dense = sum(index.tensors[name].nbytes for name in names)
        kv = GptOssModel.kv_bytes(2048,self.config)
        workspace = 512*2**20
        store = HFWeights(index,self.t,names,ram=160*2**20,
            gpu=dense+kv+workspace+6*stride,kv_bytes=kv,workspace=workspace,direct=True,
            native=True,expert_backend='hybrid',cpu_threads=2,cpu_experts=-1)
        model = None
        try:
            store.cached_expert_descriptors = store.fused_expert_projection = store.fused_decode_ops = True
            model = GptOssModel(self.config,store,context=2048,attention_backend='efficient')
            model.native_pipeline = model.native_decoder = model.decode_graphs = model.native_token_graph = True
            model.native_cpu_handoff = 'persistent'
            model.prefill_execution, model.prefill_residency = 'native-gpu', 'tail'
            model.prefill_batch_experts = 1
            profile = dict(schema=1,model=index.summary(),geometry=dict(layers=2,experts=6,topk=4,expert_bytes=size),
                ranking=[dict(layer=l,expert=e,observed_uses=0) for l in range(2) for e in range(6)])
            path = self.root/'prior.json'
            path.write_text(json.dumps(profile),encoding='utf-8')
            model.prefill_prior_path, model.prefill_reuse = str(path), reuse
            yield model
        finally:
            if model is not None:model.close()
            store.close()

    def execute(self, model, length, chunk):
        from mana_engine.backends.shared.hf_session import HFSession
        session = HFSession(model,model.store)
        ids = [(i*7+3)%31 for i in range(length)]
        for start in range(0,length,chunk):
            logits = session.forward(ids[start:start+chunk])
        prefill = logits.clone()
        kv = model.kv[:,:,:model.position].clone()
        model.prepare_generation()
        result = session.generate(logits,8)
        self.t.cuda.synchronize()
        self.assertEqual(model.position,length+7)
        model.release_native_epoch()
        self.assert_unpinned(model)
        self.assertEqual(model.native_stats()['prefill_residency_live_pins'],0)
        return prefill,kv,result['token_ids'],result['logits'].clone()

    def test_actual_logits_kv_and_generation_match128_for_singleton_and_macro_tails(self):
        for length in (129,257,258,1024,1025):
            with self.subTest(length=length):
                with self.model(False) as model:
                    expected = self.execute(model,length,128)
                with self.model(True) as model:
                    actual = self.execute(model,length,1024)
                    for a,b in zip(actual[:2],expected[:2]):self.assert_bits_equal(a,b)
                    self.assertEqual(actual[2],expected[2])
                    self.assert_bits_equal(actual[3],expected[3])
                    self.assertEqual(model._prefill_pipeline.block_live_bound,0)
                    # Reuse the same pipeline, decoder and expert arena on a
                    # second request; this catches workspace ownership errors.
                    again = self.execute(model,length,1024)
                    self.assert_bits_equal(again[0],expected[0])
                    self.assertEqual(again[2],expected[2])

    def test_failed_macro_releases_owners_and_can_run_again(self):
        with self.model(True) as model:
            real = model.store.linear
            def fail(x,name,*args,**kwargs):
                if name == 'model.layers.1.self_attn.q_proj':
                    raise RuntimeError('injected second-layer failure')
                return real(x,name,*args,**kwargs)
            with patch.object(model.store,'linear',side_effect=fail):
                with self.assertRaisesRegex(RuntimeError,'second-layer failure'):
                    model.forward([3]*258)
            self.t.cuda.synchronize()
            model.store.reap(force=True)
            self.assertEqual(model.position,0)
            self.assertEqual(model._prefill_pipeline.block_live_bound,0)
            self.assert_unpinned(model)
            model.forward([3]*258)
            self.assertEqual(model.position,258)

    def test_full_prefix_restores_prefill_logits_kv_and_native_generation(self):
        from mana_engine.backends.shared.hf_session import HFSession
        with self.model(True) as model:
            session = HFSession(model, model.store, checkpoint_prefix=True)
            ids = [(i*7+3)%31 for i in range(327)]
            logits, reused = session.prefill(ids, chunk=1024)
            original_logits = logits.clone()
            original_kv = model.kv[:, :, :len(ids)].clone()
            first = session.generate(logits, 12)
            self.assertEqual(reused, 0)
            with patch.object(model, 'forward', side_effect=AssertionError('unexpected prompt replay')):
                restored, reused = session.prefill(ids, chunk=1024)
            self.assertEqual(reused, len(ids))
            self.assert_bits_equal(restored, original_logits)
            self.assert_bits_equal(model.kv[:, :, :len(ids)], original_kv)
            second = session.generate(restored, 12)
            self.t.cuda.synchronize()
            self.assertEqual(second['token_ids'], first['token_ids'])
            self.assert_bits_equal(second['logits'], first['logits'])
            model.release_native_epoch()
            self.assert_unpinned(model)


if __name__ == '__main__':unittest.main()
