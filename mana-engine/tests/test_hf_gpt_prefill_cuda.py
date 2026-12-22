"""Actual tiny MXFP4 GPT prefill: tail placement changes ownership, not math.

Opt in with MANA_ENGINE_TEST_TINY_CUDA=1, as with the other HF CUDA integration
tests. No public checkpoint/download is required; fixture weights are local.
"""
from contextlib import contextmanager
import os
from unittest.mock import patch
import unittest

from tests import test_hf_gpt_native_model_cuda as tiny


@unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1',
                     'set MANA_ENGINE_TEST_TINY_CUDA=1 for real CUDA prefill integration')
class GptPrefillCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tiny.GptNativeModelCudaTests.setUpClass.__func__(cls)

    assert_bits_equal = tiny.GptNativeModelCudaTests.assert_bits_equal
    drain = tiny.GptNativeModelCudaTests.drain
    assert_unpinned = tiny.GptNativeModelCudaTests.assert_unpinned

    @contextmanager
    def model(self, gpu_slots=6, host_slots=2, context=32):
        from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel, dense_names
        from mana_engine.backends.shared.hf_runtime import HFIndex, HFWeights
        index = HFIndex(self.root)
        stride = (max(sum(spec.nbytes for spec in group.values())
                      for group in index.groups.values())+255)//256*256
        names = dense_names(self.config)
        kv_bytes = GptOssModel.kv_bytes(context, self.config)
        dense_bytes = sum(index.tensors[name].nbytes for name in names)
        store = HFWeights(index, self.t, names,
            ram=128*2**20+host_slots*stride,
            gpu=dense_bytes+kv_bytes+4*2**20+gpu_slots*stride,
            kv_bytes=kv_bytes, workspace=4*2**20, direct=True,
            native=True, expert_backend='hybrid', cpu_threads=2, cpu_experts=-1)
        model = None
        try:
            self.assertEqual(store.gpu.slots, gpu_slots)
            self.assertEqual(store.host.slots, host_slots)
            store.cached_expert_descriptors = True
            model = GptOssModel(self.config, store, context=context, attention_backend='eager')
            yield model
        finally:
            if model is not None:
                model.close()
            store.close()

    def clear_gpu(self, model):
        model.reset()
        self.drain(model)
        raw = model.store.gpu.cache.cache
        for entry in tuple(raw.entries.values()):
            self.assertEqual(entry.pins, 0)
            raw.abort(entry)

    def test_gpu_tail_matches_legacy_logits_kv_across_chunks_and_small_arenas(self):
        for slots in (2, 6):
            with self.subTest(gpu_slots=slots), self.model(gpu_slots=slots) as model:
                chunks = ([3, 1, 7], [4, 9])
                expected = []
                for ids in chunks:
                    logits = model.forward(ids, all_logits=True).clone()
                    expected.append((logits, model.kv[:, :, :model.position].clone()))
                self.drain(model)
                self.clear_gpu(model)
                model.prefill_residency = 'tail'
                model.prefill_tail_tokens = 1
                for ids, (logits, kv) in zip(chunks, expected):
                    actual = model.forward(ids, all_logits=True)
                    self.assert_bits_equal(actual, logits)
                    self.assert_bits_equal(model.kv[:, :, :model.position], kv)
                    self.assertEqual(model.native_stats()['prefill_residency_live_pins'], 0)
                    self.assert_unpinned(model)
                    self.assertLessEqual(model.store.gpu.cache.used,
                                         model.store.gpu.slots*model.store.gpu.stride)
                self.assertEqual(model.native_stats()['prefill_residency_chunks'], 2)
                if slots > self.config['num_experts_per_tok']:
                    self.assertGreater(model.native_stats()['prefill_residency_peak_pins'], 0)

    def test_failed_prefill_releases_protected_pins_and_does_not_commit_position(self):
        with self.model() as model:
            model.prefill_residency = 'tail'
            original = model.store.linear
            calls = 0
            def fail_later_layer(x, prefix, weights=None):
                nonlocal calls
                if prefix == 'model.layers.1.self_attn.q_proj':
                    calls += 1
                    raise RuntimeError('prefill test failure')
                return original(x, prefix, weights)
            with patch.object(model.store, 'linear', side_effect=fail_later_layer):
                with self.assertRaisesRegex(RuntimeError, 'prefill test failure'):
                    model.forward([3, 1, 7])
            self.assertEqual(calls, 1)
            self.assertEqual(model.position, 0)
            self.assertEqual(model.native_stats()['prefill_residency_live_pins'], 0)
            self.assert_unpinned(model)
            # A failed speculative KV suffix cannot poison the next prefill.
            self.assertTrue(bool(self.t.isfinite(model.forward([3, 1, 7])).all().item()))

    def test_hybrid_prefill_matches_rowwise_cpu_math_without_weight_upload_or_extra_bank(self):
        from mana_engine.adapters.gpt_oss.gpt_oss import interleaved_swiglu
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        t=self.t;t.manual_seed(817)
        with self.model(gpu_slots=2, host_slots=2) as model:
            store=model.store
            cpu=HFCpuExperts(t,threads=2)
            if not cpu.has_rows:
                self.skipTest('rebuild batched CPU ABI')
            with store.expert(0,0):
                pass
            self.drain(model)
            hidden=(t.randn(7,self.config['hidden_size'],device='cuda')*.5).bfloat16()
            routes=[[0,1,2,3]]*7
            indices=t.tensor(routes,device='cuda',dtype=t.long)
            probability=t.softmax(t.randn(7,4,device='cuda',dtype=t.bfloat16),dim=-1)
            expected=t.empty((7,4,self.config['hidden_size']),device='cuda',dtype=t.bfloat16)
            # Use exactly the established GPU multi-row path for its resident,
            # and independently invoke the old single-row CPU ABI for misses.
            with store.expert(0,0) as weights:
                projected=store.linear(hidden,'gate_up_proj',weights)
                activated=interleaved_swiglu(projected,t,self.config.get('swiglu_limit',7.))
                expected[:,0]=store.linear(activated,'down_proj',weights)
            cpu_input=hidden.cpu()
            for expert in (1,2,3):
                with store.host_expert(0,expert) as weights:
                    rows=t.cat([cpu.compute(row[None],[weights],'gpt_oss') for row in cpu_input])
                    expected[:,expert]=rows.to(device='cuda')
            expected=t.bmm(probability[:,None,:],expected).squeeze(1)
            self.drain(model)
            before_uploads=store.upload_bytes
            before_keys=set(store.gpu.cache.entries)
            model.prefill_execution='hybrid-cpu'
            actual=model._expert_outputs(hidden,0,indices,probability)
            self.assert_bits_equal(actual,expected)
            self.assertEqual(store.upload_bytes,before_uploads)
            self.assertEqual(set(store.gpu.cache.entries),before_keys)
            self.assertEqual(model.native_stats()['prefill_cpu_expert_rows'],21)
            self.assertEqual(model.native_stats()['prefill_gpu_expert_rows'],7)
            self.assertLessEqual(len(store.host.cache.entries),2)
            self.assert_unpinned(model)


if __name__ == '__main__':
    unittest.main()
