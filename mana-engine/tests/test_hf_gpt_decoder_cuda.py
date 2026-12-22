"""Real GPT-OSS weights exercise the complete native decode transaction.

This is a tiny-model correctness suite, never a performance benchmark. It uses
real safetensors demand reads, original MXFP4 CPU/CUDA experts, both attention
types, and the same KV buffers as the Python reference. No mock supplies model
results, routes, logits, faults, or cache pointers.
"""
from mana_engine.layout import project_path
from contextlib import contextmanager
from pathlib import Path
import os
import time
import unittest
from unittest.mock import patch

from tests import test_hf_gpt_native_model_cuda as tiny


class GptFullDecoderCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        library = 'gpt_decoder.dll' if os.name == 'nt' else 'libgpt_decoder.so'
        if not (project_path('build/hf')/library).exists():
            raise unittest.SkipTest('optional complete GPT native decoder is unavailable')
        tiny.GptNativeModelCudaTests.setUpClass.__func__(cls)

    # Reuse fixture mechanics, not the previous class's test methods. Loading
    # this module therefore does not accidentally run that whole suite twice.
    assert_bits_equal = tiny.GptNativeModelCudaTests.assert_bits_equal
    drain = tiny.GptNativeModelCudaTests.drain
    remove_entry = tiny.GptNativeModelCudaTests.remove_entry
    prefill = tiny.GptNativeModelCudaTests.prefill
    assert_unpinned = tiny.GptNativeModelCudaTests.assert_unpinned
    prompt = [3, 1, 7, 4, 9]

    @contextmanager
    def model(self, context=16, direct=False, host_slots=None):
        from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel, dense_names
        from mana_engine.backends.shared.hf_runtime import HFIndex, HFWeights
        index = HFIndex(self.root)
        stride = (max(sum(spec.nbytes for spec in group.values())
                      for group in index.groups.values())+255)//256*256
        ram = 160*2**20 if host_slots is None else 128*2**20+host_slots*stride
        store = HFWeights(index, self.t, dense_names(self.config), ram=ram, gpu=16*2**20,
            kv_bytes=GptOssModel.kv_bytes(context, self.config), workspace=4*2**20,
            direct=direct, native=True, expert_backend='hybrid', cpu_threads=2,
            cpu_experts=-1)
        model = None
        try:
            store.cached_expert_descriptors = True
            store.fused_expert_projection = True
            # The full decoder explicitly targets this optimized attention
            # path; the reference uses that same path before any comparison.
            model = GptOssModel(self.config, store, context=context, attention_backend='efficient')
            yield model
        finally:
            if model is not None:
                model.close()
            store.close()

    def configure(self, model, full=False):
        model.native_decoder = full
        model.native_pipeline = True
        model.decode_graphs = True
        model.store.fused_decode_ops = True

    def session_prefill(self, model, session, gpu_ids=(0, 2), prompt=None):
        self.configure(model, full=False)
        session.reset()
        logits, reused = session.prefill(self.prompt if prompt is None else prompt)
        self.assertEqual(reused, 0)
        self.drain(model)
        for layer in range(2):
            for expert in range(4):
                if expert not in gpu_ids:
                    self.remove_entry(model, 'gpu', (layer, expert))
        return logits

    def test_full_native_forward_matches_every_logit_and_kv_over_advancing_positions(self):
        # More than one step is essential: a captured graph can produce a
        # correct first result while accidentally retaining its original KV
        # position. This prefix also exceeds the local attention window.
        cases = ((16, (0, 2)), (32, ()), (32, (0, 1, 2, 3)))
        for context, gpu_ids in cases:
            with self.subTest(context=context, gpu_ids=gpu_ids), self.model(context) as model:
                self.configure(model)
                prefix = self.prefill(model, gpu_ids)
                history = model.kv[:, :, :prefix].clone()
                expected = []
                for token in (5, 6, 2):
                    logits = model.forward([token]).clone()
                    expected.append((logits, model.kv[:, :, :model.position].clone()))
                model.truncate(prefix)
                self.configure(model, full=True)
                reads = model.store.expert_read_bytes
                with patch.object(model, '_forward_impl',
                                  side_effect=AssertionError('native forward reentered Python layer loop')):
                    for offset, (token, (logits, kv)) in enumerate(zip((5, 6, 2), expected), 1):
                        actual = model.forward([token])
                        self.assertEqual(model.position, prefix+offset)
                        self.assert_bits_equal(actual, logits)
                        self.assert_bits_equal(model.kv[:, :, :model.position], kv)
                        self.assert_bits_equal(model.kv[:, :, :prefix], history)
                self.assertEqual(model.store.expert_read_bytes, reads)
                model.release_native_epoch()
                self.assert_unpinned(model)

    def test_warm_generation_owns_layer_token_and_sampling_loops_and_preserves_session(self):
        from mana_engine.backends.shared.hf_session import HFSession
        with self.model(context=32) as model:
            session = HFSession(model, model.store)
            initial = self.session_prefill(model, session)
            reference = session.generate(initial, 5)
            expected = dict(ids=list(reference['token_ids']), consumed=list(session.consumed),
                            logits=reference['logits'].clone(),
                            kv=model.kv[:, :, :model.position].clone())
            initial = self.session_prefill(model, session)
            self.configure(model, full=True)
            session.generate(initial, 3)  # Construct persistent descriptors/graphs.
            initial = self.session_prefill(model, session)
            self.configure(model, full=True)
            arrivals, visible = [], []

            def deliver(token):
                visible.append(token)
                arrivals.append(time.perf_counter())

            before_reads = model.store.expert_read_bytes
            with patch.object(model, '_forward_impl', side_effect=AssertionError('Python decoder called')), \
                    patch.object(model, '_attention', side_effect=AssertionError('Python attention called')), \
                    patch.object(model, '_expert_outputs', side_effect=AssertionError('Python MoE called')), \
                    patch.object(self.t.Tensor, 'argmax', side_effect=AssertionError('Python sampling called')), \
                    patch.object(session, 'forward', side_effect=AssertionError('Python token loop called')):
                result = session.generate(initial, 5, on_token=deliver)
            self.assertEqual(result['token_ids'], expected['ids'])
            self.assertEqual(result['token_ids'], visible)
            self.assertEqual(result['consumed_ids'], visible[:-1])
            self.assertEqual(session.consumed, expected['consumed'])
            self.assertEqual(model.position, len(expected['consumed']))
            self.assertEqual(arrivals, sorted(arrivals))
            self.assertEqual(len(arrivals), 5)
            self.assert_bits_equal(result['logits'], expected['logits'])
            self.assert_bits_equal(session.last_logits, expected['logits'].reshape(-1))
            self.assert_bits_equal(model.kv[:, :, :model.position], expected['kv'])
            self.assertEqual(model.store.expert_read_bytes, before_reads)

    def test_real_ssd_fault_resumes_native_layer_without_python_recompute(self):
        with self.model(context=32, direct=True) as model:
            self.configure(model)
            prefix = self.prefill(model)
            missing = (1, 2)
            self.remove_entry(model, 'gpu', missing)
            expected = model.forward([5]).clone()
            expected_kv = model.kv[:, :, :model.position].clone()
            model.truncate(prefix)
            history = model.kv[:, :, :prefix].clone()
            self.remove_entry(model, 'host', missing)
            self.configure(model, full=True)
            reads, logical = model.store.expert_read_bytes, model.store.reader.logical_bytes
            with patch.object(model, '_forward_impl',
                              side_effect=AssertionError('SSD recovery reentered Python decoder')):
                actual = model.forward([5])
            self.assertEqual(model.position, prefix+1)
            self.assert_bits_equal(actual, expected)
            self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
            self.assert_bits_equal(model.kv[:, :, :prefix], history)
            self.assertGreater(model.store.expert_read_bytes, reads)
            expert_bytes = sum(spec.nbytes for spec in model.store.index.groups[missing].values())
            self.assertEqual(model.store.reader.logical_bytes-logical, expert_bytes)
            self.assertIn(missing, model.store.host.cache.entries)

            # Recovering a fault must rebuild descriptors, clear sticky status,
            # and allow the next input through the native loop.
            self.configure(model)
            next_logits = model.forward([6]).clone()
            next_kv = model.kv[:, :, :model.position].clone()
            model.truncate(prefix+1)
            self.configure(model, full=True)
            with patch.object(model, '_forward_impl', side_effect=AssertionError('fault state did not recover')):
                self.assert_bits_equal(model.forward([6]), next_logits)
            self.assert_bits_equal(model.kv[:, :, :model.position], next_kv)

    def test_incremental_ssd_admission_keeps_epoch_and_patches_only_new_cpu_rows(self):
        import ctypes
        with self.model(context=32, direct=True) as model:
            self.configure(model)
            prefix = self.prefill(model)
            missing = {(0, 2), (1, 2)}
            for key in missing:
                self.remove_entry(model, 'gpu', key)
            expected = model.forward([5]).clone()
            expected_kv = model.kv[:, :, :model.position].clone()
            model.truncate(prefix)
            for key in missing:
                self.remove_entry(model, 'host', key)
            self.configure(model, full=True)
            model.prepare_generation()
            pipeline, decoder = model._native_pipeline, model._native_decoder
            epoch = pipeline.epoch
            old = {tier: dict(values) for tier, values in epoch._entries.items()}
            gpu_table = epoch.gpu_table
            before = pipeline.stats()
            before_logical = model.store.reader.logical_bytes
            self.assertGreaterEqual(len(model.store.host.free), len(missing))

            # An invalid second row must not publish an otherwise valid first
            # row. Its source pointers are real leased weights; the ensuing
            # missing-first-layer fault proves transactional rejection.
            source = next(key for key in epoch.cpu_keys if key not in missing)
            source_slot = source[0]*epoch.experts+source[1]
            source_row = list(epoch.cpu_table[source_slot*9:source_slot*9+9])
            patch_slots = (ctypes.c_int32*2)(2, epoch.layers*epoch.experts)
            patch_rows = (ctypes.c_uint64*18)(*(source_row+source_row))
            self.assertNotEqual(pipeline.dll.gpt_native_patch_cpu(
                pipeline.ctx, patch_slots, patch_rows, 2), 0)
            encountered = []
            original_load = decoder._load_fault_layer
            def observe_fault(layer, ids):
                observed_layer, observed_expert = ctypes.c_int32(), ctypes.c_int32()
                status = pipeline.dll.gpt_native_fault_status(pipeline.ctx,
                    ctypes.byref(observed_layer), ctypes.byref(observed_expert))
                self.assertEqual(status, 1)
                self.assertEqual(observed_layer.value, layer)
                self.assertIn((layer, observed_expert.value), missing)
                self.assertIs(pipeline.epoch, epoch)
                encountered.append((layer, observed_expert.value))
                return original_load(layer, ids)
            with patch.object(decoder, '_load_fault_layer', side_effect=observe_fault), \
                    patch.object(model, '_forward_impl',
                                 side_effect=AssertionError('incremental SSD recovery called Python forward')):
                actual = model.forward([5])
            self.assertEqual(set(encountered), missing)
            self.assertIs(pipeline.epoch, epoch)
            self.assertIs(epoch.gpu_table, gpu_table)
            epoch.validate()
            after = pipeline.stats()
            self.assertEqual(after['native_epoch_builds'], before['native_epoch_builds'])
            self.assertEqual(after['native_incremental_host_publishes']-
                             before['native_incremental_host_publishes'], 2)
            self.assertEqual(after['native_incremental_host_experts']-
                             before['native_incremental_host_experts'], 2)
            self.assertEqual(model.store.reader.logical_bytes-before_logical,
                sum(sum(spec.nbytes for spec in model.store.index.groups[key].values()) for key in missing))
            for tier, values in old.items():
                for key, (entry, generation, value) in values.items():
                    self.assertIs(epoch._entries[tier][key][0], entry)
                    self.assertIs(epoch._entries[tier][key][2], value)
                    self.assertEqual(entry.generation, generation)
                    self.assertEqual(entry.pins, 1)
            self.assert_bits_equal(actual, expected)
            self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
            layer, expert = ctypes.c_int32(), ctypes.c_int32()
            self.assertEqual(pipeline.dll.gpt_native_fault_status(pipeline.ctx,
                ctypes.byref(layer), ctypes.byref(expert)), 0)
            model.release_native_epoch()
            self.assert_unpinned(model)

    def test_generation_ssd_fault_never_reemits_or_double_consumes_the_pending_token(self):
        from mana_engine.backends.shared.hf_session import HFSession
        with self.model(context=32, direct=True) as model:
            session = HFSession(model, model.store)
            initial = self.session_prefill(model, session)
            missing = (1, 2)
            self.remove_entry(model, 'gpu', missing)
            reference = session.generate(initial, 5)
            expected_ids = list(reference['token_ids'])
            expected_consumed = list(session.consumed)
            expected_kv = model.kv[:, :, :model.position].clone()
            initial = self.session_prefill(model, session)
            self.remove_entry(model, 'gpu', missing)
            self.remove_entry(model, 'host', missing)
            self.configure(model, full=True)
            visible = []
            before = model.store.reader.logical_bytes
            with patch.object(model, '_forward_impl',
                              side_effect=AssertionError('generation fault used Python recomputation')):
                result = session.generate(initial, 5, on_token=visible.append)
            self.assertEqual(result['token_ids'], expected_ids)
            self.assertEqual(visible, expected_ids)
            self.assertEqual(result['consumed_ids'], expected_ids[:-1])
            self.assertEqual(session.consumed, expected_consumed)
            self.assertEqual(model.position, len(expected_consumed))
            self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
            expert_bytes = sum(spec.nbytes for spec in model.store.index.groups[missing].values())
            self.assertEqual(model.store.reader.logical_bytes-before, expert_bytes)

    def test_bounded_one_layer_ram_progresses_across_successive_ssd_faults(self):
        from mana_engine.backends.shared.hf_session import HFSession
        # Four slots can hold one layer's active experts but never both layers.
        # Starting the token again after each miss cannot make progress here:
        # repairing layer 1 evicts the layer 0 experts it would need to replay.
        with self.model(context=32, direct=True, host_slots=4) as model:
            self.assertEqual(model.store.host.slots, 4)
            session = HFSession(model, model.store)
            initial = self.session_prefill(model, session, gpu_ids=())
            reference = session.generate(initial, 3)
            expected_ids = list(reference['token_ids'])
            expected_consumed = list(session.consumed)
            expected_kv = model.kv[:, :, :model.position].clone()
            initial = self.session_prefill(model, session, gpu_ids=())
            self.assertEqual(set(model.store.host.cache.entries), {(1, expert) for expert in range(4)})
            self.assertEqual(len(model.store.gpu.cache.entries), 0)
            self.configure(model, full=True)
            before = model.store.reader.logical_bytes
            visible = []
            with patch.object(model, '_forward_impl',
                              side_effect=AssertionError('bounded OOC restarted Python decoder')):
                result = session.generate(initial, 3, on_token=visible.append)
            self.assertEqual(result['token_ids'], expected_ids)
            self.assertEqual(visible, expected_ids)
            self.assertEqual(session.consumed, expected_consumed)
            self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
            # Each of two consumed inputs visits both layers exactly once.
            per_input = sum(sum(spec.nbytes for spec in model.store.index.groups[layer, expert].values())
                            for layer in range(2) for expert in range(4))
            self.assertEqual(model.store.reader.logical_bytes-before, 2*per_input)
            self.assertEqual(len(model.store.gpu.cache.entries), 0)
            model.release_native_epoch()
            self.assert_unpinned(model)

    def test_zero_request_eos_cancellation_and_callback_error_have_precise_commits(self):
        from mana_engine.backends.shared.hf_session import HFSession
        with self.model(context=32) as model:
            session = HFSession(model, model.store)
            initial = self.session_prefill(model, session)
            expected = session.generate(initial, 2)
            expected_ids = list(expected['token_ids'])
            expected_kv = model.kv[:, :, :model.position].clone()
            initial = self.session_prefill(model, session)
            self.configure(model, full=True)
            original_decoder = model._native_decoder
            seen = []
            self.assertEqual(session.generate(initial, 0, on_token=seen.append)['token_ids'], [])
            self.assertEqual(seen, [])
            self.assertIs(model._native_decoder, original_decoder)
            self.assertEqual(model.position, len(self.prompt))
            result = session.generate(initial, 5, eos={expected_ids[0]}, on_token=seen.append)
            self.assertEqual(result['token_ids'], expected_ids[:1])
            self.assertEqual(result['consumed_ids'], [])
            self.assertEqual(seen, expected_ids[:1])
            self.assertEqual(session.consumed, self.prompt)

            seen.clear()
            def cancel_after_two(token):
                seen.append(token)
                return len(seen) == 2

            result = session.generate(initial, 5, on_token=cancel_after_two)
            self.assertEqual(result['token_ids'], expected_ids)
            self.assertEqual(result['consumed_ids'], expected_ids[:1])
            self.assertEqual(session.consumed, self.prompt+expected_ids[:1])
            self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)

            initial = self.session_prefill(model, session)
            self.configure(model, full=True)
            seen.clear()
            def fail_after_two(token):
                seen.append(token)
                if len(seen) == 2:
                    raise LookupError('test callback failure')

            with self.assertRaisesRegex(LookupError, 'test callback failure'):
                session.generate(initial, 5, on_token=fail_after_two)
            self.assertEqual(seen, expected_ids)
            self.assertEqual(model.position, 0)
            self.assertEqual(session.consumed, [])
            self.assertIsNone(session.last_logits)
            self.assert_unpinned(model)
            # Callback cancellation/error cannot poison a later request.
            initial = self.session_prefill(model, session)
            self.configure(model, full=True)
            self.assertEqual(session.generate(initial, 2)['token_ids'], expected_ids)

    def test_context_limit_is_checked_before_delivery_and_prefix_branch_reuses_correct_kv(self):
        from mana_engine.backends.shared.hf_session import HFSession
        with self.model(context=16) as model:
            session = HFSession(model, model.store)
            initial = self.session_prefill(model, session)
            self.configure(model, full=True)
            delivered = []
            # 5 existing + 12 newly consumed would exceed the 16-slot KV arena.
            with self.assertRaises((ValueError, RuntimeError)):
                session.generate(initial, 13, on_token=delivered.append)
            self.assertEqual(delivered, [])
            self.assertEqual(model.position, 0)  # HFSession failure contract.
            self.assert_unpinned(model)

            initial = self.session_prefill(model, session)
            self.configure(model, full=True)
            first = session.generate(initial, 3)
            changed = (first['token_ids'][1]+1) % self.config['vocab_size']
            branch = self.prompt+first['token_ids'][:1]+[changed, 10]
            preserved = model.kv[:, :, :len(self.prompt)+1].clone()
            # Rewinding a native sequence must release the old address-table
            # leases before prefill; the unconsumed final output is not reused.
            branched_logits, reused = session.prefill(branch)
            self.assertEqual(reused, len(self.prompt)+1)
            self.assertEqual(session.consumed, branch)
            self.assert_bits_equal(model.kv[:, :, :reused], preserved)
            branched = session.generate(branched_logits, 3)
            branched_ids = list(branched['token_ids'])
            branched_kv = model.kv[:, :, :model.position].clone()
            initial = self.session_prefill(model, session, prompt=branch)
            reference = session.generate(initial, 3)
            self.assertEqual(branched_ids, reference['token_ids'])
            self.assert_bits_equal(model.kv[:, :, :model.position], branched_kv)
            model.reset()
            self.assertEqual(model.position, 0)
            self.assert_unpinned(model)


if __name__ == '__main__':
    unittest.main()
