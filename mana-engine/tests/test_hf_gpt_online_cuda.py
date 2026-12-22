"""Tiny real-model acceptance tests for online native placement.

Requires rebuilt native libraries; opt in explicitly for GPU correctness checks.
Set MANA_ENGINE_RUN_ONLINE_CUDA=1 explicitly after root merges and builds.
Set MANA_ENGINE_ONLINE_TOKEN_GRAPH_MODE=0/1/2 to exercise the same contracts in
legacy, captured whole-token, or eager candidate-attention execution.
"""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_hf_gpt_decoder_cuda import GptFullDecoderCudaTests as Fixture


@unittest.skipUnless(os.environ.get('MANA_ENGINE_RUN_ONLINE_CUDA') == '1', 'staged online CUDA acceptance is opt-in')
class OnlinePlacementCudaTests(unittest.TestCase):
    setUpClass = classmethod(Fixture.setUpClass.__func__)
    assert_bits_equal = Fixture.assert_bits_equal
    drain = Fixture.drain
    remove_entry = Fixture.remove_entry
    prefill = Fixture.prefill
    assert_unpinned = Fixture.assert_unpinned
    model = Fixture.model
    configure = Fixture.configure
    session_prefill = Fixture.session_prefill
    prompt = Fixture.prompt

    def test_real_zero_copy_windows_match_fixed_native_logits_and_kv_bitwise(self):
        from mana_engine.backends.shared.hf_session import HFSession
        with self.model(context=32) as model:
            model.native_token_graph = int(os.environ.get('MANA_ENGINE_ONLINE_TOKEN_GRAPH_MODE', '0'))
            session = HFSession(model, model.store)
            initial = self.session_prefill(model, session)
            self.configure(model, full=True)
            model.gpu_placement = 'fixed'
            reference = session.generate(initial, 20)
            expected_logits = reference['logits'].clone()
            expected_kv = model.kv[:, :, :model.position].clone()
            expected_position = model.position
            initial = self.session_prefill(model, session)
            self.configure(model, full=True)
            model.gpu_placement = 'online'
            model.gpu_placement_interval = 8
            model.gpu_placement_copy_mib = 0
            with patch.object(model, '_forward_impl', side_effect=AssertionError('Python layer loop')):
                actual = session.generate(initial, 20)
            self.assertEqual(actual['token_ids'], reference['token_ids'])
            self.assertEqual(model.position, expected_position)
            self.assert_bits_equal(actual['logits'], expected_logits)
            self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
            self.assertEqual(model._decoder().stats()['decoder_placement_copy_bytes'], 0)

    def test_real_gpu_delta_matches_fresh_epoch_with_identical_new_residency(self):
        from mana_engine.backends.gpt_oss.hf_gpt_placement import GpuAdmission, GpuPlacementPlan
        with self.model(context=32) as model:
            model.native_token_graph = int(os.environ.get('MANA_ENGINE_ONLINE_TOKEN_GRAPH_MODE', '0'))
            self.configure(model, full=False)
            prefix = self.prefill(model, gpu_ids=(0, 2))
            self.configure(model, full=True)
            decoder = model._decoder()
            decoder.prepare()
            if model.native_token_graph:
                # Capture with the old GPU rows, then reuse that graph after
                # delta publication. Truncation keeps decoder/table addresses.
                model.forward([5])
                model.truncate(prefix)
                decoder.prepare()
            pipeline, epoch = decoder.pipeline, decoder.pipeline.epoch
            captures = decoder.graph_stats().get('token_graph_captures', 0)
            builds = pipeline.stats()['native_epoch_builds']
            old_cpu = dict(epoch._entries['cpu'])
            old_cpu_table = bytes(epoch.cpu_table)
            gpu_table_address = __import__('ctypes').addressof(epoch.gpu_table)
            key, victim = (0, 1), (0, 0)
            size = sum(s.nbytes for s in model.store.index.groups[key].values())
            plan = GpuPlacementPlan(frozenset(epoch.gpu_keys),
                (GpuAdmission(key, victim, size, 100, 0, .001, .01),), 8, 100, size, .01, 'test')
            result = pipeline.replace_gpu(plan)
            self.assertEqual(result.copy_bytes, size)
            self.assertIs(pipeline.epoch, epoch)
            self.assertEqual(pipeline.stats()['native_epoch_builds'], builds)
            self.assertEqual(epoch._entries['cpu'], old_cpu)
            self.assertEqual(bytes(epoch.cpu_table), old_cpu_table)
            self.assertEqual(__import__('ctypes').addressof(epoch.gpu_table), gpu_table_address)
            actual = model.forward([5]).clone()
            if model.native_token_graph == 1:
                self.assertEqual(decoder.graph_stats()['token_graph_captures'], captures)
            kv = model.kv[:, :, :model.position].clone()
            model.truncate(prefix)  # Rebuild only for the independent same-placement reference.
            expected = model.forward([5])
            self.assert_bits_equal(actual, expected)
            self.assert_bits_equal(model.kv[:, :, :model.position], kv)


# Imported fixture methods are reused without discovering its whole suite.
del Fixture

if __name__ == '__main__':
    unittest.main()

