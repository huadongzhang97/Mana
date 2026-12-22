"""Opt-in tiny real-model correctness checks for direct CPU host callbacks.

Run only after rebuilding native libraries, with MANA_ENGINE_RUN_HANDOFF_CUDA=1.
Both original attention (graph mode 0) and whole-token graph mode 1 compare
worker/direct using the same arithmetic, weights, routes and GPU residency.
These tests do not benchmark speed or certify a model-wide quality boundary.
"""
from copy import deepcopy
import os
import unittest
from unittest.mock import patch

from tests.test_hf_gpt_decoder_cuda import GptFullDecoderCudaTests as Fixture


@unittest.skipUnless(os.environ.get('MANA_ENGINE_RUN_HANDOFF_CUDA') == '1',
                     'direct CPU handoff CUDA acceptance is opt-in')
class GptCpuHandoffCudaTests(unittest.TestCase):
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

    def configure_mode(self, model, graph_mode, handoff):
        self.configure(model, full=True)
        model.native_token_graph = graph_mode
        model.native_cpu_handoff = handoff
        model.gpu_placement = 'fixed'

    def service(self, model):
        model.prepare_generation()
        pipeline = model._native_decoder.pipeline
        self.assertTrue(callable(getattr(pipeline.dll, 'gpt_native_set_cpu_handoff', None)),
                        'rebuild gpt_native: explicitly requested experiment must not silently fall back')
        stats = pipeline.handoff_stats()
        self.assertTrue({'mode', 'worker_callbacks', 'direct_callbacks'} <= set(stats))
        return pipeline

    def assert_direct_delta(self, pipeline, before):
        after = pipeline.handoff_stats()
        self.assertEqual(after['mode'], 1)
        self.assertGreater(after['direct_callbacks'], before['direct_callbacks'])
        self.assertEqual(after['worker_callbacks'], before['worker_callbacks'])

    def test_worker_direct_switch_preserves_every_logit_kv_and_actual_callback_path(self):
        # Exercise CPU-only and mixed branches, full/SWA attention, advancing
        # positions, and switching a previously captured graph without recapture.
        for graph_mode in (0, 1):
            for gpu_ids in ((), (0, 2)):
                with self.subTest(graph_mode=graph_mode, gpu_ids=gpu_ids), self.model(context=32) as model:
                    prefix = self.prefill(model, gpu_ids=gpu_ids)
                    self.configure_mode(model, graph_mode, 'worker')
                    pipeline = self.service(model)
                    worker_before = pipeline.handoff_stats()
                    expected = []
                    tokens = (5, 6, 2, 9)
                    for token in tokens:
                        logits = model.forward([token]).clone()
                        expected.append((logits, model.kv[:, :, :model.position].clone(),
                                         deepcopy(model.last_routes)))
                    worker_after = pipeline.handoff_stats()
                    self.assertEqual(worker_after['mode'], 0)
                    self.assertGreater(worker_after['worker_callbacks'], worker_before['worker_callbacks'])
                    self.assertEqual(worker_after['direct_callbacks'], worker_before['direct_callbacks'])
                    model.truncate(prefix)
                    self.configure_mode(model, graph_mode, 'direct')
                    same_pipeline = self.service(model)
                    self.assertIs(same_pipeline, pipeline)
                    direct_before = pipeline.handoff_stats()
                    captures = model._native_decoder.graph_stats().get('token_graph_captures', 0)
                    reads = model.store.reader.logical_bytes
                    with patch.object(model, '_forward_impl', side_effect=AssertionError('Python layer fallback')):
                        for token, (logits, kv, routes) in zip(tokens, expected):
                            self.assert_bits_equal(model.forward([token]), logits)
                            self.assert_bits_equal(model.kv[:, :, :model.position], kv)
                            self.assertEqual(model.last_routes, routes)
                    self.assert_direct_delta(pipeline, direct_before)
                    self.assertEqual(model.store.reader.logical_bytes, reads)
                    if graph_mode == 1:
                        self.assertEqual(model._native_decoder.graph_stats()['token_graph_captures'], captures)
                    model.release_native_epoch()
                    self.assert_unpinned(model)

    def test_actual_generation_session_eos_and_cancellation_match_worker(self):
        from mana_engine.backends.shared.hf_session import HFSession
        for graph_mode in (0, 1):
            with self.subTest(graph_mode=graph_mode), self.model(context=32) as model:
                session = HFSession(model, model.store)
                initial = self.session_prefill(model, session, gpu_ids=(0, 2))
                self.configure_mode(model, graph_mode, 'worker')
                reference = session.generate(initial, 7)
                expected_ids = list(reference['token_ids'])
                expected_consumed = list(session.consumed)
                expected_logits = reference['logits'].clone()
                expected_kv = model.kv[:, :, :model.position].clone()
                initial = self.session_prefill(model, session, gpu_ids=(0, 2))
                self.configure_mode(model, graph_mode, 'direct')
                pipeline = self.service(model)
                before = pipeline.handoff_stats()
                seen = []
                with patch.object(model, '_forward_impl', side_effect=AssertionError('Python generation fallback')):
                    actual = session.generate(initial, 7, on_token=seen.append)
                self.assertEqual(actual['token_ids'], expected_ids)
                self.assertEqual(seen, expected_ids)
                self.assertEqual(actual['consumed_ids'], expected_ids[:-1])
                self.assertEqual(session.consumed, expected_consumed)
                self.assert_bits_equal(actual['logits'], expected_logits)
                self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
                self.assert_direct_delta(pipeline, before)
                # Run each stopping contract in both modes. No artificial
                # status, output token, KV row or CPU result is supplied.
                for stopping in ('eos', 'cancel'):
                    snapshots = []
                    for handoff in ('worker', 'direct'):
                        initial = self.session_prefill(model, session, gpu_ids=(0, 2))
                        self.configure_mode(model, graph_mode, handoff)
                        self.service(model)
                        delivered = []
                        def emit(token):
                            delivered.append(token)
                            return stopping == 'cancel' and len(delivered) == 2
                        result = session.generate(initial, 7,
                            eos={expected_ids[0]} if stopping == 'eos' else set(), on_token=emit)
                        count = 1 if stopping == 'eos' else 2
                        self.assertEqual(result['token_ids'], expected_ids[:count])
                        self.assertEqual(delivered, result['token_ids'])
                        self.assertEqual(session.consumed, self.prompt+expected_ids[:count-1])
                        snapshots.append((result['token_ids'], result['consumed_ids'],
                            result['logits'].clone(), model.kv[:, :, :model.position].clone()))
                    self.assertEqual(snapshots[0][:2], snapshots[1][:2])
                    self.assert_bits_equal(snapshots[0][2], snapshots[1][2])
                    self.assert_bits_equal(snapshots[0][3], snapshots[1][3])

    def test_real_ssd_faults_in_direct_generation_resume_exactly(self):
        from mana_engine.backends.shared.hf_session import HFSession
        for graph_mode in (0, 1):
            with self.subTest(graph_mode=graph_mode), self.model(context=32, direct=True) as model:
                session = HFSession(model, model.store)
                initial = self.session_prefill(model, session, gpu_ids=())
                self.configure_mode(model, graph_mode, 'worker')
                reference = session.generate(initial, 7)
                expected_logits = reference['logits'].clone()
                expected_kv = model.kv[:, :, :model.position].clone()
                expected_consumed = list(session.consumed)
                initial = self.session_prefill(model, session, gpu_ids=())
                # The fixture's real router selects 0/1/2/3 at both layers.
                # Remove original encoded RAM payloads only after prefill.
                missing = {(0, 2), (1, 2)}
                for key in missing:
                    self.remove_entry(model, 'host', key)
                self.configure_mode(model, graph_mode, 'direct')
                pipeline = self.service(model)
                callbacks_before = pipeline.handoff_stats()
                faults_before = model.native_stats()['decoder_faults']
                reads_before = model.store.reader.logical_bytes
                with patch.object(model, '_forward_impl', side_effect=AssertionError('Python SSD recomputation')):
                    actual = session.generate(initial, 7)
                self.assertEqual(actual['token_ids'], reference['token_ids'])
                self.assertEqual(session.consumed, expected_consumed)
                self.assert_bits_equal(actual['logits'], expected_logits)
                self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
                expected_bytes = sum(sum(spec.nbytes for spec in model.store.index.groups[key].values())
                                     for key in missing)
                self.assertEqual(model.store.reader.logical_bytes-reads_before, expected_bytes)
                self.assertEqual(model.native_stats()['decoder_faults']-faults_before, 2)
                self.assert_direct_delta(pipeline, callbacks_before)
                self.assertTrue(missing <= set(model.store.host.cache.entries))
                model.release_native_epoch()
                self.assert_unpinned(model)


@unittest.skipUnless(os.environ.get('MANA_ENGINE_RUN_PERSISTENT_CUDA') == '1',
                     'persistent CPU handoff CUDA acceptance is opt-in')
class GptPersistentHandoffCudaTests(unittest.TestCase):
    """Mode 2 owns a different graph topology: always construct it fresh.

    References come from independent fresh worker contexts over the same tiny
    immutable checkpoint. Expected outputs never select cache residents or
    train a routing policy. Any replay warmup below tests correctness only.
    """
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
    configure_mode = GptCpuHandoffCudaTests.configure_mode

    def persistent_service(self, model):
        model.prepare_generation()
        pipeline = model._native_decoder.pipeline
        stats = pipeline.handoff_stats()
        self.assertTrue({'mode', 'worker_callbacks', 'direct_callbacks',
                         'persistent_jobs', 'topology_locked'} <= set(stats))
        self.assertEqual(stats['mode'], 2)
        self.assertEqual(stats['worker_callbacks'], 0)
        self.assertEqual(stats['direct_callbacks'], 0)
        return pipeline

    def assert_persistent_work(self, model, pipeline, before):
        stats = pipeline.handoff_stats()
        self.assertEqual(stats['mode'], 2)
        self.assertEqual(stats['worker_callbacks'], 0)
        self.assertEqual(stats['direct_callbacks'], 0)
        # A full real CPU expert transaction completed through device-polled
        # dispatch and locked its graph topology, with no host callbacks.
        self.assertGreater(model.native_stats()['decoder_cpu_experts'], before['decoder_cpu_experts'])
        self.assertGreater(stats['persistent_jobs'], 0)
        self.assertEqual(stats['topology_locked'], 1)

    def test_fresh_persistent_context_matches_worker_every_logit_and_kv(self):
        for graph_mode in (0, 1):
            for gpu_ids in ((), (0, 2)):
                with self.subTest(graph_mode=graph_mode, gpu_ids=gpu_ids):
                    expected = []
                    tokens = (5, 6, 2, 9)
                    with self.model(context=32) as worker:
                        worker.native_cpu_handoff = 'worker'
                        prefix = self.prefill(worker, gpu_ids=gpu_ids)
                        self.configure_mode(worker, graph_mode, 'worker')
                        for token in tokens:
                            logits = worker.forward([token]).clone()
                            expected.append((logits, worker.kv[:, :, :worker.position].clone(),
                                             deepcopy(worker.last_routes)))
                    with self.model(context=32) as model:
                        # Select mode before a native service/context exists.
                        self.assertIsNone(model._native_pipeline)
                        model.native_cpu_handoff = 'persistent'
                        self.assertEqual(self.prefill(model, gpu_ids=gpu_ids), prefix)
                        self.configure_mode(model, graph_mode, 'persistent')
                        pipeline = self.persistent_service(model)
                        before = model.native_stats()
                        with patch.object(model, '_forward_impl', side_effect=AssertionError('Python persistent fallback')):
                            for token, (logits, kv, routes) in zip(tokens, expected):
                                self.assert_bits_equal(model.forward([token]), logits)
                                self.assert_bits_equal(model.kv[:, :, :model.position], kv)
                                self.assertEqual(model.last_routes, routes)
                        self.assert_persistent_work(model, pipeline, before)
                        if graph_mode == 1:
                            stats = model._native_decoder.graph_stats()
                            self.assertEqual(stats['token_graph_captures'], 1)
                            self.assertGreaterEqual(stats['token_graph_replays'], len(tokens)-1)
                        model.release_native_epoch()
                        self.assert_unpinned(model)

    def test_fresh_persistent_generation_and_stop_contracts_match_worker(self):
        from mana_engine.backends.shared.hf_session import HFSession
        for graph_mode in (0, 1):
            with self.subTest(graph_mode=graph_mode):
                with self.model(context=32) as worker:
                    worker.native_cpu_handoff = 'worker'
                    session = HFSession(worker, worker.store)
                    initial = self.session_prefill(worker, session, gpu_ids=(0, 2))
                    self.configure_mode(worker, graph_mode, 'worker')
                    reference = session.generate(initial, 7)
                    ids = list(reference['token_ids'])
                    expected_logits = reference['logits'].clone()
                    expected_kv = worker.kv[:, :, :worker.position].clone()
                    expected_consumed = list(session.consumed)
                # Every stopping scenario also starts a new native context;
                # no worker graph is switched into persistent mode.
                for stopping in ('complete', 'eos', 'cancel'):
                    with self.subTest(stopping=stopping), self.model(context=32) as model:
                        model.native_cpu_handoff = 'persistent'
                        session = HFSession(model, model.store)
                        initial = self.session_prefill(model, session, gpu_ids=(0, 2))
                        self.configure_mode(model, graph_mode, 'persistent')
                        pipeline = self.persistent_service(model)
                        before = model.native_stats()
                        delivered = []
                        def emit(token):
                            delivered.append(token)
                            return stopping == 'cancel' and len(delivered) == 2
                        with patch.object(model, '_forward_impl', side_effect=AssertionError('Python persistent token loop')):
                            actual = session.generate(initial, 7,
                                eos={ids[0]} if stopping == 'eos' else set(), on_token=emit)
                        count = {'complete': 7, 'eos': 1, 'cancel': 2}[stopping]
                        self.assertEqual(actual['token_ids'], ids[:count])
                        self.assertEqual(delivered, ids[:count])
                        self.assertEqual(actual['consumed_ids'], ids[:count-1])
                        self.assertEqual(session.consumed, self.prompt+ids[:count-1])
                        if stopping == 'complete':
                            self.assertEqual(session.consumed, expected_consumed)
                            self.assert_bits_equal(actual['logits'], expected_logits)
                            self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
                        if count > 1:
                            self.assert_persistent_work(model, pipeline, before)
                        else:
                            self.assertEqual(pipeline.handoff_stats()['mode'], 2)

    def test_persistent_replay_resumes_real_ssd_faults_without_host_callbacks(self):
        for graph_mode in (0, 1):
            with self.subTest(graph_mode=graph_mode):
                with self.model(context=32) as worker:
                    worker.native_cpu_handoff = 'worker'
                    prefix = self.prefill(worker, gpu_ids=())
                    self.configure_mode(worker, graph_mode, 'worker')
                    expected = worker.forward([5]).clone()
                    expected_kv = worker.kv[:, :, :worker.position].clone()
                with self.model(context=32, direct=True) as model:
                    model.native_cpu_handoff = 'persistent'
                    self.assertEqual(self.prefill(model, gpu_ids=()), prefix)
                    self.configure_mode(model, graph_mode, 'persistent')
                    pipeline = self.persistent_service(model)
                    # Establish/replay the persistent graph itself, then evict
                    # real RAM payloads. This tiny correctness probe is not a
                    # performance benchmark or a future-route placement policy.
                    self.assert_bits_equal(model.forward([5]), expected)
                    model.truncate(prefix)
                    model.release_native_epoch()
                    missing = {(0, 2), (1, 2)}
                    for key in missing:
                        self.remove_entry(model, 'host', key)
                    model.prepare_generation()
                    before = model.native_stats()
                    reads = model.store.reader.logical_bytes
                    captures = model._native_decoder.graph_stats().get('token_graph_captures', 0)
                    with patch.object(model, '_forward_impl', side_effect=AssertionError('Python persistent SSD recovery')):
                        self.assert_bits_equal(model.forward([5]), expected)
                    self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
                    self.assertEqual(model.native_stats()['decoder_faults']-before['decoder_faults'], 2)
                    self.assertEqual(model.store.reader.logical_bytes-reads,
                        sum(sum(spec.nbytes for spec in model.store.index.groups[key].values()) for key in missing))
                    self.assert_persistent_work(model, pipeline, before)
                    if graph_mode == 1:
                        self.assertEqual(model._native_decoder.graph_stats()['token_graph_captures'], captures)
                    model.release_native_epoch()
                    self.assert_unpinned(model)


# Reuse mechanics without unittest discovering every imported fixture test.
del Fixture


if __name__ == '__main__':
    unittest.main()
