"""Real tiny MXFP4 model checks for the complete-token graph.

Mode 2 is the same new attention math without whole-token capture. Comparing
it with mode 1 isolates capture correctness from attention reduction changes.
These are correctness checks, never performance measurements.
"""
import ctypes
from unittest.mock import patch
import unittest

from tests import test_hf_gpt_decoder_cuda as decoder_tests


# Unexpected failed cleanup must not unload callback/DLL owners while native
# state is retained. Normally empty; the process owns failed fixtures until exit.
_FAILED_CAPTURE_OWNERS = []


class GptTokenGraphCudaTests(unittest.TestCase):
    setUpClass = classmethod(decoder_tests.GptFullDecoderCudaTests.setUpClass.__func__)
    assert_bits_equal = decoder_tests.GptFullDecoderCudaTests.assert_bits_equal
    drain = decoder_tests.GptFullDecoderCudaTests.drain
    remove_entry = decoder_tests.GptFullDecoderCudaTests.remove_entry
    prefill = decoder_tests.GptFullDecoderCudaTests.prefill
    assert_unpinned = decoder_tests.GptFullDecoderCudaTests.assert_unpinned
    model = decoder_tests.GptFullDecoderCudaTests.model
    configure = decoder_tests.GptFullDecoderCudaTests.configure
    session_prefill = decoder_tests.GptFullDecoderCudaTests.session_prefill
    prompt = [3, 1, 7, 4, 9]

    def graph_mode(self, model, mode):
        self.configure(model, full=True)
        model.native_token_graph = mode

    def test_graph_and_same_math_eager_match_every_logit_and_kv(self):
        for gpu_ids in ((), (0, 2), (0, 1, 2, 3)):
            with self.subTest(gpu_ids=gpu_ids), self.model(context=32) as model:
                prefix = self.prefill(model, gpu_ids)
                history = model.kv[:, :, :prefix].clone()
                self.graph_mode(model, 2)
                expected = []
                tokens = (5, 6, 2, 9, 1, 3)
                for token in tokens:
                    logits = model.forward([token]).clone()
                    expected.append((logits, model.kv[:, :, :model.position].clone()))
                model.truncate(prefix)
                self.graph_mode(model, 1)
                with patch.object(model, '_forward_impl', side_effect=AssertionError('Python model loop')):
                    for token, (logits, kv) in zip(tokens, expected):
                        self.assert_bits_equal(model.forward([token]), logits)
                        self.assert_bits_equal(model.kv[:, :, :model.position], kv)
                        self.assert_bits_equal(model.kv[:, :, :prefix], history)
                stats = model._native_decoder.graph_stats()
                self.assertEqual(stats['token_graph_captures'], 1)
                self.assertGreaterEqual(stats['token_graph_replays'], len(tokens)-1)
                # Reset/truncate must not leave a captured position or sample.
                model.truncate(prefix)
                self.assert_bits_equal(model.forward([tokens[0]]), expected[0][0])

    def test_captured_graph_resumes_two_real_ssd_faults_exactly(self):
        with self.model(context=32, direct=True) as model:
            prefix = self.prefill(model, gpu_ids=())
            self.graph_mode(model, 2)
            expected = model.forward([5]).clone()
            expected_kv = model.kv[:, :, :model.position].clone()
            model.truncate(prefix)
            self.graph_mode(model, 1)
            self.assert_bits_equal(model.forward([5]), expected)  # Capture.
            model.truncate(prefix)
            model.release_native_epoch()
            missing = {(0, 2), (1, 2)}
            for key in missing:
                self.remove_entry(model, 'host', key)
            decoder = model._native_decoder
            before = model.native_stats()
            replay_before = decoder.graph_stats()['token_graph_replays']
            reads = model.store.reader.logical_bytes
            with patch.object(model, '_forward_impl', side_effect=AssertionError('Python SSD fallback')):
                self.assert_bits_equal(model.forward([5]), expected)
            self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
            self.assertEqual(model.store.reader.logical_bytes-reads,
                sum(sum(s.nbytes for s in model.store.index.groups[key].values()) for key in missing))
            self.assertEqual(model._native_decoder.graph_stats()['token_graph_captures'], 1)
            self.assertEqual(decoder.graph_stats()['token_graph_replays']-replay_before, 1)
            self.assertEqual(model.native_stats()['decoder_faults']-before['decoder_faults'], 2)

    def test_generation_session_eos_cancel_and_external_sample(self):
        from mana_engine.backends.shared.hf_session import HFSession
        with self.model(context=32) as model:
            session = HFSession(model, model.store)
            initial = self.session_prefill(model, session)
            self.graph_mode(model, 2)
            reference = session.generate(initial, 7)
            expected_ids = list(reference['token_ids'])
            expected_consumed = list(session.consumed)
            expected_logits = reference['logits'].clone()
            expected_kv = model.kv[:, :, :model.position].clone()
            initial = self.session_prefill(model, session)
            self.graph_mode(model, 1)
            seen = []
            result = session.generate(initial, 7, on_token=seen.append)
            self.assertEqual(seen, expected_ids)
            self.assertEqual(result['token_ids'], expected_ids)
            self.assertEqual(session.consumed, expected_consumed)
            self.assert_bits_equal(result['logits'], expected_logits)
            self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
            # A borrowed cached graph sample must never replace external logits.
            supplied_id = (expected_ids[-1]+1) % model.config['vocab_size']
            supplied = self.t.zeros_like(initial)
            supplied.reshape(-1)[supplied_id] = 10
            decoder = model._native_decoder
            selected = ctypes.c_int64(-1)
            decoder._check(decoder.dll.gpt_decoder_sample(decoder.ctx,
                supplied.data_ptr(), ctypes.byref(selected), decoder._stream.cuda_stream),
                'gpt_decoder_sample')
            self.assertEqual(selected.value, supplied_id)
            for cancel in (False, True):
                initial = self.session_prefill(model, session)
                self.graph_mode(model, 1)
                seen = []
                def deliver(token):
                    seen.append(token)
                    return cancel and len(seen) == 2
                result = session.generate(initial, 7,
                    eos=set() if cancel else {expected_ids[0]}, on_token=deliver)
                count = 2 if cancel else 1
                self.assertEqual(result['token_ids'], expected_ids[:count])
                self.assertEqual(session.consumed, self.prompt+expected_ids[:count-1])
            model.release_native_epoch()
            self.assert_unpinned(model)

    def _capture_helper_failure(self, helper_index, helper_name, prototype, failure_call):
        with self.model(context=32) as model:
            prefix = self.prefill(model, gpu_ids=(0, 2))
            history = model.kv[:, :, :prefix].clone()
            self.graph_mode(model, 1)
            model.prepare_generation()
            decoder = model._native_decoder
            driver = decoder._token_graph_driver
            original = getattr(driver.library, helper_name)
            original.argtypes = list(prototype._argtypes_)
            original.restype = ctypes.c_int
            calls = []

            @prototype
            def injected(*args):
                calls.append(len(calls)+1)
                if len(calls) == failure_call:
                    return 1  # cudaErrorInvalidValue; no fake service/drain API.
                return original(*args)

            table = (ctypes.c_uint64*4)(*driver.helpers)
            table[helper_index] = ctypes.cast(injected, ctypes.c_void_p).value
            # The real DLL, C function and callback/table all outlive native
            # destroy, including a failed cleanup which keeps an opaque ctx.
            owners = (driver.library, original, injected, table)
            decoder._test_capture_helper_owners = owners
            try:
                decoder._check(decoder.dll.gpt_decoder_set_token_graph(
                    decoder.ctx, table, 1), 'set failure-injection helper')
                with self.assertRaisesRegex(RuntimeError, 'token graph'):
                    model.forward([5])
                self.assertEqual(len(calls), failure_call)
                self.assertEqual(model.position, prefix)
                with self.assertRaisesRegex(RuntimeError, 'failed token graph'):
                    model.forward([6])
                self.assertEqual(len(calls), failure_call)
            finally:
                try:
                    decoder.close()
                except BaseException:
                    _FAILED_CAPTURE_OWNERS.append((model, decoder, owners))
                    raise
                del decoder._test_capture_helper_owners
            self.assertIsNone(decoder.ctx)
            self.assertIsNone(decoder._token_graph_driver)
            # Only enqueue further CUDA diagnostics after close has confirmed
            # that both streams/capture state have been safely drained.
            self.assert_bits_equal(model.kv[:, :, :prefix], history)

    def test_capture_embed_failure_poison_rejects_reuse_and_destroy_drains(self):
        p, i = ctypes.c_void_p, ctypes.c_int32
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, p, p, p,
            ctypes.POINTER(ctypes.c_int64), p, p, p, i, i, i, i,
            ctypes.POINTER(ctypes.c_int32), p)
        # First embed is the real token warmup; second is graph recording.
        self._capture_helper_failure(0, 'gpt_graph_embed_phase', prototype, 2)

    def test_capture_later_attention_failure_retains_recorded_branch_owners(self):
        p, i = ctypes.c_void_p, ctypes.c_int32
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, p, p, p,
            ctypes.POINTER(ctypes.c_int64), p, p, p, p, i, i, i, i, i,
            ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32), p)
        # The tiny fixture has two layers: warmup attention1/2, then graph
        # layer0 attention3 + its CPU branch, then graph layer1 attention4.
        self._capture_helper_failure(2, 'gpt_graph_attention', prototype, 4)


if __name__ == '__main__':
    unittest.main()
