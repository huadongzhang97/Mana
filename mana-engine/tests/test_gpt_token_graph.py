"""CPU-only fake-DLL coverage for additive ABI and helper ownership."""
import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mana_engine.backends.gpt_oss.hf_gpt_token_graph import GptTokenGraph


class Function:
    def __init__(self, callback):
        self.callback = callback
        self.calls = []
        self.argtypes = self.restype = None

    def __call__(self, *args):
        self.calls.append(args)
        return self.callback(*args)


class Decoder:
    def __init__(self):
        self.ctx = 123
        self.active = False
        self.mode = 0
        self.setter_result = self.query_result = 0
        self.values = [0]*9
        self.dll = SimpleNamespace(
            gpt_decoder_set_token_graph=Function(self.set_mode),
            gpt_decoder_token_graph_stats=Function(self.stats))

    def set_mode(self, context, helpers, mode):
        if not self.setter_result:
            self.mode = mode
            self.values[0] = mode
        return self.setter_result

    def stats(self, context, values):
        if not self.query_result:
            for i, value in enumerate(self.values):
                values[i] = value
        return self.query_result

    @staticmethod
    def _check(code, operation):
        if code:
            raise RuntimeError(operation+' failed')


NAMES = ('gpt_graph_embed_phase', 'gpt_graph_kv_write',
         'gpt_graph_attention', 'gpt_graph_attention_workspace_bytes')


def library(abi=1):
    result = SimpleNamespace(gpt_graph_kernels_abi=Function(lambda: abi))
    for name in NAMES:
        # Only take an actual C function address; never execute CUDA or this stub.
        setattr(result, name, ctypes.CFUNCTYPE(None)(lambda: None))
    return result


class TokenGraphTests(unittest.TestCase):
    def setUp(self):
        self.decoder = Decoder()
        self.graph = GptTokenGraph(self.decoder)
        self.helpers = library()
        self.file_patch = patch('mana_engine.backends.gpt_oss.hf_gpt_token_graph.Path.is_file', return_value=True)
        self.load_patch = patch('mana_engine.backends.gpt_oss.hf_gpt_token_graph.ctypes.CDLL', return_value=self.helpers)
        self.file = self.file_patch.start()
        self.load = self.load_patch.start()
        self.addCleanup(self.load_patch.stop)
        self.addCleanup(self.file_patch.stop)

    def test_additive_native_signatures(self):
        self.assertEqual(self.graph.setter.argtypes,
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int32])
        self.assertEqual(self.graph.query.argtypes,
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)])
        self.assertIs(self.graph.setter.restype, ctypes.c_int32)
        self.assertIs(self.graph.query.restype, ctypes.c_int32)

    def test_missing_native_export_requires_rebuild(self):
        for name in ('gpt_decoder_set_token_graph', 'gpt_decoder_token_graph_stats'):
            decoder = Decoder()
            delattr(decoder.dll, name)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, 'rebuilding'):
                GptTokenGraph(decoder)

    def test_default_zero_uses_no_helper_library(self):
        self.graph.configure(False)
        self.assertEqual(self.graph.setter.calls, [(123, None, 0)])
        self.load.assert_not_called()
        self.assertEqual(self.graph.cached['mode'], 0)

    def test_mode_validation(self):
        for value in (-1, 3, 1.0, '1', None, []):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.graph.configure(value)
        self.assertFalse(self.graph.setter.calls)
        self.load.assert_not_called()

    def test_helper_addresses_preserve_documented_order(self):
        self.graph.configure(True)
        context, table, mode = self.graph.setter.calls[-1]
        self.assertEqual((context, mode), (123, 1))
        expected = [ctypes.cast(getattr(self.helpers, name), ctypes.c_void_p).value for name in NAMES]
        self.assertEqual(list(table), expected)
        self.assertIs(self.graph.library, self.helpers)
        self.assertEqual(self.helpers.gpt_graph_kernels_abi.argtypes, [])
        self.assertIs(self.helpers.gpt_graph_kernels_abi.restype, ctypes.c_int)

    def test_modes_reuse_library_and_disabling_retains_ownership(self):
        self.graph.configure(True)
        pointers = self.graph.helpers
        self.graph.configure(2)
        self.assertIs(self.graph.setter.calls[-1][1], pointers)
        self.graph.configure(False)
        self.assertEqual(self.graph.setter.calls[-1], (123, None, 0))
        self.assertIs(self.graph.library, self.helpers)
        self.assertIs(self.graph.helpers, pointers)
        self.assertEqual(self.load.call_count, 1)

    def test_same_mode_and_same_context_is_noop(self):
        self.graph.configure(1)
        calls, queries = len(self.graph.setter.calls), len(self.graph.query.calls)
        self.graph.configure(True)
        self.assertEqual(len(self.graph.setter.calls), calls)
        self.assertEqual(len(self.graph.query.calls), queries)

    def test_recreated_context_is_configured_even_when_mode_matches(self):
        self.graph.configure(True)
        self.decoder.ctx = ctypes.c_void_p(124)
        self.graph.configure(True)
        self.assertEqual(self.graph.setter.calls[-1][0].value, 124)
        self.assertEqual(len(self.graph.setter.calls), 2)
        self.assertEqual(self.load.call_count, 1)

    def test_pointer_value_equivalence_does_not_reconfigure(self):
        self.graph.configure(True)
        self.decoder.ctx = ctypes.c_void_p(123)
        self.graph.configure(True)
        self.assertEqual(len(self.graph.setter.calls), 1)

    def test_missing_helper_file_has_no_native_side_effect(self):
        self.file.return_value = False
        with self.assertRaisesRegex(RuntimeError, 'helpers are missing'):
            self.graph.configure(True)
        self.load.assert_not_called()
        self.assertFalse(self.graph.setter.calls)
        self.assertIsNone(self.graph.library)

    def test_wrong_helper_abi_is_not_published(self):
        self.load.return_value = library(2)
        with self.assertRaisesRegex(RuntimeError, 'unsupported'):
            self.graph.configure(True)
        self.assertFalse(self.graph.setter.calls)
        self.assertIsNone(self.graph.library)

    def test_missing_helper_export_is_not_published(self):
        delattr(self.helpers, NAMES[2])
        with self.assertRaises(AttributeError):
            self.graph.configure(True)
        self.assertFalse(self.graph.setter.calls)
        self.assertIsNone(self.graph.library)

    def test_rejected_setter_retains_library_and_supports_retry(self):
        self.decoder.setter_result = -1
        with self.assertRaisesRegex(RuntimeError, 'set_token_graph'):
            self.graph.configure(True)
        self.assertIs(self.graph.library, self.helpers)
        self.assertIsNotNone(self.graph.helpers)
        self.assertEqual(self.graph.mode, 0)
        self.assertFalse(self.graph.query.calls)
        self.decoder.setter_result = 0
        self.graph.configure(True)
        self.assertEqual(len(self.graph.setter.calls), 2)
        self.assertEqual(self.load.call_count, 1)

    def test_query_failure_does_not_drop_successful_native_owners(self):
        self.decoder.query_result = -1
        with self.assertRaisesRegex(RuntimeError, 'token_graph_stats'):
            self.graph.configure(2)
        self.assertEqual(self.graph.mode, 2)
        self.assertEqual(self.decoder.mode, 2)
        self.assertIs(self.graph.library, self.helpers)

    def test_failed_reconfiguration_invalidates_native_context_match(self):
        self.graph.configure(1)
        pointers = self.graph.helpers
        def reset_native_then_fail(context, helpers, mode):
            self.decoder.mode = self.decoder.values[0] = 0
            return -1
        self.graph.setter.callback = reset_native_then_fail
        with self.assertRaisesRegex(RuntimeError, 'set_token_graph'):
            self.graph.configure(2)
        self.assertEqual(self.graph.mode, 1)
        self.assertIsNone(self.graph._context)
        self.assertIs(self.graph.library, self.helpers)
        self.assertIs(self.graph.helpers, pointers)
        self.assertEqual(self.graph.snapshot()['mode'], 0)
        self.graph.setter.callback = self.decoder.set_mode
        self.graph.configure(1)
        self.assertEqual(len(self.graph.setter.calls), 3)
        self.assertEqual(self.decoder.mode, 1)
        self.assertEqual(self.graph.cached['mode'], 1)
        self.assertEqual(self.load.call_count, 1)

    def test_snapshot_reads_all_fields_and_returns_a_copy(self):
        self.decoder.values = list(range(9))
        result = self.graph.snapshot()
        self.assertEqual(result, dict(zip(GptTokenGraph.fields, range(9))))
        result['captures'] = 999
        self.assertEqual(self.graph.cached['captures'], 2)

    def test_snapshot_while_active_or_context_destroyed_uses_cache(self):
        self.decoder.values = list(range(9))
        expected = self.graph.snapshot()
        queries = len(self.graph.query.calls)
        self.decoder.active = True
        self.assertEqual(self.graph.snapshot(), expected)
        self.decoder.active = False
        self.decoder.ctx = None
        self.assertEqual(self.graph.snapshot(), expected)
        self.assertEqual(len(self.graph.query.calls), queries)

    def test_configuration_requires_live_idle_context(self):
        for context in (None, 0, ctypes.c_void_p()):
            self.decoder.ctx = context
            with self.subTest(context=context), self.assertRaisesRegex(RuntimeError, 'live idle'):
                self.graph.configure(True)
        self.decoder.ctx, self.decoder.active = 123, True
        with self.assertRaisesRegex(RuntimeError, 'live idle'):
            self.graph.configure(True)
        self.load.assert_not_called()
        self.assertFalse(self.graph.setter.calls)

    def test_close_requires_context_destroyed_and_rejects_reuse(self):
        self.graph.configure(True)
        with self.assertRaisesRegex(RuntimeError, 'destroy the native decoder'):
            self.graph.close()
        self.assertIs(self.graph.library, self.helpers)
        snapshot = self.graph.snapshot()
        self.decoder.ctx = None
        self.graph.close()
        self.assertIsNone(self.graph.library)
        self.assertIsNone(self.graph.helpers)
        self.graph.close()
        self.decoder.ctx = 124
        with self.assertRaisesRegex(RuntimeError, 'live idle'):
            self.graph.configure(True)
        self.assertEqual(self.graph.snapshot(), snapshot)


if __name__ == '__main__':
    unittest.main()
