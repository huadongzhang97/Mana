"""CPU-only ABI/ownership contracts for GPT CPU service handoff selection.

No model checkpoint, CUDA context or real native DLL is loaded here. Arithmetic
and stream callback behavior require the separate opt-in tiny CUDA suite.
"""
import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mana_engine.backends.gpt_oss.hf_gpt_native import GptNativePipeline


class Symbol:
    def __init__(self, value=0):
        self.value = value

    def __call__(self, *args):
        return self.value


class AbiOneLibrary:
    def __init__(self, additive):
        self.additive = additive
        self.symbols = {}

    def __getattr__(self, name):
        if not self.additive and name in (
                'gpt_native_set_cpu_handoff', 'gpt_native_cpu_handoff_stats',
                'gpt_native_persistent_stats'):
            raise AttributeError(name)
        if name not in self.symbols:
            value = 1 if name == 'gpt_native_abi' else 0
            self.symbols[name] = Symbol(value)
        return self.symbols[name]


def pipeline(mode='worker', *, setter=True, getter=True):
    p = GptNativePipeline.__new__(GptNativePipeline)
    p.model = SimpleNamespace(native_cpu_handoff=mode)
    p.closed = p.active = False
    p.ctx = ctypes.c_void_p(123456)
    calls = []
    p.dll = SimpleNamespace(gpt_native_last_error=lambda: b'idle callback test failure')
    if setter:
        p.dll.gpt_native_set_cpu_handoff = lambda ctx, value: calls.append((ctx, value)) or 0
    if getter:
        def stats(ctx, values):
            calls.append(('stats', ctx))
            values[:] = (int(getattr(p, '_cpu_handoff_mode', 0)), 13, 17)
            return 0
        p.dll.gpt_native_cpu_handoff_stats = stats
    return p, calls


class GptCpuHandoffBridgeTests(unittest.TestCase):
    def test_legacy_abi_one_library_binds_and_retains_worker_compatibility(self):
        p, _ = pipeline(setter=False, getter=False)
        library = AbiOneLibrary(additive=False)
        with patch('mana_engine.backends.gpt_oss.hf_gpt_native.Path.exists', return_value=True), \
                patch('mana_engine.backends.gpt_oss.hf_gpt_native.ctypes.CDLL', return_value=library):
            p._load()
        p._configure_cpu_handoff()
        self.assertEqual(p._cpu_handoff_mode, 0)
        self.assertEqual(p.handoff_stats(), {})
        p.model.native_cpu_handoff = 'direct'
        with self.assertRaisesRegex(RuntimeError, 'rebuilding gpt_native'):
            p._configure_cpu_handoff()
        self.assertEqual(p._cpu_handoff_mode, 0)

    def test_new_additive_symbols_receive_correct_abi_signatures(self):
        p, _ = pipeline()
        library = AbiOneLibrary(additive=True)
        with patch('mana_engine.backends.gpt_oss.hf_gpt_native.Path.exists', return_value=True), \
                patch('mana_engine.backends.gpt_oss.hf_gpt_native.ctypes.CDLL', return_value=library):
            p._load()
        self.assertEqual(library.gpt_native_set_cpu_handoff.argtypes,
                         [ctypes.c_void_p, ctypes.c_int])
        self.assertEqual(library.gpt_native_cpu_handoff_stats.argtypes,
                         [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)])
        self.assertEqual(library.gpt_native_persistent_stats.argtypes,
                         [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)])
        self.assertIs(library.gpt_native_set_cpu_handoff.restype, ctypes.c_int)
        self.assertIs(library.gpt_native_cpu_handoff_stats.restype, ctypes.c_int)
        self.assertIs(library.gpt_native_persistent_stats.restype, ctypes.c_int)

    def test_explicit_direct_cannot_silently_use_a_legacy_library(self):
        p, calls = pipeline('direct', setter=False)
        with self.assertRaisesRegex(RuntimeError, 'direct CPU handoff requires'):
            p._configure_cpu_handoff()
        self.assertFalse(hasattr(p, '_cpu_handoff_mode'))
        self.assertEqual(calls, [])

    def test_idle_mode_switches_publish_once_and_keep_same_context(self):
        p, calls = pipeline()
        ctx = p.ctx
        p._configure_cpu_handoff()
        p._configure_cpu_handoff()
        p.model.native_cpu_handoff = 'direct'
        p._configure_cpu_handoff()
        p._configure_cpu_handoff()
        p.model.native_cpu_handoff = 'worker'
        p._configure_cpu_handoff()
        self.assertEqual(calls, [(ctx, 0), (ctx, 1), (ctx, 0)])
        self.assertIs(p.ctx, ctx)
        self.assertEqual(p._cpu_handoff_mode, 0)

    def test_fresh_persistent_mode_publishes_two_once(self):
        p, calls = pipeline('persistent')
        ctx = p.ctx
        p._configure_cpu_handoff()
        p._configure_cpu_handoff()
        self.assertEqual(calls, [(ctx, 2)])
        self.assertEqual(p._cpu_handoff_mode, 2)
        # A library with the original three-counter getter remains readable.
        self.assertEqual(p.handoff_stats(), dict(mode=2, worker_callbacks=13, direct_callbacks=17))

    def test_explicit_persistent_cannot_silently_use_a_legacy_library(self):
        p, calls = pipeline('persistent', setter=False, getter=False)
        with self.assertRaisesRegex(RuntimeError, 'persistent CPU handoff requires rebuilding'):
            p._configure_cpu_handoff()
        self.assertFalse(hasattr(p, '_cpu_handoff_mode'))
        self.assertEqual(calls, [])

    def test_optional_persistent_stats_reads_exactly_two_additive_values(self):
        p, calls = pipeline('persistent')
        p._configure_cpu_handoff()
        def persistent_stats(ctx, values):
            self.assertEqual(len(values), 2)
            calls.append(('persistent-stats', ctx))
            values[:] = (42, 1)
            return 0
        p.dll.gpt_native_persistent_stats = persistent_stats
        self.assertEqual(p.handoff_stats(), dict(mode=2, worker_callbacks=13,
            direct_callbacks=17, persistent_jobs=42, topology_locked=1))
        self.assertEqual(calls[-1], ('persistent-stats', p.ctx))

    def test_persistent_stats_failure_propagates_without_fabricating_counts(self):
        p, _ = pipeline('persistent')
        p._configure_cpu_handoff()
        p.dll.gpt_native_persistent_stats = lambda ctx, values: 5
        with self.assertRaisesRegex(RuntimeError, 'gpt_native_persistent_stats failed'):
            p.handoff_stats()

    def test_invalid_mode_never_reaches_native_setter(self):
        for value in (None, True, 1, '', 'Direct', 'direct ', [], {}):
            with self.subTest(value=value):
                p, calls = pipeline(value)
                with self.assertRaisesRegex(ValueError, 'worker, direct or persistent'):
                    p._configure_cpu_handoff()
                self.assertEqual(calls, [])

    def test_unprepared_closed_or_active_pipeline_rejects_even_cached_mode(self):
        for field, value in (('ctx', None), ('closed', True), ('active', True)):
            for cached in (False, True):
                with self.subTest(field=field, cached=cached):
                    p, calls = pipeline()
                    if cached:
                        p._cpu_handoff_mode = 0
                    setattr(p, field, value)
                    with self.assertRaisesRegex(RuntimeError, 'idle'):
                        p._configure_cpu_handoff()
                    self.assertEqual(calls, [])

    def test_native_rejection_propagates_without_committing_mode_cache(self):
        p, _ = pipeline('direct')
        p._cpu_handoff_mode = 0
        p.dll.gpt_native_set_cpu_handoff = lambda ctx, value: 7
        with self.assertRaisesRegex(RuntimeError, 'gpt_native_set_cpu_handoff failed.*idle callback'):
            p._configure_cpu_handoff()
        self.assertEqual(p._cpu_handoff_mode, 0)

    def test_stats_report_actual_native_counts_and_missing_unprepared_is_empty(self):
        p, calls = pipeline('direct')
        p._configure_cpu_handoff()
        self.assertEqual(p.handoff_stats(), dict(mode=1, worker_callbacks=13, direct_callbacks=17))
        self.assertEqual(calls[-1], ('stats', p.ctx))
        p.ctx = None
        calls.clear()
        self.assertEqual(p.handoff_stats(), {})
        self.assertEqual(calls, [])
        p, calls = pipeline(getter=False)
        self.assertEqual(p.handoff_stats(), {})
        self.assertEqual(calls, [])

    def test_stats_native_failure_is_not_replaced_by_zero_counters(self):
        p, _ = pipeline()
        p.dll.gpt_native_cpu_handoff_stats = lambda ctx, values: 9
        with self.assertRaisesRegex(RuntimeError, 'gpt_native_cpu_handoff_stats failed'):
            p.handoff_stats()


class AdaptiveNativeWindowBridgeTests(unittest.TestCase):
    def test_zero_copy_budget_uses_one_native_segment_and_accounts_real_fault_once(self):
        from mana_engine.backends.gpt_oss.hf_gpt_online import GptOnlinePlacement
        from tests.test_hf_gpt_online import window_fixture
        from tests.test_hf_gpt_decoder import Tensor
        for fault in (False, True):
            with self.subTest(fault=fault):
                sequence = list(range(8, 28))
                d, m, events, _, kv, calls, boundaries = window_fixture(
                    True, sequence, fault_generate=fault)
                controller = GptOnlinePlacement(3, 4, 2, 8)
                controller.begin_request(20, 0)
                d._placement_controller = lambda: controller
                result = d.generate_from_logits(Tensor(), 20)
                self.assertEqual(result['token_ids'], sequence)
                self.assertEqual(result['consumed_ids'], sequence[:-1])
                self.assertEqual(kv, sequence[:-1])
                self.assertEqual(m.position, 24)
                self.assertEqual(controller.successful_decode_tokens, 19)
                self.assertEqual(events.count('host-retain'), 19)
                self.assertEqual(boundaries, [])
                self.assertFalse(any(call[0] == 'forward' for call in calls))
                self.assertEqual(sum(call[0] == 'generate' for call in calls), 2 if fault else 1)


if __name__ == '__main__':
    unittest.main()
