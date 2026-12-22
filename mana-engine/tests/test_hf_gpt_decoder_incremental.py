"""CPU-only coordination checks for incremental SSD descriptors/fault polling.

Import the production bridge after the staged implementation is merged. These
tests allocate no Torch tensors, load no DLLs and never launch a model/GPU.
"""
from contextlib import contextmanager
import ctypes
import threading
from types import SimpleNamespace
import unittest

from tests.test_hf_gpt_decoder import setup_decoder


class RawEntries:
    def __init__(self, events, entries):
        self.events, self.entries = events, entries
        self.lock = threading.RLock()

    def acquire(self, key):
        self.events.append(('pin', key))
        entry = self.entries.get(key)
        if entry is not None:
            entry.pins += 1
            entry.used = True
        return entry

    def release(self, entry):
        if entry.pins <= 0:
            raise AssertionError('temporary lease released more than once')
        entry.pins -= 1
        self.events.append(('unpin', entry.key))


def fault_decoder(extension=True, enabled=True):
    decoder, model, events = setup_decoder()
    model.config['num_experts_per_tok'] = 4
    model.native_incremental_faults = enabled
    cpu = SimpleNamespace(key=(1, 1), used=False, pins=1)
    gpu = SimpleNamespace(key=(1, 0), used=False, pins=1)
    cpu_raw = RawEntries(events, {cpu.key: cpu})
    gpu_raw = RawEntries(events, {gpu.key: gpu})
    model.store.host.cache = SimpleNamespace(cache=cpu_raw)
    model.store.gpu.cache = SimpleNamespace(cache=gpu_raw)
    old_epoch = SimpleNamespace(gpu_keys={gpu.key}, cpu_keys={cpu.key},
        _entries={'gpu': {gpu.key: (gpu, object())}, 'cpu': {cpu.key: (cpu, object())}})
    decoder.pipeline.epoch = old_epoch

    def extend(missing):
        events.append(('extend', tuple(missing)))
        # Existing selected entries must stay protected while the extension
        # installs missing descriptors in the still-published resident epoch.
        if cpu.pins != 2 or gpu.pins != 2:
            raise AssertionError('selected existing experts were not temporarily pinned')
        if isinstance(extension, BaseException):
            raise extension
        return extension

    def release():
        events.append('release')
        if cpu.pins != 2 or gpu.pins != 2:
            raise AssertionError('fallback released the epoch before protecting its selected experts')
        cpu.pins -= 1
        gpu.pins -= 1
        decoder.pipeline.epoch = None

    @contextmanager
    def host_expert(layer, expert):
        key = layer, expert
        events.append(('host-load', key))
        entry = SimpleNamespace(key=key, used=False, pins=1)
        cpu_raw.entries[key] = entry
        try:
            yield object()
        finally:
            cpu_raw.release(entry)

    def prepare():
        events.append('rebuild')
        if any(e.pins <= 0 for e in (*cpu_raw.entries.values(), *gpu_raw.entries.values())):
            raise AssertionError('selected working set was unprotected before descriptor publication')
        for entry in (*cpu_raw.entries.values(), *gpu_raw.entries.values()):
            entry.pins += 1
        decoder.pipeline.epoch = SimpleNamespace(gpu_keys={gpu.key},
            cpu_keys=set(cpu_raw.entries), _entries={})

    decoder.pipeline.try_extend_host = extend
    decoder.pipeline.release_epoch = release
    decoder.pipeline.prepare = prepare
    model.store.host_expert = host_expert
    return decoder, model, events, old_epoch, cpu_raw, gpu_raw


class IncrementalDecoderFaultTests(unittest.TestCase):
    def test_success_extends_all_missing_without_releasing_or_rebuilding(self):
        decoder, model, events, old_epoch, cpu, gpu = fault_decoder()
        missing = decoder._load_fault_layer(1, [0, 1, 2, 3])
        self.assertEqual(missing, {(1, 2), (1, 3)})
        self.assertEqual([e for e in events if isinstance(e, tuple) and e[0]=='extend'],
                         [('extend', ((1, 2), (1, 3)))])
        self.assertNotIn('release', events)
        self.assertNotIn('rebuild', events)
        self.assertFalse(any(isinstance(e, tuple) and e[0]=='host-load' for e in events))
        self.assertIs(decoder.pipeline.epoch, old_epoch)
        self.assertEqual(decoder._counters['decoder_fault_incremental_updates'], 1)
        self.assertEqual(decoder._counters['decoder_fault_full_rebuilds'], 0)
        self.assertGreaterEqual(decoder._counters['decoder_fault_load_seconds'], 0)
        for raw in (cpu, gpu):
            for entry in raw.entries.values():
                self.assertEqual(entry.pins, 1)
                self.assertFalse(entry.used, 'protecting ownership must not record another route use')

    def test_declined_extension_keeps_old_bounded_fault_fallback(self):
        decoder, _, events, old_epoch, cpu, gpu = fault_decoder(extension=False)
        missing = decoder._load_fault_layer(1, [0, 1, 2, 3])
        self.assertEqual(missing, {(1, 2), (1, 3)})
        self.assertLess(events.index(('extend', ((1,2),(1,3)))), events.index('release'))
        self.assertLess(events.index('release'), events.index(('host-load', (1,2))))
        self.assertLess(events.index(('host-load', (1,3))), events.index('rebuild'))
        self.assertIsNot(decoder.pipeline.epoch, old_epoch)
        self.assertEqual(set(cpu.entries), {(1,1),(1,2),(1,3)})
        self.assertTrue(all(e.pins == 1 for e in (*cpu.entries.values(), *gpu.entries.values())))
        self.assertEqual(decoder._counters['decoder_fault_incremental_updates'], 0)
        self.assertEqual(decoder._counters['decoder_fault_full_rebuilds'], 1)

    def test_disabled_incremental_mode_never_calls_extension(self):
        decoder, _, events, _, _, _ = fault_decoder(extension=AssertionError('extension called'), enabled=False)
        self.assertEqual(decoder._load_fault_layer(1,[0,1,2,3]), {(1,2),(1,3)})
        self.assertFalse(any(isinstance(e,tuple) and e[0]=='extend' for e in events))
        self.assertIn('release', events)
        self.assertIn('rebuild', events)
        self.assertEqual(decoder._counters['decoder_fault_full_rebuilds'], 1)

    def test_extension_error_preserves_original_epoch_and_releases_temporary_pins(self):
        injected = RuntimeError('incremental descriptor publication failed')
        decoder, _, events, old_epoch, cpu, gpu = fault_decoder(extension=injected)
        with self.assertRaises(RuntimeError) as caught:
            decoder._load_fault_layer(1,[0,1,2,3])
        self.assertIs(caught.exception, injected)
        self.assertIs(decoder.pipeline.epoch, old_epoch)
        self.assertNotIn('release',events)
        self.assertNotIn('rebuild',events)
        self.assertTrue(all(e.pins == 1 for e in (*cpu.entries.values(), *gpu.entries.values())))

    def test_fault_with_no_missing_expert_rejects_nonprogressing_retry(self):
        decoder, _, events, _, cpu, gpu = fault_decoder()
        with self.assertRaisesRegex(RuntimeError, 'no missing expert'):
            decoder._load_fault_layer(1,[0,1])
        self.assertFalse(any(isinstance(e,tuple) and e[0]=='extend' for e in events))
        self.assertTrue(all(e.pins == 1 for e in (*cpu.entries.values(), *gpu.entries.values())))


class NativeFaultPollConfigurationTests(unittest.TestCase):
    def make_decoder(self, cpu, gpu, *, enabled=None, function_present=True):
        decoder, model, events = setup_decoder()
        decoder.pipeline.epoch.cpu_keys = set(cpu)
        decoder.pipeline.epoch.gpu_keys = set(gpu)
        if enabled is not None:
            model.native_fault_poll = enabled
        status = ctypes.CFUNCTYPE(ctypes.c_int,ctypes.c_void_p)(lambda _:0)
        decoder.pipeline.dll = SimpleNamespace(**({'gpt_native_fault_status':status} if function_present else {}))
        setter = lambda ctx,address: events.append(('set-poll',ctx,address)) or 0
        decoder.dll.gpt_decoder_set_fault_poll = setter
        return decoder, events, status

    def test_full_cpu_geometry_disables_poll_without_reading_function_pointer(self):
        keys = {(l,e) for l in range(3) for e in range(4)}
        decoder, events, _ = self.make_decoder(keys,set(),function_present=False)
        decoder._configure_fault_poll()
        self.assertEqual(events,[('set-poll',1,0)])

    def test_full_mixed_geometry_uses_union_and_disables_poll(self):
        keys = {(l,e) for l in range(3) for e in range(4)}
        gpu = {(0,1),(2,3)}
        decoder, events, _ = self.make_decoder(keys-gpu,gpu,function_present=False)
        decoder._configure_fault_poll()
        self.assertEqual(events,[('set-poll',1,0)])

    def test_incomplete_geometry_publishes_live_atomic_status_function_pointer(self):
        keys = {(l,e) for l in range(3) for e in range(4)}-{(2,3)}
        # Sum of tier counts is 12 but the union is only 11. A duplicated key
        # must not conceal a truly missing encoded expert.
        decoder, events, status = self.make_decoder(keys,{(0,1)})
        decoder._configure_fault_poll()
        address = ctypes.cast(status,ctypes.c_void_p).value
        self.assertIsInstance(address,int)
        self.assertGreater(address,0)
        self.assertEqual(events,[('set-poll',1,address)])

    def test_explicitly_disabled_poll_is_zero_for_incomplete_epoch(self):
        decoder, events, _ = self.make_decoder({(0,0)},{(0,1)},enabled=False,function_present=False)
        decoder._configure_fault_poll()
        self.assertEqual(events,[('set-poll',1,0)])

    def test_native_setter_error_is_not_silently_ignored(self):
        decoder, _, _ = self.make_decoder({(0,0)},{(0,1)})
        decoder.dll.gpt_decoder_set_fault_poll = lambda ctx,address:-1
        with self.assertRaisesRegex(RuntimeError,'gpt_decoder_set_fault_poll'):
            decoder._configure_fault_poll()


if __name__ == '__main__':
    unittest.main()
