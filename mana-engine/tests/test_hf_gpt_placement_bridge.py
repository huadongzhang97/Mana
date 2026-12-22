"""Request-boundary placement/native decoder coordination without CUDA."""
import ctypes
import threading
from types import SimpleNamespace
import unittest

from mana_engine.backends.gpt_oss.hf_gpt_decoder import GptDecoderReport, GptNativeDecoder
from mana_engine.backends.gpt_oss.hf_gpt_placement import GpuPlacementError, GpuPlacementResult
from tests.test_hf_gpt_decoder import Epoch, Tensor, fill_report, fill_routes, setup_decoder


class RecordingController:
    def __init__(self, events, admissions=()):
        self.events = events
        self.observed = []
        self.plans = []
        self.selected = SimpleNamespace(admissions=admissions, estimated_net_seconds=.125)
        self.result = GpuPlacementResult(((0, 0),), ((0, 1),), 10, .01)
        self.error = None

    def plan(self, *args):
        self.events.append('plan')
        self.plans.append(args)
        return self.selected

    def apply(self, store, plan):
        self.events.append('apply')
        if self.error is not None:
            raise self.error
        return self.result

    def observe_successful(self, traces):
        self.observed.extend(traces)


def setup_placement():
    decoder, model, events = setup_decoder()
    model.gpu_placement = 'history'
    model.gpu_placement_copy_mib = 7
    model.release_native_epoch = lambda: events.append('release')
    groups = {(layer, expert): {'data': SimpleNamespace(nbytes=10)}
              for layer in range(3) for expert in range(4)}
    model.store.index = SimpleNamespace(groups=groups)
    model.store.gpu.slots = 2
    for arena, keys in ((model.store.gpu, {(0, 1)}),
                        (model.store.host, {(0, 0), (0, 1)})):
        entries = {key: SimpleNamespace(ready=True) for key in keys}
        arena.cache = SimpleNamespace(cache=SimpleNamespace(entries=entries, lock=threading.RLock()))
    return decoder, model, events


class GptPlacementBridgeTests(unittest.TestCase):
    def test_fixed_mode_preserves_epoch_without_inspecting_store(self):
        decoder, model, events = setup_decoder()
        model.gpu_placement = 'fixed'
        decoder.plan_generation(64)
        self.assertEqual(events, [])
        self.assertIsNone(decoder._placement)
        self.assertEqual(decoder.stats()['decoder_placement_plans'], 0)

    def test_actual_empty_history_does_not_release_or_copy(self):
        decoder, model, events = setup_placement()
        decoder.plan_generation(64)
        self.assertIsNotNone(decoder._placement)
        self.assertEqual(decoder._placement.total_observed_tokens, 0)
        self.assertNotIn('release', events)
        self.assertEqual(decoder.stats()['decoder_placement_plans'], 1)

    def test_actual_remaining_budget_and_ready_snapshot_are_used(self):
        decoder, model, events = setup_placement()
        controller = RecordingController(events)
        decoder._placement = controller
        model.store.gpu.cache.cache.entries[(1, 1)] = SimpleNamespace(ready=False)
        model.store.host.cache.cache.entries[(2, 2)] = SimpleNamespace(ready=False)
        decoder.plan_generation(12)
        resident, ready, slots, remaining, cap = controller.plans[0]
        self.assertEqual(resident, {(0, 1)})
        self.assertEqual(ready, {(0, 0), (0, 1)})
        self.assertEqual((slots, remaining, cap), (2, 11, 7*2**20))
        self.assertEqual(events, ['plan'])
        decoder.plan_generation(1)
        self.assertEqual(controller.plans[-1][3], 0)

    def test_admission_releases_epoch_before_upload_and_accounts_real_cost(self):
        decoder, model, events = setup_placement()
        controller = RecordingController(events, admissions=(object(),))
        decoder._placement = controller
        decoder.plan_generation(64)
        self.assertEqual(events, ['plan', 'release', 'apply'])
        stats = decoder.stats()
        self.assertEqual(stats['decoder_placement_admissions'], 1)
        self.assertEqual(stats['decoder_placement_evictions'], 1)
        self.assertEqual(stats['decoder_placement_copy_bytes'], 10)
        self.assertEqual(stats['decoder_placement_seconds'], .01)
        self.assertEqual(stats['decoder_placement_estimated_net_seconds'], .125)

    def test_invalid_budget_and_mode_fail_before_release(self):
        for maximum in (0, -1, True, 1.5):
            decoder, _, events = setup_placement()
            with self.subTest(maximum=maximum), self.assertRaises(ValueError):
                decoder.plan_generation(maximum)
            self.assertEqual(events, [])
        decoder, model, events = setup_placement()
        model.gpu_placement_copy_mib = -1
        with self.assertRaises(ValueError):
            decoder.plan_generation(64)
        self.assertEqual(events, [])
        model.gpu_placement = 'oracle'
        with self.assertRaises(ValueError):
            decoder.plan_generation(64)

    def test_failed_dma_keeps_ownership_and_blocks_all_model_reuse(self):
        decoder, model, events = setup_placement()
        controller = RecordingController(events, admissions=(object(),))
        owner = object()
        error = GpuPlacementError('uncertain DMA', GpuPlacementResult((), (), 0, .1),
                                  held_pins=(owner,))
        controller.error = error
        decoder._placement = controller
        with self.assertRaises(GpuPlacementError) as caught:
            decoder.plan_generation(64)
        self.assertIs(caught.exception, error)
        self.assertIs(decoder._placement_failure, error)
        self.assertEqual(decoder._placement_failure.held_pins, (owner,))
        self.assertEqual(decoder.stats()['decoder_placement_admissions'], 0)
        for mode in ('history', 'fixed'):
            model.gpu_placement = mode
            with self.subTest(mode=mode):
                with self.assertRaises(RuntimeError):
                    decoder.plan_generation(64)
                with self.assertRaises(RuntimeError):
                    decoder.forward(8)
                with self.assertRaises(RuntimeError):
                    decoder.generate_from_logits(Tensor(), 2)

    def test_successful_full_batch_observes_every_consumed_token_once(self):
        decoder, model, events = setup_placement()
        controller = RecordingController(events)
        decoder._placement = controller
        raw = (ctypes.c_int64*12)()
        fill_routes(raw, 2)
        report = GptDecoderReport()
        fill_report(ctypes.byref(report), 5, 2, emitted=3)
        decoder._account(report, raw, 5, retain=True)
        self.assertEqual(len(controller.observed), 2)
        self.assertEqual(model.position, 7)
        self.assertEqual(events.count('host-retain'), 2)

    def test_ssd_partial_retries_observe_only_final_completed_token(self):
        decoder, model, events = setup_placement()
        controller = RecordingController(events)
        decoder._placement = controller
        decoder.pipeline.epoch.allowed = {0}
        faults = [1, 2]
        def get_routes(ctx, routes, layer_ptr):
            fill_routes(routes)
            ctypes.cast(layer_ptr, ctypes.POINTER(ctypes.c_int32)).contents.value = faults[0]
            return 0
        def load(layer, ids):
            decoder.pipeline.epoch = Epoch(events, {layer})
            return {(layer, 1)}
        def resume(ctx, output, routes, stream, report):
            layer = faults.pop(0)
            fill_routes(routes)
            fill_report(report, model.position, int(layer == 2),
                        status=1 if layer == 1 else 0, fault_layer=2)
            return 0
        decoder.dll.gpt_decoder_get_fault_routes = get_routes
        decoder.dll.gpt_decoder_resume = resume
        decoder._load_fault_layer = load
        report = GptDecoderReport(status=1, fault_layer=1, fault_input=8, position=5)
        decoder._resolve_fault(report, retain=True)
        self.assertEqual(len(controller.observed), 1)
        self.assertEqual(len(controller.observed[0]), 3)
        self.assertEqual(model.position, 6)
        self.assertEqual(events.count('host-retain'), 1)

    def test_no_completed_token_does_not_create_history(self):
        decoder, _, events = setup_placement()
        controller = RecordingController(events)
        decoder._placement = controller
        raw = (ctypes.c_int64*6)()
        report = GptDecoderReport(position=5, completed=0, emitted=1)
        decoder._account(report, raw, 5)
        self.assertFalse(controller.observed)

    def test_close_drains_all_placement_consumers_before_releasing_pins(self):
        decoder, model, events = setup_placement()
        decoder.dll.gpt_decoder_destroy = lambda ctx: events.append('destroy') or 0
        decoder.store.reap = lambda force=False: events.append(('reap', force))
        decoder.store.uploader = SimpleNamespace(flush=lambda: events.append('flush'))
        decoder.store._hybrid = SimpleNamespace(_wait_output_dma=lambda: events.append('dma'))
        raw = SimpleNamespace(release=lambda entry: events.append(('release-pin', entry)))
        error = GpuPlacementError('uncertain DMA', GpuPlacementResult((), (), 0, 0.),
                                  held_pins=((raw, 'a'), (raw, 'b')))
        decoder._placement_failure = error
        decoder.graphs = SimpleNamespace(close=lambda: events.append('graph-close'))
        decoder._owners = [object()]
        decoder.close()
        self.assertEqual(events, ['destroy', ('reap', True), 'flush', 'dma',
                                  ('release-pin', 'a'), ('release-pin', 'b'), 'graph-close'])
        self.assertEqual(error.held_pins, ())
        self.assertIsNone(decoder._placement_failure)
        self.assertTrue(decoder.closed)
        self.assertFalse(decoder._owners)

    def test_close_failed_dma_drain_retains_owners_for_retry(self):
        for stage in ('reap', 'flush', 'dma'):
            decoder, _, events = setup_placement()
            decoder.dll.gpt_decoder_destroy = lambda ctx: 0
            failures = {stage}
            def drain(name):
                events.append(name)
                if name in failures:
                    raise OSError('injected '+name+' drain failure')
            decoder.store.reap = lambda force=False: drain('reap')
            decoder.store.uploader = SimpleNamespace(flush=lambda: drain('flush'))
            decoder.store._hybrid = SimpleNamespace(_wait_output_dma=lambda: drain('dma'))
            raw = SimpleNamespace(release=lambda entry: events.append(('release-pin', entry)))
            error = GpuPlacementError('uncertain DMA', GpuPlacementResult((), (), 0, 0.),
                                      held_pins=((raw, 'a'),))
            decoder._placement_failure = error
            graph = SimpleNamespace(close=lambda: events.append('graph-close'))
            decoder.graphs = graph
            owner = object()
            decoder._owners = [owner]
            with self.subTest(stage=stage), self.assertRaises(OSError):
                decoder.close()
            self.assertEqual(error.held_pins, ((raw, 'a'),))
            self.assertIs(decoder.graphs, graph)
            self.assertEqual(decoder._owners, [owner])
            self.assertFalse(decoder.closed)
            self.assertNotIn(('release-pin', 'a'), events)
            failures.clear()
            decoder.close()
            self.assertEqual(events.count(('release-pin', 'a')), 1)
            self.assertEqual(error.held_pins, ())
            self.assertTrue(decoder.closed)

    def test_close_partial_release_retry_never_decrements_same_pin_twice(self):
        decoder, _, events = setup_placement()
        decoder.dll.gpt_decoder_destroy = lambda ctx: 0
        decoder.store.reap = lambda force=False: None
        decoder.store.uploader = SimpleNamespace(flush=lambda: None)
        failed = [False]
        def release(entry):
            if entry == 'b' and not failed[0]:
                failed[0] = True
                raise RuntimeError('injected release failure')
            events.append(('release-pin', entry))
        raw = SimpleNamespace(release=release)
        error = GpuPlacementError('uncertain DMA', GpuPlacementResult((), (), 0, 0.),
                                  held_pins=((raw, 'a'), (raw, 'b')))
        decoder._placement_failure = error
        owner = object()
        decoder._owners = [owner]
        with self.assertRaises(RuntimeError):
            decoder.close()
        self.assertEqual(error.held_pins, ((raw, 'b'),))
        self.assertEqual(decoder._owners, [owner])
        self.assertFalse(decoder.closed)
        decoder.close()
        self.assertEqual(events, [('release-pin', 'a'), ('release-pin', 'b')])
        self.assertEqual(error.held_pins, ())


if __name__ == '__main__':
    unittest.main()
