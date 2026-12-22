"""CPU-only online native placement contracts; no DLL, checkpoint or CUDA."""
import ctypes
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mana_engine.backends.gpt_oss import hf_gpt_online as online
from mana_engine.backends.gpt_oss import hf_gpt_gpu_epoch as gpu_epoch
from mana_engine.backends.gpt_oss import hf_gpt_decoder as decoder_module

from mana_engine.backends.gpt_oss.hf_gpt_native import ResidentEpoch
from mana_engine.backends.gpt_oss.hf_gpt_placement import GpuAdmission, GpuPlacementError, GpuPlacementPlan, GpuPlacementResult
from tests.test_hf_gpt_native import ProjectionBackend, resident_store
from tests.test_hf_gpt_decoder import setup_decoder, Tensor, fill_routes, fill_report


class OnlinePolicyTests(unittest.TestCase):
    def controller(self, **kwargs):
        return online.GptOnlinePlacement(1, 3, 1, 8, cpu_critical_fraction=1,
            boundary_seconds=0, copy_bytes_per_second=1e9, copy_fixed_seconds=0, **kwargs)

    def test_prompt_tail_is_transposed_and_malformed_prior_is_cold(self):
        prior = [dict(layer=1, experts=[[1], [2], [3]]), dict(layer=0, experts=[[0], [1], [2]])]
        self.assertEqual(online.prompt_tail_traces(prior, 2, 1, 4, 2), [[[1], [2]], [[2], [3]]])
        for bad in (prior[:1], prior+[prior[0]], [dict(layer=0, experts=[[0]]), prior[0]],
                    [dict(layer=0, experts=[[True]]), dict(layer=1, experts=[[1]])]):
            self.assertEqual(online.prompt_tail_traces(bad, 2, 1, 4), [])

    def test_new_request_cannot_reuse_previous_request_routes(self):
        c = self.controller()
        c.begin_request(128, 16)
        c.observe_successful([[[1]]]*8)
        self.assertEqual(len(c.boundary_plan({(0, 0)}, {(0, 0), (0, 1)}, 1, 100).admissions), 1)
        c.begin_request(128, 16)
        self.assertEqual(c.counts, {})
        self.assertEqual(c.boundary_plan({(0, 0)}, {(0, 0), (0, 1)}, 1, 100).admissions, ())

    def test_tail_anchor_protected_until_fresh_decode_evidence(self):
        c = self.controller()
        c.begin_request(128, 16, [[[0]]]*8)
        c.observe_successful([[[1]]]*7)
        self.assertEqual(c.boundary_plan({(0, 0)}, {(0, 0), (0, 1)}, 1, 100).admissions, ())
        c.observe_successful([[[1]]])
        self.assertEqual(c.successful_decode_tokens, 8)
        c.observe_successful([[[1]]]*16)
        self.assertEqual(c.boundary_plan({(0, 0)}, {(0, 0), (0, 1)}, 1, 100).evictions, ((0, 0),))

    def test_copy_cap_is_cumulative_across_windows_and_zero_horizon_is_cold(self):
        c = self.controller()
        c.begin_request(128, 8)
        c.observe_successful([[[1]]]*8)
        p = c.boundary_plan({(0, 0)}, {(0, 0), (0, 1), (0, 2)}, 1, 100)
        c.commit(GpuPlacementResult(((0, 1),), ((0, 0),), 8, .001), p)
        c.observe_successful([[[2]]]*24)
        self.assertEqual(c.boundary_plan({(0, 1)}, {(0, 0), (0, 1), (0, 2)}, 1, 80).admissions, ())
        self.assertEqual(c.copied_bytes, 8)
        self.assertEqual(c.boundary_plan({(0, 1)}, {(0, 0), (0, 1)}, 1, 0).admissions, ())
        with self.assertRaises(RuntimeError):
            c.commit(GpuPlacementResult((), (), 8, .001), p)

    def test_boundary_fixed_cost_can_reject_an_otherwise_profitable_batch(self):
        c = self.controller()
        c.begin_request(128, 8)
        c.observe_successful([[[1]]]*8)
        c.boundary_seconds = 10
        p = c.boundary_plan({(0, 0)}, {(0, 0), (0, 1)}, 1, 100)
        self.assertEqual(p.reason, 'boundary_not_amortized')
        self.assertEqual(p.copy_bytes, 0)

    def test_online_does_not_extrapolate_recent_routes_over_entire_generation(self):
        c = self.controller()
        c.copy_bandwidth = 100
        c.begin_request(512, 8)
        c.observe_successful([[[1]]]*8)
        resident, ready = {(0, 0)}, {(0, 0), (0, 1)}
        # The generic history policy retains its public long-horizon behavior.
        self.assertTrue(c.plan(resident, ready, 1, 512, 8).admissions)
        p = c.boundary_plan(resident, ready, 1, 512)
        self.assertEqual(p.horizon_tokens, 32)
        self.assertFalse(p.admissions)

    def test_no_op_checks_back_off_and_exhausted_budget_runs_native_remainder(self):
        c = self.controller()
        c.begin_request(512, 8)
        c.observe_successful([[[0]]]*8)
        self.assertEqual(c.next_window_tokens(512, 16), 16)
        for expected in (32, 64, 128, 128):
            c.boundary_plan({(0, 0)}, {(0, 0), (0, 1)}, 1, 400)
            self.assertEqual(c.next_window_tokens(400, 16), expected)
        self.assertEqual(c.next_window_tokens(20, 16), 20)
        c.begin_request(512, 7)
        self.assertEqual(c.next_window_tokens(512, 16), 512)
        for remaining, interval in ((0, 16), (3, 0), (True, 16), (3, True)):
            with self.assertRaises(ValueError):
                c.next_window_tokens(remaining, interval)

    def test_measured_copy_and_boundary_cost_survive_only_as_hardware_costs(self):
        c = self.controller()
        c.begin_request(128, 8)
        c.observe_successful([[[1]]]*8)
        p = c.boundary_plan({(0, 0)}, {(0, 0), (0, 1)}, 1, 100)
        result = GpuPlacementResult(((0, 1),), ((0, 0),), 8, .1)
        c.commit(result, p)
        c.record_boundary_cost(.12, p, result)
        self.assertAlmostEqual(c.copy_bandwidth, 80)
        self.assertAlmostEqual(c.observed_boundary_seconds, .02)
        self.assertEqual(c.boundary_observations, 1)
        self.assertEqual(c.copied_bytes, 8)
        c.begin_request(128, 8)
        self.assertEqual(c.counts, {})
        self.assertEqual(c.copied_bytes, 0)
        self.assertEqual(c.copy_bandwidth, 80)
        self.assertEqual(c.next_window_tokens(128, 16), 16)
        self.assertAlmostEqual(c.observed_boundary_seconds, .02)
        for seconds in (-1, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                c.record_boundary_cost(seconds, p)

    def test_unchanged_rejection_can_skip_score_but_new_routes_reconsider(self):
        c = self.controller()
        c.begin_request(128, 16)
        c.observe_successful([[[0]]]*8)
        resident, ready = {(0, 0)}, {(0, 0), (0, 1)}
        p = c.boundary_plan(resident, ready, 1, 100)
        self.assertFalse(p.admissions)
        self.assertEqual(c.boundary_plan(resident, ready, 1, 80).reason,
                         'unchanged_unprofitable_history')
        c.observe_successful([[[1]]]*32)
        self.assertTrue(c.boundary_plan(resident, ready, 1, 70).admissions)
        with self.assertRaises(ValueError):
            c.boundary_plan(resident, ready, True, 70)

    def test_larger_horizon_reconsiders_rejected_same_history(self):
        c = self.controller()
        c.begin_request(128, 8)
        c.observe_successful([[[1]]]*8)
        c.copy_bandwidth = 20000
        resident, ready = {(0, 0)}, {(0, 0), (0, 1)}
        self.assertFalse(c.boundary_plan(resident, ready, 1, 1).admissions)
        self.assertTrue(c.boundary_plan(resident, ready, 1, 32).admissions)


def migration_fixture():
    store, events = resident_store()
    store.gpu.slots = 2
    store.upload_bytes = 0
    for key in store.index.groups:
        store.index.groups[key] = {'original': SimpleNamespace(nbytes=8)}
    @contextmanager
    def expert(layer, expert):
        key, raw = (layer, expert), store.gpu.cache.cache
        entry = raw.reserve(key, 8, pin=True)
        payload = dict(tier='cuda', key=key, address=131072+raw.generation*512)
        raw.publish(entry, dict(payload=payload))
        store.upload_bytes += 8
        try:
            yield payload
        finally:
            raw.release(entry)
    store.expert = expert
    epoch = ResidentEpoch(store, ProjectionBackend())
    admission = GpuAdmission((0, 0), (0, 1), 8, 50, 0, .001, .01)
    plan = GpuPlacementPlan(frozenset(epoch.gpu_keys), (admission,), 8, 100, 8, .01, 'test')
    native = SimpleNamespace(enabled=True, table_address=123456, cpu_table=bytes(epoch.cpu_table))
    def invalidate():
        events.append('invalidate')
        native.enabled = False
    def publish(clear, nc, slots, rows, ns):
        events.append('publish')
        assert not native.enabled
        assert all(entry.pins > 0 for entry, _, _ in epoch._entries['gpu'].values())
        assert bytes(epoch.cpu_table) == native.cpu_table
        assert (list(clear), nc, list(slots), ns) == ([1], 1, [0], 1)
        native.enabled = True
    return store, epoch, plan, native, events, invalidate, publish


class GpuEpochReplacementTests(unittest.TestCase):
    def test_replacement_retains_all_cpu_owners_and_gpu_survivor(self):
        store, epoch, plan, native, events, invalidate, publish = migration_fixture()
        cpu = dict(epoch._entries['cpu'])
        survivor = epoch._entries['gpu'][(1, 2)]
        cpu_address, gpu_address = ctypes.addressof(epoch.cpu_table), ctypes.addressof(epoch.gpu_table)
        result = gpu_epoch.replace_gpu(epoch, plan, invalidate, publish)
        epoch.validate()
        self.assertEqual(result.copy_bytes, 8)
        self.assertEqual(epoch._entries['cpu'], cpu)
        self.assertEqual(epoch._entries['gpu'][(1, 2)], survivor)
        self.assertEqual((ctypes.addressof(epoch.cpu_table), ctypes.addressof(epoch.gpu_table)), (cpu_address, gpu_address))
        self.assertEqual(epoch.gpu_keys, {(0, 0), (1, 2)})
        self.assertEqual(len(store.gpu.cache.cache.entries), 2)
        self.assertTrue(native.enabled)
        self.assertLess(events.index('invalidate'), events.index('publish'))
        epoch.close()
        self.assertTrue(all(e.pins == 0 for arena in (store.host, store.gpu) for e in arena.cache.entries.values()))

    def test_publication_failure_is_closed_and_retains_new_pins_and_patch_buffers(self):
        store, epoch, plan, native, _, invalidate, _ = migration_fixture()
        old_cpu = dict(epoch._entries['cpu'])
        def fail(*args):
            raise RuntimeError('uncertain descriptor DMA')
        with self.assertRaises(GpuPlacementError):
            gpu_epoch.replace_gpu(epoch, plan, invalidate, fail)
        self.assertFalse(native.enabled)
        self.assertEqual(epoch._entries['cpu'], old_cpu)
        self.assertTrue(epoch._gpu_patch_owners)
        self.assertTrue(all(e.pins > 0 for e, _, _ in epoch._entries['gpu'].values()))
        with self.assertRaisesRegex(RuntimeError, 'failed'):
            epoch.validate()
        # Production pipeline must drain/destroy native before calling close.
        epoch.close()
        self.assertTrue(all(e.pins == 0 for arena in (store.host, store.gpu) for e in arena.cache.entries.values()))

    def test_projection_failure_still_owns_every_new_gpu_address(self):
        store, epoch, plan, native, _, invalidate, publish = migration_fixture()
        def fail(*args):
            raise ValueError('bad projection')
        store.kernels._cached_projection = fail
        with self.assertRaises(GpuPlacementError):
            gpu_epoch.replace_gpu(epoch, plan, invalidate, publish)
        self.assertFalse(native.enabled)
        self.assertIn((0, 0), epoch._entries['gpu'])
        self.assertGreater(epoch._entries['gpu'][(0, 0)][0].pins, 0)
        epoch.close()

    def test_leased_victim_and_invalid_byte_plan_reject_before_invalidation(self):
        for scenario in ('lease', 'bytes'):
            store, epoch, plan, native, events, invalidate, publish = migration_fixture()
            held = None
            if scenario == 'lease':
                held = store.gpu.cache.cache.acquire((0, 1))
            else:
                plan = replace(plan, copy_bytes=9)
            with self.assertRaises(ValueError):
                gpu_epoch.replace_gpu(epoch, plan, invalidate, publish)
            self.assertTrue(native.enabled)
            self.assertNotIn('invalidate', events)
            epoch.validate()
            if held is not None:
                store.gpu.cache.cache.release(held)
            epoch.close()


def window_fixture(online_mode, sequence, *, fault_generate=False, fault_forward=False):
    decoder, model, events = setup_decoder()
    decoder.__class__ = decoder_module.GptNativeDecoder
    model.context = 128
    model.gpu_placement = 'online' if online_mode else 'fixed'
    model.gpu_placement_interval = 8
    seen_routes, kv, calls, boundaries = [], [], [], []
    controller = SimpleNamespace(observe_successful=lambda traces: seen_routes.extend(traces))
    decoder._placement_controller = lambda: controller
    decoder.plan_generation = lambda budget: setattr(decoder, '_online_generation_budget', budget)
    decoder._online_boundary = boundaries.append
    faulted = False
    def generate(ctx, initial, position, maximum, eos, eos_count, final,
                 output, times, routes, stream, callback, user, report):
        nonlocal faulted
        calls.append(('generate', position, maximum))
        offset, emitted, status = position-5, 0, 0
        for ordinal in range(maximum):
            token = sequence[offset+ordinal]
            output[ordinal], times[ordinal] = token, ordinal*1000
            stop = callback(token, ordinal, times[ordinal], user)
            emitted += 1
            if stop:
                status = 4
                break
            if token in list(eos[:eos_count]):
                break
            if fault_generate and not faulted and offset+ordinal == 3 and ordinal+1 < maximum:
                status, faulted = 1, True
                break
        completed = max(0, emitted-1)
        kv.extend(sequence[offset:offset+completed])
        fill_routes(routes, completed)
        fill_report(report, position, completed, emitted, status,
                    fault_layer=1 if status == 1 else -1,
                    fault_input=output[emitted-1] if status == 1 else -1)
        return 0
    def forward(ctx, token, position, final, routes, stream, report):
        nonlocal faulted
        calls.append(('forward', token, position))
        assert token == sequence[position-5]
        if fault_forward and not faulted:
            faulted = True
            fill_report(report, position, 0, status=1, fault_layer=1, fault_input=token)
        else:
            kv.append(token)
            fill_routes(routes)
            fill_report(report, position, 1)
        return 0
    def resolve(report, retain=False):
        kv.append(report.fault_input)
        routes = (ctypes.c_int64*6)()
        fill_routes(routes)
        success = decoder_module.GptDecoderReport()
        fill_report(ctypes.byref(success), model.position, 1)
        decoder._account(success, routes, model.position, retain=retain)
        return decoder.logits
    decoder.dll.gpt_decoder_generate = generate
    decoder.dll.gpt_decoder_forward = forward
    decoder.dll.gpt_decoder_cancel = lambda ctx: 0
    decoder._resolve_fault = resolve
    return decoder, model, events, seen_routes, kv, calls, boundaries


class NativeWindowContracts(unittest.TestCase):
    def test_online_bridge_records_window_cost_and_rejects_stale_prompt_prior(self):
        from tests.test_hf_gpt_placement_bridge import setup_placement
        d, m, _ = setup_placement()
        d.__class__ = decoder_module.GptNativeDecoder
        m.gpu_placement = 'online'
        m.gpu_placement_interval = 8
        m.last_routes = [dict(layer=l, experts=[[0, 1]]*8) for l in range(3)]
        m.last_routes_position = m.position-1
        d.plan_generation(128)
        self.assertEqual(d._placement.prompt_tokens, 0)
        m.last_routes_position = m.position
        d.plan_generation(128)
        self.assertEqual(d._placement.prompt_tokens, 8)
        d._placement.observe_successful([[[0, 2]]*3]*16)
        plans = []
        def replace_gpu(plan):
            plans.append(plan)
            return GpuPlacementResult(tuple(a.key for a in plan.admissions), plan.evictions,
                                      plan.copy_bytes, .001)
        d.pipeline.replace_gpu = replace_gpu
        d._online_boundary(100)
        self.assertEqual(len(plans), 1)
        self.assertEqual(d._placement.copied_bytes, plans[0].copy_bytes)
        window = d.stats()['decoder_placement_windows'][0]
        self.assertEqual((window['remaining_tokens'], window['successful_decode_tokens']), (100, 16))
        self.assertEqual(window['copy_bytes'], plans[0].copy_bytes)
        self.assertEqual(window['status'], 'committed')

    def test_windowed_and_single_call_have_same_outputs_consumed_kv_and_routes(self):
        sequence = list(range(8, 28))
        results = []
        for mode in (False, True):
            d, m, events, traces, kv, calls, boundaries = window_fixture(mode, sequence)
            seen = []
            result = d.generate_from_logits(Tensor(), 20, on_token=seen.append)
            self.assertEqual(seen, sequence)
            self.assertEqual(result['token_ids'], sequence)
            self.assertEqual(result['consumed_ids'], sequence[:-1])
            self.assertEqual(kv, sequence[:-1])
            self.assertEqual(m.position, 24)
            self.assertEqual(len(traces), 19)
            self.assertEqual(events.count('host-retain'), 19)
            self.assertEqual(boundaries, [12, 4] if mode else [])
            self.assertEqual(sum(c[0] == 'forward' for c in calls), 2 if mode else 0)
            results.append((result['token_ids'], result['consumed_ids'], kv, traces))
        self.assertEqual(results[0], results[1])

    def test_eos_at_boundary_never_consumed_or_followed_by_migration(self):
        d, m, _, traces, kv, _, boundaries = window_fixture(True, list(range(8, 28)))
        result = d.generate_from_logits(Tensor(), 20, eos=[15])
        self.assertEqual(result['token_ids'], list(range(8, 16)))
        self.assertEqual(kv, list(range(8, 15)))
        self.assertEqual(len(traces), 7)
        self.assertEqual(boundaries, [])

    def test_cancel_at_boundary_has_no_extra_forward_or_duplicate_delivery(self):
        d, _, _, traces, kv, _, boundaries = window_fixture(True, list(range(8, 28)))
        result = d.generate_from_logits(Tensor(), 20, on_token=lambda token: token == 15)
        self.assertTrue(result['cancelled'])
        self.assertEqual(result['consumed_ids'], list(range(8, 15)))
        self.assertEqual(kv, result['consumed_ids'])
        self.assertEqual(boundaries, [])

    def test_fault_in_generation_or_boundary_forward_retains_once(self):
        for fault in ('generate', 'forward'):
            d, m, events, traces, kv, _, _ = window_fixture(True, list(range(8, 28)),
                fault_generate=fault == 'generate', fault_forward=fault == 'forward')
            result = d.generate_from_logits(Tensor(), 20)
            self.assertEqual(result['token_ids'], list(range(8, 28)))
            self.assertEqual(result['consumed_ids'], list(range(8, 27)))
            self.assertEqual(kv, result['consumed_ids'])
            self.assertEqual((m.position, len(traces), events.count('host-retain')), (24, 19, 19))

    def test_cancel_during_migration_leaves_pending_tail_unconsumed(self):
        d, _, _, traces, kv, calls, _ = window_fixture(True, list(range(8, 28)))
        d._online_boundary = lambda remaining: d.cancel()
        result = d.generate_from_logits(Tensor(), 20)
        self.assertEqual(result['token_ids'], list(range(8, 16)))
        self.assertEqual(kv, list(range(8, 15)))
        self.assertTrue(result['cancelled'])
        self.assertFalse(any(call[0] == 'forward' for call in calls))

    def test_cancel_during_tail_forward_stops_at_next_emission_with_valid_prefix(self):
        d, _, _, traces, kv, _, _ = window_fixture(True, list(range(8, 28)))
        forward = d.dll.gpt_decoder_forward
        def cancel(*args):
            result = forward(*args)
            d.cancel()
            return result
        d.dll.gpt_decoder_forward = cancel
        result = d.generate_from_logits(Tensor(), 20)
        self.assertEqual(result['token_ids'], list(range(8, 17)))
        self.assertEqual(kv, list(range(8, 16)))
        self.assertEqual(result['consumed_ids'], kv)
        self.assertTrue(result['cancelled'])


if __name__ == '__main__':
    unittest.main()

