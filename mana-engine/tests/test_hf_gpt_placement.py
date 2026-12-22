"""CPU-only causal admission tests; no model, Torch or CUDA needed."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest

from mana_engine.core.cache import TierCache
from mana_engine.backends.gpt_oss.hf_gpt_placement import GptGpuPlacement, GpuPlacementError


def trace(*ids):
    return tuple((expert,) for expert in ids)


class FakeStore:
    def __init__(self, resident, host_keys, slots=2, fail_key=None):
        self.gpu_raw = TierCache(slots*10, lambda key: key)
        self.host_raw = TierCache(10000, lambda key: key)
        self.gpu = SimpleNamespace(slots=slots, cache=SimpleNamespace(cache=self.gpu_raw))
        self.host = SimpleNamespace(cache=SimpleNamespace(cache=self.host_raw))
        self.index = SimpleNamespace(groups={key: {'payload': SimpleNamespace(nbytes=10)}
                                             for key in host_keys | resident})
        for raw, keys in ((self.gpu_raw, resident), (self.host_raw, host_keys | resident)):
            for key in keys:
                entry = raw.reserve(key, 10)
                raw.publish(entry, {'key': key})
        self.uploader = SimpleNamespace(flush=lambda: None)
        self._hybrid = None
        self.upload_bytes = 0
        self.fail_key = fail_key
        self.sources_were_pinned = []

    def reap(self, force=False):
        pass

    @contextmanager
    def expert(self, layer, expert):
        key = layer, expert
        self.sources_were_pinned.append(self.host_raw.entries[key].pins > 0)
        entry = self.gpu_raw.reserve(key, 10, pin=True)
        if entry is None:
            raise MemoryError('no free bounded slot')
        try:
            if key == self.fail_key:
                raise OSError('injected copy failure')
            self.gpu_raw.publish(entry, {'key': key})
            self.upload_bytes += 10
            yield entry.value
        except BaseException:
            self.gpu_raw.release(entry)
            self.gpu_raw.abort(entry)
            raise
        else:
            self.gpu_raw.release(entry)


class GptGpuPlacementTests(unittest.TestCase):
    def controller(self, layers=2, experts=4, **kwargs):
        options = dict(min_observed_tokens=2, min_uses=2, cpu_seconds_per_expert=.01,
                       gpu_seconds_per_expert=.001, copy_bytes_per_second=1e6,
                       copy_fixed_seconds=0., confidence_discount=.5)
        options.update(kwargs)
        return GptGpuPlacement(layers, experts, 1, 10, **options)

    def warm(self, controller, count=4):
        controller.observe_successful([trace(*([0]*controller.layers))]*count)

    def test_cold_history_falls_back_without_copy(self):
        controller = self.controller()
        resident = {(0, 3), (1, 3)}
        before = controller.plan(resident, {(0, 0), (1, 0)}, 2, 20)
        self.assertEqual(before.reason, 'insufficient_decode_history')
        self.assertFalse(before.admissions)
        controller.observe_successful([trace(0, 0)])
        self.assertFalse(controller.plan(resident, {(0, 0), (1, 0)}, 2, 20).admissions)

    def test_causal_history_improves_unseen_holdout_routes(self):
        controller = self.controller(layers=3, experts=6)
        training = [trace(0, 1, 2)]*8
        controller.observe_successful(training)
        resident = {(0, 5), (1, 5), (2, 5)}
        plan = controller.plan(resident, {(0, 0), (1, 1), (2, 2)} | resident, 3, 24)
        chosen = (resident-set(plan.evictions))|{a.key for a in plan.admissions}
        # Holdout is created only after the plan, and contains a novel outlier.
        holdout = [trace(0, 1, 2)]*20+[trace(3, 3, 3)]*4
        def hit_count(keys):
            return sum((layer, expert) in keys for routes in holdout
                       for layer, ids in enumerate(routes) for expert in ids)
        self.assertEqual(hit_count(resident), 0)
        self.assertEqual(hit_count(chosen), 60)
        self.assertEqual(controller.total_observed_tokens, 8)
        self.assertGreater(plan.estimated_net_seconds, 0)

    def test_tail_and_expensive_migration_are_rejected(self):
        controller = self.controller(copy_bytes_per_second=100, migration_margin=1.5)
        self.warm(controller)
        resident = {(0, 3), (1, 3)}
        sources = {(0, 0), (1, 0)}
        self.assertFalse(controller.plan(resident, sources | resident, 2, 1).admissions)
        self.assertTrue(controller.plan(resident, sources | resident, 2, 100).admissions)
        self.assertEqual(controller.plan(resident, sources | resident, 2, 0).reason, 'no_remaining_tokens')

    def test_incoming_must_pay_for_displaced_hot_resident(self):
        controller = self.controller(layers=1)
        controller.observe_successful([trace(0)]*6+[trace(1)]*2)
        plan = controller.plan({(0, 0)}, {(0, 0), (0, 1)}, 1, 100)
        self.assertFalse(plan.admissions)

    def test_copy_budget_and_free_slot_are_hard_bounds(self):
        controller = self.controller()
        self.warm(controller)
        plan = controller.plan({(0, 3)}, {(0, 0), (1, 0)}, 2, 20, copy_budget_bytes=10)
        self.assertEqual(plan.copy_bytes, 10)
        self.assertEqual(len(plan.admissions), 1)
        self.assertIsNone(plan.admissions[0].victim)
        self.assertFalse(controller.plan(set(), {(0, 0)}, 2, 20, copy_budget_bytes=9).admissions)

    def test_unseen_and_ram_missing_experts_are_not_loaded(self):
        controller = self.controller()
        self.warm(controller)
        plan = controller.plan({(0, 3), (1, 3)}, {(0, 0), (0, 3), (1, 3)}, 2, 20)
        self.assertEqual([a.key for a in plan.admissions], [(0, 0)])

    def test_trace_validation_is_atomic(self):
        controller = self.controller()
        with self.assertRaises(ValueError):
            controller.observe_successful([trace(0, 0), ((0,), (4,))])
        self.assertEqual(controller.total_observed_tokens, 0)
        self.assertFalse(controller.counts)
        with self.assertRaises(ValueError):
            controller.observe_successful([((True,), (0,))])

    def test_recent_window_expires_old_routes(self):
        controller = self.controller(window_tokens=4)
        controller.observe_successful([trace(0, 0)]*4)
        controller.observe_successful([trace(1, 1)]*4)
        self.assertNotIn((0, 0), controller.counts)
        self.assertEqual(controller.counts[(0, 1)], 4)
        plan = controller.plan({(0, 0), (1, 0)}, {(0, 1), (1, 1), (0, 0), (1, 0)}, 2, 20)
        self.assertEqual({a.key for a in plan.admissions}, {(0, 1), (1, 1)})

    def test_large_ready_bank_does_not_score_unseen_or_subthreshold_sources(self):
        controller = self.controller(layers=2, experts=128)
        controller.observe_successful([trace(0, 1)]*8+[trace(2, 3)])
        resident = {(0, 127), (1, 127)}
        ready = {(layer, expert) for layer in range(2) for expert in range(128)}
        visited, original = [], controller._future_uses
        def measured(key, horizon):
            visited.append(key)
            return original(key, horizon)
        controller._future_uses = measured
        plan = controller.plan(resident, ready, 2, 24)
        self.assertEqual(set(visited), {(0, 0), (1, 1)})
        self.assertEqual([a.key for a in plan.admissions], [(0, 0), (1, 1)])
        self.assertEqual(plan.evictions, ((0, 127), (1, 127)))

    def test_apply_only_evicts_named_slots_and_releases_all_pins(self):
        controller = self.controller()
        self.warm(controller)
        resident, sources = {(0, 3), (1, 3)}, {(0, 0), (1, 0)}
        store = FakeStore(resident, sources)
        plan = controller.plan(resident, sources | resident, 2, 20, copy_budget_bytes=10)
        result = controller.apply(store, plan)
        self.assertEqual(result.copy_bytes, 10)
        self.assertEqual(set(store.gpu_raw.entries), (resident-set(result.evicted))|set(result.admitted))
        self.assertEqual(len(store.gpu_raw.entries), 2)
        self.assertTrue(all(store.sources_were_pinned))
        self.assertTrue(all(e.pins == 0 for raw in (store.gpu_raw, store.host_raw) for e in raw.entries.values()))
        self.assertLessEqual(store.gpu_raw.peak, store.gpu_raw.budget)

    def test_apply_rejects_live_epoch_without_mutation(self):
        controller = self.controller()
        self.warm(controller)
        resident, sources = {(0, 3), (1, 3)}, {(0, 0), (1, 0)}
        store = FakeStore(resident, sources)
        plan = controller.plan(resident, sources | resident, 2, 20)
        lease = store.gpu_raw.acquire((0, 3))
        with self.assertRaises(RuntimeError):
            controller.apply(store, plan)
        self.assertEqual(set(store.gpu_raw.entries), resident)
        store.gpu_raw.release(lease)

    def test_apply_rejects_stale_set_or_missing_source_before_eviction(self):
        controller = self.controller()
        self.warm(controller)
        resident, sources = {(0, 3), (1, 3)}, {(0, 0), (1, 0)}
        plan = controller.plan(resident, sources | resident, 2, 20)
        store = FakeStore(resident, sources)
        store.host_raw.abort(store.host_raw.entries[(0, 0)])
        with self.assertRaises(ValueError):
            controller.apply(store, plan)
        self.assertEqual(set(store.gpu_raw.entries), resident)
        store = FakeStore({(0, 2), (1, 3)}, sources)
        with self.assertRaises(ValueError):
            controller.apply(store, plan)

    def test_copy_failure_keeps_cpu_sources_and_prior_success_valid(self):
        controller = self.controller()
        self.warm(controller)
        resident, sources = {(0, 3), (1, 3)}, {(0, 0), (1, 0)}
        plan = controller.plan(resident, sources | resident, 2, 20)
        store = FakeStore(resident, sources, fail_key=plan.admissions[1].key)
        with self.assertRaises(GpuPlacementError) as caught:
            controller.apply(store, plan)
        self.assertEqual(caught.exception.result.admitted, (plan.admissions[0].key,))
        self.assertEqual(set(store.host_raw.entries), sources | resident)
        self.assertTrue(all(e.pins == 0 for raw in (store.gpu_raw, store.host_raw) for e in raw.entries.values()))
        self.assertLessEqual(store.gpu_raw.bytes, store.gpu_raw.budget)

    def test_gpu_only_victim_is_not_displaced_without_ssd_cost_model(self):
        controller = self.controller(layers=1)
        controller.observe_successful([trace(0)]*4)
        plan = controller.plan({(0, 3)}, {(0, 0)}, 1, 100)
        self.assertFalse(plan.admissions)

    def test_host_only_epoch_pins_also_prevent_apply(self):
        controller = self.controller()
        self.warm(controller)
        sources = {(0, 0), (1, 0)}
        store = FakeStore(set(), sources)
        plan = controller.plan(set(), sources, 2, 20)
        lease = store.host_raw.acquire((0, 0))
        with self.assertRaises(RuntimeError):
            controller.apply(store, plan)
        self.assertFalse(store.gpu_raw.entries)
        store.host_raw.release(lease)

    def test_encoded_size_mismatch_fails_before_eviction(self):
        controller = self.controller()
        self.warm(controller)
        resident, sources = {(0, 3), (1, 3)}, {(0, 0), (1, 0)}
        store = FakeStore(resident, sources)
        plan = controller.plan(resident, sources | resident, 2, 20)
        store.index.groups[(0, 0)]['payload'].nbytes = 100
        with self.assertRaises(ValueError):
            controller.apply(store, plan)
        self.assertEqual(set(store.gpu_raw.entries), resident)
        self.assertEqual(store.upload_bytes, 0)


if __name__ == '__main__':
    unittest.main()
