"""CPU equivalence of fixed-resident native ledger batches and token commits."""
from collections import Counter, deque
from copy import deepcopy
import unittest

from mana_engine.core.gpu_cache import ReuseRetention
from mana_engine.backends.gpt_oss.hf_gpt_native import ResidentEpoch
from mana_engine.core.weight_runtime import BoundedCache
from tests.test_hf_gpt_native import ProjectionBackend, resident_store


def fixture():
    store, events = resident_store(adaptive=True)
    store.index.text_config['num_local_experts'] = 6
    store.index.groups.update({(layer, expert): {} for layer in range(2) for expert in (4, 5)})
    for arena in (store.host, store.gpu):
        arena.policy = 'retained'
        cache = arena.cache
        keys = list(cache.entries)
        cache.capacity = cache.cache.budget = cache.used
        cache.max_entry_bytes = 8
        cache.recent = deque(Counter({keys[i % len(keys)]: i % 3+1}) for i in range(7))
        cache.recent[0][(0, 4)] = 3  # Historical candidate currently evicted.
        cache.step_counts = Counter({keys[0]: 2})  # Pending earlier demands.
        cache.history = dict.fromkeys([*keys, (0, 4)], 0)
        for counts in [*cache.recent, cache.step_counts]:
            for key, count in counts.items():
                cache.history[key] += count
        cache.sizes.update({key: 8 for key in cache.history})
        cache.last = {key: i+1 for i, key in enumerate(cache.history)}
        cache.clock = len(cache.last)
        cache.fill_resident = True
        cache._retention_dirty = True
        cache.flush_retention()
        arena.retain = cache.freeze_retention
    return store, ResidentEpoch(store, ProjectionBackend()), events


def traces(count=19):
    choices = ([[0, 1], [0, 2]], [[2, 0], [2, 1]], [[1, 3], [1, 0]])
    return [deepcopy(choices[i % len(choices)]) for i in range(count)]


def retain(store):
    store.host.retain()
    store.gpu.retain()


def metadata(cache):
    return deepcopy(dict(history=cache.history, recent=list(cache.recent),
        step_counts=cache.step_counts, clock=cache.clock, last=cache.last,
        sizes=cache.sizes, max_entry_bytes=cache.max_entry_bytes, hits=cache.hits,
        misses=cache.misses, retained=cache.retained, protected=cache.protected,
        generation=cache.cache.generation, used={key: e.used for key, e in cache.entries.items()},
        heap=cache.cache.heap))


def cpu_steps(epoch, rows):
    return [[epoch._entries['cpu'][(layer, expert)][0]
             for layer, ids in enumerate(row) for expert in ids
             if (layer, expert) not in epoch.gpu_keys] for row in rows]


class FixedResidentBatchTests(unittest.TestCase):
    def test_long_window_final_metadata_and_future_evictions_match_tokenwise(self):
        left, a, _ = fixture()
        right, b, events = fixture()
        rows = traces()
        try:
            for row in rows:
                a.record_success(row)
                retain(left)
            self.assertTrue(b.record_retained_batch(rows))
            self.assertIn(('reap', False), events)
            for x, y in ((left.host.cache, right.host.cache), (left.gpu.cache, right.gpu.cache)):
                self.assertEqual(metadata(x), metadata(y))
                self.assertEqual(len(y.recent), 7)
                self.assertFalse(y._retention_dirty)
        finally:
            a.close()
            b.close()
        for x, y in ((left.host.cache, right.host.cache), (left.gpu.cache, right.gpu.cache)):
            for key in ((1, 4), (1, 5), (0, 5), (0, 4), (2, 0), (2, 1)):
                victims = []
                for cache in (x, y):
                    before = set(cache.entries)
                    lease = cache.acquire(key, 8, lambda: {'key': key})
                    lease.close()
                    victims.append(before-set(cache.entries))
                    cache.freeze_retention()
                self.assertEqual(victims[0], victims[1])
                self.assertEqual(metadata(x), metadata(y))

    def test_empty_tier_steps_still_advance_the_exact_history_window(self):
        left, a, _ = fixture()
        right, b, _ = fixture()
        # These are all CPU experts; GPU must age through every empty step.
        rows = [[[0, 2], [0, 3]] for _ in range(11)]
        try:
            for row in rows:
                a.record_success(row)
                retain(left)
            b.record_retained_batch(rows)
            self.assertEqual(metadata(left.gpu.cache), metadata(right.gpu.cache))
            self.assertTrue(all(not counts for counts in right.gpu.cache.recent))
        finally:
            a.close()
            b.close()

    def test_batch_rebuilds_each_tier_once_not_once_per_token(self):
        store, epoch, _ = fixture()
        calls = Counter()
        saved = []
        try:
            for name, arena in (('cpu', store.host), ('gpu', store.gpu)):
                original = arena.cache.cache.rebuild
                saved.append((arena.cache.cache, original))
                def rebuild(name=name, original=original):
                    calls[name] += 1
                    original()
                arena.cache.cache.rebuild = rebuild
            epoch.record_retained_batch(traces(31))
            self.assertEqual(calls, {'cpu': 1, 'gpu': 1})
        finally:
            for raw, original in saved:
                raw.rebuild = original
            epoch.close()

    def test_partial_prefix_and_epoch_release_materialize_before_demand_load(self):
        left, a, _ = fixture()
        right, b, _ = fixture()
        rows, partial = traces(9), [[3, 1], [2, 0]]
        try:
            a.record_successes(rows, after_token=lambda: retain(left))
            b.record_retained_batch(rows)
            for epoch in (a, b):
                epoch.record_partial_success(partial, 0, 1)
            for x, y in ((left.host.cache, right.host.cache), (left.gpu.cache, right.gpu.cache)):
                self.assertEqual(metadata(x), metadata(y))
        finally:
            a.close()
            b.close()
        removed = []
        for store in (left, right):
            cache = store.host.cache
            before = set(cache.entries)
            lease = cache.acquire((1, 4), 8, lambda: {'key': (1, 4)})
            lease.close()
            removed.append(before-set(cache.entries))
        self.assertEqual(removed[0], removed[1])
        self.assertEqual(metadata(left.host.cache), metadata(right.host.cache))

    def test_exception_finally_materializes_completed_metadata_prefix(self):
        left, a, _ = fixture()
        right, b, _ = fixture()
        rows = traces(8)
        cache = right.host.cache
        original = cache._advance_retention_window
        calls = 0
        def advance():
            nonlocal calls
            original()
            calls += 1
            if calls == 3:
                raise RuntimeError('injected after completed history step')
        try:
            a.record_successes(rows[:3], after_token=lambda: retain(left))
            cache._advance_retention_window = advance
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                cache.record_fixed_resident_steps(cpu_steps(b, rows))
            self.assertFalse(cache._retention_dirty)
            self.assertFalse(cache._fixed_resident_batch)
            self.assertEqual(metadata(left.host.cache), metadata(cache))
        finally:
            cache._advance_retention_window = original
            a.close()
            b.close()

    def test_failed_materialization_keeps_leases_until_flush_retry_without_replay(self):
        store, epoch, _ = fixture()
        cache = store.host.cache
        original = cache.cache.rebuild
        def fail():
            raise RuntimeError('injected heap finalization failure')
        cache.cache.rebuild = fail
        try:
            with self.assertRaisesRegex(RuntimeError, 'finalization'):
                cache.record_fixed_resident_steps(cpu_steps(epoch, traces(3)))
            history = dict(cache.history)
            pins = [entry.pins for entry in cache.entries.values()]
            self.assertTrue(cache._retention_dirty)
            with self.assertRaisesRegex(RuntimeError, 'finalization'):
                epoch.close()
            self.assertEqual(pins, [entry.pins for entry in cache.entries.values()])
            with self.assertRaisesRegex(RuntimeError, 'finalization'):
                cache.acquire((0, 0), 8, lambda: None)
            self.assertEqual(cache.history, history)
            cache.cache.rebuild = original
            epoch.close()
            self.assertFalse(cache._retention_dirty)
            self.assertEqual(cache.history, history)
            self.assertTrue(all(not entry.pins for entry in cache.entries.values()))
        finally:
            cache.cache.rebuild = original
            epoch.close()

    def test_wrong_policy_unleased_slots_and_stale_entries_fail_before_mutation(self):
        store, epoch, _ = fixture()
        cache = store.host.cache
        try:
            before = metadata(cache)
            store.host.policy = 'reuse'
            self.assertFalse(epoch.record_retained_batch(traces(1)))
            self.assertEqual(metadata(cache), before)
            store.host.policy = 'retained'
            stale = deepcopy(next(iter(cache.entries.values())))
            with self.assertRaisesRegex(ValueError, 'stale'):
                cache.record_fixed_resident_steps([[stale]])
            self.assertEqual(metadata(cache), before)
        finally:
            epoch.close()
        with self.assertRaisesRegex(RuntimeError, 'leased'):
            cache.record_fixed_resident_steps([])
        subclass = ReuseRetention(None, 'ram', 64, 'reuse', adaptive=True, external_capacity=True)
        with self.assertRaises(ValueError):
            BoundedCache.record_fixed_resident_steps(subclass,[])

    def test_general_acquire_is_forbidden_inside_restricted_operation(self):
        store, epoch, _ = fixture()
        cache = store.host.cache
        original = cache._advance_retention_window
        def advance():
            with self.assertRaisesRegex(RuntimeError, 'cannot acquire'):
                cache.acquire((0, 0), 8, lambda: None)
            original()
        try:
            cache._advance_retention_window = advance
            cache.record_fixed_resident_steps(cpu_steps(epoch, traces(2)))
        finally:
            cache._advance_retention_window = original
            epoch.close()


if __name__ == '__main__':
    unittest.main()
