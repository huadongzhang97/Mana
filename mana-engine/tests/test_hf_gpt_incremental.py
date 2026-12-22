"""CPU-only ownership checks for incremental resident descriptors."""
from types import SimpleNamespace
import unittest
from tests.test_hf_gpt_native import ProjectionBackend, resident_store
from mana_engine.backends.gpt_oss import hf_gpt_native as module


def setup_store(missing=((0, 2), (1, 3))):
    store, events = resident_store()
    raw = store.host.cache.cache
    free = []
    for slot, entry in enumerate(raw.entries.values()):
        entry.value['slot'] = slot
    raw.dispose = lambda value: free.append(value['slot'])
    for key in missing:
        raw.abort(raw.entries[key])
    store.host.free, store.host.stride, store.host.slots = free, 8, 8
    store.reads = []
    store.fail_read = store.fail_projection = None
    def acquire(key):
        def load():
            slot = free.pop()
            try:
                if key == store.fail_read:
                    raise OSError('injected SSD read failure')
                store.reads.append(key)
                return dict(slot=slot, payload=dict(tier='cpu', key=key,
                    address=100000+slot*256, fail=key == store.fail_projection))
            except BaseException:
                free.append(slot)
                raise
        return store.host.cache.acquire(key, 8, load)
    store._acquire_host = acquire
    backend = ProjectionBackend()
    return store, events, module.ResidentEpoch(store, backend)


class IncrementalEpochStagedTests(unittest.TestCase):
    def assert_unpinned(self, store):
        self.assertTrue(all(e.pins == 0 for arena in (store.host, store.gpu)
                            for e in arena.cache.cache.entries.values()))

    def test_only_new_descriptors_built_and_old_identity_pins_unchanged(self):
        store, events, epoch = setup_store()
        old = {tier: dict(entries) for tier, entries in epoch._entries.items()}
        old_gpu_table = list(epoch.gpu_table)
        events.clear()
        published = []
        def publish(slots, rows, count):
            published.append((list(slots), list(rows), count))
            for key in ((0, 2), (1, 3)):
                self.assertGreaterEqual(store.host.cache.entries[key].pins, 2)
        try:
            self.assertTrue(epoch.extend_host([(0, 2), (1, 3)], publish))
            epoch.validate()
            self.assertEqual(store.reads, [(0, 2), (1, 3)])
            self.assertEqual([e for e in events if isinstance(e, tuple) and e[0] == 'view'],
                             [('view', 'cpu', (0, 2)), ('view', 'cpu', (1, 3))])
            self.assertEqual(published[0][0], [2, 7])
            self.assertEqual(published[0][2], 2)
            self.assertEqual(list(epoch.gpu_table), old_gpu_table)
            for tier, entries in old.items():
                for key, (entry, generation, value) in entries.items():
                    self.assertIs(epoch._entries[tier][key][0], entry)
                    self.assertIs(epoch._entries[tier][key][2], value)
                    self.assertEqual(entry.generation, generation)
                    self.assertEqual(entry.pins, 1)
            self.assertEqual(len(epoch._pins), 10)
            self.assertTrue(all(e.pins == 1 for e in store.host.cache.entries.values()))
        finally:
            epoch.close()
        self.assert_unpinned(store)

    def test_full_host_arena_falls_back_without_load_or_publication(self):
        store, _, epoch = setup_store(missing=((0, 2),))
        # Simulate an arena with no unreserved slots: metadata still validates,
        # but the free-slot precondition is insufficient for this operation.
        store.host.free.clear()
        try:
            before = dict(epoch._versions)
            self.assertFalse(epoch.extend_host([(0, 2)], lambda *a: self.fail('published')))
            self.assertEqual(store.reads, [])
            self.assertEqual(epoch._versions, before)
            epoch.validate()
        finally:
            epoch.close()
        self.assert_unpinned(store)

    def test_each_new_demand_counted_once_and_resume_omits_it(self):
        store, _, epoch = setup_store()
        before = store.host.cache.history[(0, 2)]
        try:
            epoch.extend_host([(0, 2)], lambda *a: None)
            self.assertEqual(store.host.cache.history[(0, 2)], before+1)
            epoch.record_partial_success([[2, 1], [2, 0]], 0, 1, {(0, 2)})
            self.assertEqual(store.host.cache.history[(0, 2)], before+1)
            epoch.validate()
        finally:
            epoch.close()

    def test_native_publication_failure_retains_addresses_and_forbids_reuse(self):
        store, _, epoch = setup_store()
        def fail(*args):
            raise RuntimeError('injected native patch failure')
        with self.assertRaisesRegex(RuntimeError, 'patch failure'):
            epoch.extend_host([(0, 2)], fail)
        self.assertIn((0, 2), epoch.cpu_keys)
        self.assertEqual(store.host.cache.entries[(0, 2)].pins, 1)
        with self.assertRaisesRegex(RuntimeError, 'admission failed'):
            epoch.validate()
        epoch.close()
        self.assert_unpinned(store)

    def test_partial_read_failure_retains_old_pins_and_can_close(self):
        store, _, epoch = setup_store()
        store.fail_read = (1, 3)
        with self.assertRaises(OSError):
            epoch.extend_host([(0, 2), (1, 3)], lambda *a: self.fail('published incomplete batch'))
        self.assertNotIn((1, 3), store.host.cache.entries)
        self.assertTrue(all(e.pins == 1 for e in store.host.cache.entries.values()))
        with self.assertRaisesRegex(RuntimeError, 'admission failed'):
            epoch.validate()
        epoch.close()
        self.assert_unpinned(store)

    def test_projection_failure_keeps_new_slot_owned_until_close(self):
        store, _, epoch = setup_store()
        store.fail_projection = (0, 2)
        with self.assertRaisesRegex(ValueError, 'projection failure'):
            epoch.extend_host([(0, 2)], lambda *a: self.fail('published malformed descriptor'))
        self.assertEqual(store.host.cache.entries[(0, 2)].pins, 1)
        self.assertTrue(epoch._admission_failed)
        epoch.close()
        self.assert_unpinned(store)

    def test_invalid_input_does_not_poison_an_unchanged_epoch(self):
        for keys in ([], [(0, 2), (0, 2)], [(0, 1)], [(1, 9)], [(True, 3)]):
            store, _, epoch = setup_store()
            try:
                with self.subTest(keys=keys), self.assertRaises(ValueError):
                    epoch.extend_host(keys, lambda *a: self.fail('published invalid keys'))
                epoch.validate()
                self.assertEqual(store.reads, [])
            finally:
                epoch.close()

    def test_pipeline_fastpath_uses_patch_only_and_counters(self):
        store, _, epoch = setup_store()
        pipeline = module.GptNativePipeline(SimpleNamespace(store=store, torch=SimpleNamespace()))
        calls = []
        pipeline.ctx, pipeline.epoch = 1, epoch
        pipeline.dll = SimpleNamespace(gpt_native_patch_cpu=lambda ctx, slots, rows, count:
            calls.append((ctx, list(slots), count)) or 0)
        try:
            self.assertTrue(pipeline.try_extend_host([(0, 2)]))
            self.assertEqual(calls, [(1, [2], 1)])
            self.assertEqual(pipeline.stats()['native_incremental_host_publishes'], 1)
            self.assertEqual(pipeline.stats()['native_incremental_host_experts'], 1)
            self.assertEqual(pipeline.stats()['native_epoch_builds'], 0)
            epoch.validate()
        finally:
            epoch.close()

    def test_pipeline_patch_error_keeps_epoch_until_explicit_reset(self):
        store, _, epoch = setup_store()
        pipeline = module.GptNativePipeline(SimpleNamespace(store=store, torch=SimpleNamespace()))
        pipeline.ctx, pipeline.epoch = 1, epoch
        pipeline.dll = SimpleNamespace(gpt_native_patch_cpu=lambda *args: 1,
                                       gpt_native_last_error=lambda: b'not idle')
        with self.assertRaisesRegex(RuntimeError, 'patch_cpu'):
            pipeline.try_extend_host([(0, 2)])
        self.assertEqual(pipeline.stats()['native_incremental_host_failures'], 1)
        self.assertIs(pipeline.epoch, epoch)
        with self.assertRaisesRegex(RuntimeError, 'admission failed'):
            epoch.validate()
        epoch.close()
        self.assert_unpinned(store)


if __name__ == '__main__':
    unittest.main()
