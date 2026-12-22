"""CPU-only coordination and ownership checks for the optional GPT pipeline.

These tests do not load a checkpoint, create a CUDA context, or load a native
DLL. Native arithmetic is checked separately by the opt-in CUDA test script.
"""
import unittest
from copy import deepcopy
from types import SimpleNamespace

from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel


class FakePipeline:
    def __init__(self, events, status=0, fail=None):
        self.events = events
        self.status = status
        self.fail = fail
        self.drained = True
        self.report = dict(status=status, fault_layer=1, fault_expert=3,
                           routes=[[3, 1], [2, 0]])

    def prepare(self):
        self.events.append('prepare')
        if self.fail == 'prepare':
            raise RuntimeError('prepare failure')

    def begin(self):
        self.events.append('begin')
        if self.fail == 'begin':
            raise RuntimeError('begin failure')
        self.drained = False

    def finish(self):
        self.events.append('finish')
        if self.fail == 'finish':
            raise RuntimeError('finish failure')
        self.drained = True
        return self.report

    def abort(self):
        self.events.append('abort')
        self.drained = True

    def release_epoch(self):
        if not self.drained:
            raise AssertionError('released resident weights before native drain')
        self.events.append('release')

    def close(self):
        self.events.append('close')
        self.drained = True

    def stats(self):
        return {'native_tokens': 1}


def coordination_model(status=0, fail=None):
    """Exercise the real forward coordinator with a GPU-free model body."""
    model = GptOssModel.__new__(GptOssModel)
    model.closed = False
    model.torch = SimpleNamespace()
    model.config = dict(vocab_size=32)
    model.position = 5
    model.max_chunk = 8
    model.context = 64
    model.native_pipeline = True
    model._native_active = False
    model._native_fallbacks = 0
    model._native_fallback_seconds = 0.
    model.store = SimpleNamespace(expert_backend='hybrid', cpu_experts=-1)
    model.last_routes = []
    model._decode_graphs = {}
    events = []
    model._native_pipeline = FakePipeline(events, status=status, fail=fail)
    outputs = {'native': object(), 'normal': object()}

    def forward_impl(ids, all_logits=False):
        mode = 'native' if model._native_active else 'normal'
        events.append((mode, list(ids), all_logits, model.position))
        model.last_routes = [dict(layer=9, experts=[[7, 6]])]
        if fail == mode:
            raise RuntimeError(mode+' body failure')
        return outputs[mode]

    model._forward_impl = forward_impl
    return model, events, outputs


class GptNativeCoordinationTests(unittest.TestCase):
    def test_success_commits_after_finish_and_collects_native_routes(self):
        model, events, outputs = coordination_model()
        self.assertIs(model.forward([8], all_logits=True), outputs['native'])
        self.assertEqual(events, ['prepare', 'begin', ('native', [8], True, 5), 'finish'])
        self.assertEqual(model.position, 6)
        self.assertFalse(model._native_active)
        self.assertEqual(model.last_routes, [dict(layer=0, experts=[[3, 1]]),
                                            dict(layer=1, experts=[[2, 0]])])
        self.assertEqual(model._native_fallbacks, 0)

    def test_host_miss_drains_releases_and_runs_normal_once_at_old_position(self):
        model, events, outputs = coordination_model(status=1)
        self.assertIs(model.forward([8]), outputs['normal'])
        self.assertEqual(events, ['prepare', 'begin', ('native', [8], False, 5),
                                  'finish', 'release', ('normal', [8], False, 5)])
        self.assertEqual(model.position, 6)
        self.assertEqual(model.last_routes, [dict(layer=9, experts=[[7, 6]])])
        self.assertEqual(model._native_fallbacks, 1)
        self.assertGreaterEqual(model._native_fallback_seconds, 0.)
        self.assertFalse(model._native_active)

    def test_host_miss_fallback_failure_does_not_commit_or_retry(self):
        model, events, _ = coordination_model(status=1, fail='normal')
        with self.assertRaisesRegex(RuntimeError, 'normal body failure'):
            model.forward([8])
        self.assertEqual(model.position, 5)
        self.assertFalse(model._native_active)
        self.assertEqual(events.count('release'), 1)
        self.assertEqual(sum(isinstance(e, tuple) and e[0] == 'normal' for e in events), 1)
        self.assertEqual(model._native_fallbacks, 1)

    def test_fatal_native_status_releases_and_never_commits_or_falls_back(self):
        for status in (2, 3, 4):
            with self.subTest(status=status):
                model, events, _ = coordination_model(status=status)
                with self.assertRaisesRegex(RuntimeError, 'status=%d layer=1 expert=3' % status):
                    model.forward([8])
                self.assertEqual(model.position, 5)
                self.assertFalse(model._native_active)
                self.assertEqual(events[-2:], ['finish', 'release'])
                self.assertEqual(model._native_fallbacks, 0)
                self.assertFalse(any(isinstance(e, tuple) and e[0] == 'normal' for e in events))

    def test_body_or_finish_exception_aborts_before_returning_control(self):
        for failure in ('native', 'finish'):
            with self.subTest(failure=failure):
                model, events, _ = coordination_model(fail=failure)
                with self.assertRaisesRegex(RuntimeError, 'failure'):
                    model.forward([8])
                self.assertEqual(events[-1], 'abort')
                self.assertEqual(events.count('abort'), 1)
                self.assertTrue(model._native_pipeline.drained)
                self.assertEqual(model.position, 5)
                self.assertFalse(model._native_active)

    def test_setup_failure_does_not_mark_token_active_or_commit(self):
        for failure in ('prepare', 'begin'):
            with self.subTest(failure=failure):
                model, events, _ = coordination_model(fail=failure)
                with self.assertRaisesRegex(RuntimeError, failure+' failure'):
                    model.forward([8])
                self.assertEqual(model.position, 5)
                self.assertFalse(model._native_active)
                self.assertFalse(any(isinstance(e, tuple) for e in events))

    def test_prefill_and_disabling_native_release_epoch_before_normal_body(self):
        for native, ids in ((True, [8, 9]), (False, [8])):
            with self.subTest(native=native, ids=ids):
                model, events, outputs = coordination_model()
                model.native_pipeline = native
                self.assertIs(model.forward(ids), outputs['normal'])
                self.assertEqual(events, ['release', ('normal', ids, False, 5)])
                self.assertEqual(model.position, 5+len(ids))

    def test_reset_and_truncate_release_epoch_before_changing_position(self):
        model, events, _ = coordination_model()
        model.last_routes = [{'previous': True}]
        model.reset()
        self.assertEqual(events, ['release'])
        self.assertEqual(model.position, 0)
        self.assertEqual(model.last_routes, [])
        model.position = 5
        model.truncate(2)
        self.assertEqual(events, ['release', 'release'])
        self.assertEqual(model.position, 2)
        with self.assertRaisesRegex(ValueError, 'truncation'):
            model.truncate(3)
        self.assertEqual(events, ['release', 'release'])

    def test_active_token_rejects_state_change_without_releasing_owners(self):
        model, events, _ = coordination_model()
        model._native_active = True
        for change in (model.reset, lambda: model.truncate(2), model.release_native_epoch):
            with self.subTest(change=change):
                with self.assertRaisesRegex(RuntimeError, 'during a native token'):
                    change()
        self.assertEqual(events, [])
        self.assertEqual(model.position, 5)

    def test_incompatible_expert_policy_is_rejected_before_native_begin(self):
        for backend, quota in (('serial', -1), ('hybrid', 2)):
            with self.subTest(backend=backend, quota=quota):
                model, events, _ = coordination_model()
                model.store.expert_backend, model.store.cpu_experts = backend, quota
                with self.assertRaisesRegex(ValueError, 'cpu_experts=-1'):
                    model.forward([8])
                self.assertEqual(events, [])
                self.assertEqual(model.position, 5)

    def test_invalid_inputs_do_not_begin_or_mutate_the_native_epoch(self):
        for ids in ([], [32], [-1], [True], [1]*9):
            with self.subTest(ids=ids):
                model, events, _ = coordination_model()
                with self.assertRaises(ValueError):
                    model.forward(ids)
                self.assertEqual(events, [])
                self.assertEqual(model.position, 5)

    def test_close_releases_native_before_graph_owners(self):
        model, events, _ = coordination_model()
        model._decode_graphs = {False: SimpleNamespace(close=lambda: events.append('graph-close'))}
        model.close()
        self.assertEqual(events, ['close', 'graph-close'])
        self.assertTrue(model.closed)
        self.assertIsNone(model._native_pipeline)
        self.assertFalse(model._native_active)
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            model.forward([8])


class ProjectionBackend:
    """Metadata only: exported pointer integers are never dereferenced."""
    def _cached_projection(self, payload, prefix):
        from mana_engine.backends.shared.hf_expert_descriptor import ExpertProjection
        if payload.get('fail'):
            raise ValueError('injected projection failure')
        gate = prefix == 'gate_up_proj'
        address = payload['address']+(0 if gate else 128)
        pointers = (address, address+16, address+32)
        return ExpertProjection(128 if gate else 64, 64, 4,
            SimpleNamespace(type=payload['tier'], index=0 if payload['tier'] == 'cuda' else None),
            pointers)


def resident_store(adaptive=False):
    from mana_engine.core.weight_runtime import BoundedCache
    events = []
    keys = [(layer, expert) for layer in range(2) for expert in range(4)]
    host = BoundedCache(None, 'ram', 64, 'test RAM', external_capacity=True, adaptive=adaptive)
    gpu = BoundedCache(None, 'gpu', 64, 'test GPU', external_capacity=True, adaptive=adaptive)
    for bounded, tier, resident in ((host, 'cpu', keys), (gpu, 'cuda', [(0, 1), (1, 2)])):
        for order, key in enumerate(resident):
            entry = bounded.cache.reserve(key, 8, prefetch=True)
            payload = dict(tier=tier, key=key, address=4096+order*256+(65536 if tier == 'cuda' else 0))
            bounded.cache.publish(entry, dict(payload=payload))
            bounded.history[key] = order+3
            bounded.sizes[key] = 8
            bounded.last[key] = order+1
        bounded.clock = len(resident)
        bounded.hits, bounded.misses = 10, 5
    store = SimpleNamespace(
        index=SimpleNamespace(architecture='gpt_oss', groups={key: {} for key in keys},
            text_config=dict(num_hidden_layers=2, num_local_experts=4, hidden_size=64,
                             intermediate_size=64, num_experts_per_tok=2)),
        host=SimpleNamespace(cache=host), gpu=SimpleNamespace(cache=gpu),
        kernels=ProjectionBackend(),
        uploader=SimpleNamespace(flush=lambda: events.append('upload-drain')),
        _hybrid=SimpleNamespace(_wait_output_dma=lambda: events.append('cpu-output-drain')),
        reap=lambda force=False: events.append(('reap', force)))

    def expert_views(lease, specs):
        events.append(('view', lease.value['payload']['tier'], lease.value['payload']['key']))
        return lease.value['payload']

    store._expert_views = expert_views
    return store, events


def cache_observations(store):
    return [deepcopy(dict(history=b.history, sizes=b.sizes, last=b.last, clock=b.clock,
                         hits=b.hits, misses=b.misses, metadata_seconds=b.metadata_seconds,
                         step_counts=b.step_counts, retained=b.retained, protected=b.protected,
                         used={key: entry.used for key, entry in b.entries.items()}))
            for b in (store.host.cache, store.gpu.cache)]


class ResidentEpochTests(unittest.TestCase):
    def epoch(self, store):
        from mana_engine.backends.gpt_oss.hf_gpt_native import ResidentEpoch
        return ResidentEpoch(store, ProjectionBackend())

    def assert_unpinned(self, store):
        self.assertTrue(all(entry.pins == 0 for bounded in (store.host.cache, store.gpu.cache)
                            for entry in bounded.entries.values()))

    def test_native_batch_preserves_tokenwise_retention_and_recent_window(self):
        sequential, _ = resident_store(adaptive=True)
        batched, _ = resident_store(adaptive=True)
        left, right = self.epoch(sequential), self.epoch(batched)
        traces = [([[0, 1], [2, 3]] if token % 2 else [[3, 2], [0, 1]])
                  for token in range(12)]
        def retain(store):
            store.host.cache.freeze_retention()
            store.gpu.cache.freeze_retention()
        try:
            for trace in traces:
                left.record_success(trace)
                retain(sequential)
            right.record_successes(traces, after_token=lambda: retain(batched))
            self.assertEqual(cache_observations(sequential), cache_observations(batched))
            for a, b in ((sequential.host.cache, batched.host.cache),
                         (sequential.gpu.cache, batched.gpu.cache)):
                self.assertEqual(list(a.recent), list(b.recent))
                self.assertEqual(a.step_counts, b.step_counts)
        finally:
            left.close()
            right.close()

    def test_eagle_demand_retires_only_completed_host_layers(self):
        store, _ = resident_store(adaptive=True)
        epoch = self.epoch(store)
        old = epoch.completed_host_sizes(1)
        self.assertEqual(old, {(0, 0):8, (0, 2):8, (0, 3):8})
        epoch.close()
        raw = store.host.cache.cache
        del raw.entries[(0, 0)]
        epoch = self.epoch(store)
        trace = [[0, 1], [2, 3]]
        before = store.host.cache.history[(0, 0)]
        try:
            with self.assertRaisesRegex(RuntimeError,"missing expert"):
                epoch.record_success(trace)
            with self.assertRaisesRegex(RuntimeError,"missing expert"):
                epoch.record_cross_epoch([trace], {}, None)
            epoch.record_cross_epoch([trace],old,None)
            self.assertEqual(store.host.cache.history[(0, 0)],before+1)
            self.assertNotIn((0,0),raw.entries)
        finally:
            epoch.close()

    def test_partial_resume_skips_already_counted_demand_and_old_layers(self):
        store, _ = resident_store()
        epoch = self.epoch(store)
        trace = [[0, 1], [2, 3]]
        try:
            before = cache_observations(store)
            epoch.record_partial_success(trace, 0, 1)
            epoch.record_partial_success(trace, 1, 2, {(1, 3)})
            self.assertEqual(store.host.cache.history[(0, 0)], before[0]['history'][(0, 0)]+1)
            self.assertEqual(store.gpu.cache.history[(0, 1)], before[1]['history'][(0, 1)]+1)
            self.assertEqual(store.gpu.cache.history[(1, 2)], before[1]['history'][(1, 2)]+1)
            self.assertEqual(store.host.cache.history[(1, 3)], before[0]['history'][(1, 3)])
        finally:
            epoch.close()

    def test_snapshot_drains_and_pins_without_inventing_demand_or_prefetch_use(self):
        store, events = resident_store()
        before = cache_observations(store)
        epoch = self.epoch(store)
        try:
            self.assertEqual(events[:3], [('reap', True), 'upload-drain', 'cpu-output-drain'])
            self.assertEqual(cache_observations(store), before)
            self.assertEqual(epoch.cpu_keys, set(store.host.cache.entries))
            self.assertEqual(epoch.gpu_keys, set(store.gpu.cache.entries))
            self.assertTrue(all(entry.pins == 1 for bounded in (store.host.cache, store.gpu.cache)
                                for entry in bounded.entries.values()))
            epoch.validate()
            key = (0, 1)
            offset = (key[0]*epoch.experts+key[1])*9
            values = list(epoch.gpu_table[offset:offset+9])
            self.assertEqual(values[:3], values[3:6])
            self.assertTrue(all(values))
            self.assertEqual(list(epoch.gpu_table[:9]), [0]*9)
            self.assertIsNone(store.host.cache.cache.reserve((8, 8), 8),
                              'an exported host slot was evicted while pinned')
        finally:
            epoch.close()
        epoch.close()  # Idempotent; no negative pin count.
        self.assertTrue(epoch.closed)
        self.assert_unpinned(store)
        self.assertEqual(cache_observations(store), before)
        self.assertIsNotNone(store.host.cache.cache.reserve((8, 8), 8))

    def test_success_records_only_actual_tier_uses_in_original_route_order(self):
        for adaptive in (False, True):
            with self.subTest(adaptive=adaptive):
                store, _ = resident_store(adaptive=adaptive)
                before = cache_observations(store)
                epoch = self.epoch(store)
                try:
                    epoch.record_success([[1, 0], [3, 2]])
                    cpu_used, gpu_used = {(0, 0), (1, 3)}, {(0, 1), (1, 2)}
                    for bounded, baseline, used in zip((store.host.cache, store.gpu.cache),
                                                       before, (cpu_used, gpu_used)):
                        self.assertEqual(bounded.hits, baseline['hits']+len(used))
                        self.assertEqual(bounded.misses, baseline['misses'])
                        self.assertEqual(bounded.clock, baseline['clock']+len(used))
                        for key, entry in bounded.entries.items():
                            self.assertEqual(bounded.history[key], baseline['history'][key]+int(key in used))
                            self.assertEqual(entry.used, key in used)
                            self.assertEqual(entry.pins, 1)
                            if adaptive:
                                self.assertEqual(bounded.step_counts[key], int(key in used))
                    self.assertLess(store.host.cache.last[(0, 0)], store.host.cache.last[(1, 3)])
                    self.assertLess(store.gpu.cache.last[(0, 1)], store.gpu.cache.last[(1, 2)])
                finally:
                    epoch.close()
                self.assert_unpinned(store)

    def test_invalid_trace_is_rejected_before_any_history_is_committed(self):
        store, _ = resident_store()
        epoch = self.epoch(store)
        try:
            before = cache_observations(store)
            for routes in ([[1, 0]], [[1, 0], [3, 3]], [[1, 0], [3, 4]], [[1, 0], [True, 2]]):
                with self.subTest(routes=routes):
                    with self.assertRaises(ValueError):
                        epoch.record_success(routes)
                    self.assertEqual(cache_observations(store), before)
        finally:
            epoch.close()

    def test_descriptor_failure_rolls_back_every_pin_and_preserves_used_flags(self):
        store, _ = resident_store()
        store.gpu.cache.entries[(1, 2)].value['payload']['fail'] = True
        before = cache_observations(store)
        with self.assertRaisesRegex(ValueError, 'projection failure'):
            self.epoch(store)
        self.assert_unpinned(store)
        self.assertEqual(cache_observations(store), before)

    def test_unfinished_load_rejects_snapshot_and_rolls_back_prior_pins(self):
        store, _ = resident_store()
        store.host.cache.entries[(1, 3)].ready = False
        before = cache_observations(store)
        with self.assertRaisesRegex(RuntimeError, 'unfinished load'):
            self.epoch(store)
        self.assert_unpinned(store)
        self.assertEqual(cache_observations(store), before)

    def test_changed_generation_or_payload_invalidates_snapshot_before_commit(self):
        store, _ = resident_store()
        epoch = self.epoch(store)
        entry = store.host.cache.entries[(1, 3)]
        generation, value = entry.generation, entry.value
        before = cache_observations(store)
        try:
            entry.generation += 1
            with self.assertRaisesRegex(RuntimeError, 'generation'):
                epoch.record_success([[1, 0], [3, 2]])
            self.assertEqual(cache_observations(store), before)
            entry.generation = generation
            entry.value = dict(value)  # Same exported addresses, different slot owner.
            with self.assertRaisesRegex(RuntimeError, 'generation'):
                epoch.validate()
            self.assertEqual(cache_observations(store), before)
        finally:
            entry.generation, entry.value = generation, value
            epoch.close()

    def test_replacement_entry_at_same_key_cannot_receive_the_old_lease_release(self):
        from mana_engine.core.cache import Entry
        store, _ = resident_store()
        epoch = self.epoch(store)
        raw, key = store.host.cache.cache, (1, 3)
        original = raw.entries[key]
        replacement = Entry(key, original.size, original.generation+1,
                            value=original.value, ready=True)
        try:
            raw.entries[key] = replacement
            with self.assertRaisesRegex(RuntimeError, 'generation'):
                epoch.validate()
            with self.assertRaisesRegex(RuntimeError, 'lease release'):
                epoch.close()
            self.assertFalse(epoch.closed)
            self.assertEqual(original.pins, 1)
            self.assertEqual(replacement.pins, 0)
        finally:
            raw.entries[key] = original
            epoch.close()
        self.assert_unpinned(store)

    def test_new_entry_generation_invalidates_snapshot_even_if_old_addresses_survive(self):
        store, _ = resident_store()
        epoch = self.epoch(store)
        try:
            raw = store.gpu.cache.cache
            added = raw.reserve((0, 3), 8)
            raw.publish(added, dict(payload=dict(tier='cuda', key=(0, 3), address=90000)))
            with self.assertRaisesRegex(RuntimeError, 'mutated'):
                epoch.validate()
        finally:
            epoch.close()
        self.assert_unpinned(store)

    def test_failed_native_drain_retains_epoch_and_weight_pins_for_retry(self):
        from mana_engine.backends.gpt_oss.hf_gpt_native import GptNativePipeline
        store, _ = resident_store()
        model = SimpleNamespace(store=store, torch=SimpleNamespace())
        pipeline = GptNativePipeline(model)
        epoch = self.epoch(store)
        calls = []
        result = [1]
        pipeline.epoch, pipeline.ctx, pipeline.active = epoch, 123, True
        pipeline.stream = SimpleNamespace(cuda_stream=5)
        pipeline.dll = SimpleNamespace(
            gpt_native_abort=lambda *args: (calls.append('drain') or result[0]),
            gpt_native_last_error=lambda: b'injected incomplete drain')
        with self.assertRaisesRegex(RuntimeError, 'incomplete drain'):
            pipeline.release_epoch()
        self.assertIs(pipeline.epoch, epoch)
        self.assertTrue(pipeline.active)
        self.assertFalse(epoch.closed)
        self.assertTrue(all(entry.pins == 1 for bounded in (store.host.cache, store.gpu.cache)
                            for entry in bounded.entries.values()))
        result[0] = 0
        pipeline.release_epoch()
        self.assertEqual(calls, ['drain', 'drain'])
        self.assertIsNone(pipeline.epoch)
        self.assertFalse(pipeline.active)
        self.assert_unpinned(store)

    def test_close_never_retries_a_context_deleted_during_cleanup_error(self):
        from mana_engine.backends.gpt_oss.hf_gpt_native import GptNativePipeline
        pipeline = GptNativePipeline(SimpleNamespace(store=SimpleNamespace(), torch=SimpleNamespace()))
        calls = []
        pipeline.ctx = 123
        pipeline.stream = SimpleNamespace(cuda_stream=5)
        pipeline.dll = SimpleNamespace(
            gpt_native_abort=lambda *args: (calls.append('drain') or 0),
            gpt_native_destroy=lambda *args: (calls.append('destroy') or -2),
            gpt_native_last_error=lambda: b'injected cleanup after deletion')
        with self.assertRaisesRegex(RuntimeError, 'cleanup after deletion'):
            pipeline.close()
        self.assertIsNone(pipeline.ctx)
        pipeline.close()
        self.assertTrue(pipeline.closed)
        self.assertEqual(calls, ['drain', 'destroy'])


if __name__ == '__main__':
    unittest.main()
