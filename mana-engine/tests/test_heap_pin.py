"""Evictable-only heap ownership, failure recovery, and operation counts.

The legacy heap below is a test fixture for the asymptotic regression. It has
no dependency on research-run files or alternate production modules.
"""
import heapq
import json
import random
import unittest
from unittest.mock import patch

from mana_engine.core.cache import TierCache
from mana_engine.core import weight_runtime as staged


class _LegacyHeapTierCache(TierCache):
    """Lazy eviction heap; pins and generation ownership remain in TierCache."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.heap = []

    def rebuild(self):
        self.heap = [(self.score(e.key), e.generation, e.key) for e in self.entries.values() if e.ready]
        heapq.heapify(self.heap)

    def touch(self, entry):
        heapq.heappush(self.heap, (self.score(entry.key), entry.generation, entry.key))
        if len(self.heap) > max(32, 3 * len(self.entries)):
            self.rebuild()

    def publish(self, entry, value):
        valid = super().publish(entry, value)
        if valid: self.touch(entry)
        return valid

    def _victims(self, same_layer, key):
        if same_layer:
            yield from super()._victims(same_layer, key)
            return
        removed, seen = [], set()
        try:
            while self.heap:
                score, generation, candidate = heapq.heappop(self.heap)
                entry = self.entries.get(candidate)
                if entry is None or not entry.ready or entry.generation != generation or candidate in seen:
                    continue
                current = self.score(candidate)
                if score != current:
                    heapq.heappush(self.heap, (current, generation, candidate))
                    continue
                seen.add(candidate)
                removed.append(entry)
                if entry.pins == 0:
                    yield entry
        finally:
            # A failed reservation must leave every still-owned entry evictable.
            for entry in removed:
                if self.entries.get(entry.key) is entry:
                    heapq.heappush(self.heap, (self.score(entry.key), entry.generation, entry.key))



def snapshot(cache):
    return dict(bytes=cache.bytes, peak=cache.peak, generation=cache.generation,
        evictions=cache.evictions, wasted=cache.wasted_prefetch_bytes,
        entries={key:(entry.size,entry.generation,entry.pins,entry.ready,entry.used,
                      entry.prefetched,entry.value) for key,entry in cache.entries.items()})


def publish(cache, key, *, pin=False, size=1, prefetch=False):
    entry = cache.reserve(key, size, pin=pin, prefetch=prefetch)
    if entry is not None and not entry.ready:
        assert cache.publish(entry, key)
    return entry


class HeapPinTests(unittest.TestCase):
    def test_long_pins_do_not_repeat_heap_scans_on_each_scratch_miss(self):
        pins, misses, scratch = 48, 24, 2
        results = {}
        for name, cls in (('old',_LegacyHeapTierCache),('staged',staged.HeapTierCache)):
            cache=cls(pins+scratch,score=lambda key:key)
            for key in range(pins+scratch):
                publish(cache,key)
            generations={key:entry.generation for key,entry in cache.entries.items()}
            owners=[cache.acquire(key) for key in range(pins)]
            counts=dict(pop=0,push=0)
            pop,push=heapq.heappop,heapq.heappush
            def counted_pop(heap):
                counts['pop']+=1
                return pop(heap)
            def counted_push(heap,item):
                counts['push']+=1
                return push(heap,item)
            with patch.object(heapq,'heappop',counted_pop),patch.object(heapq,'heappush',counted_push):
                for key in range(pins+scratch,pins+scratch+misses):
                    entry=publish(cache,key,pin=True)
                    self.assertIsNotNone(entry)
                    cache.release(entry)
            self.assertTrue(all(cache.entries[entry.key] is entry for entry in owners))
            self.assertTrue(all(entry.generation==generations[entry.key] for entry in owners))
            self.assertEqual(cache.evictions,misses)
            if name=='staged':
                self.assertFalse(cache._heap_dirty)
            results[name]=counts
            for entry in owners:
                cache.release(entry)
            cache.close()
        self.assertGreaterEqual(results['old']['pop'],pins*misses)
        self.assertLessEqual(results['staged']['pop'],pins+5*misses+scratch)
        print('HEAP_OPERATION_COUNTS='+json.dumps(dict(pins=pins,misses=misses,
              scratch=scratch,counts=results),sort_keys=True))

    def test_pin_membership_versions_never_change_storage_generations_or_priority(self):
        cache=staged.HeapTierCache(4,score=lambda key:0)
        entries=[publish(cache,key) for key in range(4)]
        generation=cache.generation
        for _ in range(3):
            for entry in entries:
                self.assertIs(cache.acquire(entry.key),entry)
                self.assertIs(cache.acquire(entry.key),entry)
            cache.rebuild()
            self.assertEqual(cache.heap,[])
            for entry in entries:
                cache.release(entry)
                self.assertNotIn(entry.key,cache._heap_versions)
                cache.release(entry)
            self.assertEqual([entry.key for entry in cache._victims(False,99)],list(range(4)))
            self.assertEqual(cache.generation,generation)
            self.assertEqual([entry.generation for entry in entries],[1,2,3,4])
        with self.assertRaisesRegex(RuntimeError,'invalid cache lease'):
            cache.release(entries[0])
        cache.close()

    def test_small_random_trace_matches_sorted_reference_victims_and_metadata(self):
        rng=random.Random(8517)
        priorities={key:(key%3,key) for key in range(12)}
        removed=[[],[]]
        caches=[TierCache(10,score=lambda key:priorities[key],dispose=removed[0].append),
                staged.HeapTierCache(10,score=lambda key:priorities[key],dispose=removed[1].append)]
        for step in range(120):
            operation=rng.choice(('reserve','reserve','acquire','release','touch','rebuild','abort'))
            key=rng.randrange(12)
            if operation=='reserve':
                size=caches[0].entries[key].size if key in caches[0].entries else rng.randrange(1,4)
                pin=bool(rng.randrange(2));prefetch=bool(rng.randrange(3)==0)
                outcome=[]
                for cache in caches:
                    entry=publish(cache,key,pin=pin,size=size,prefetch=prefetch)
                    outcome.append(entry is not None)
                self.assertEqual(outcome[0],outcome[1])
            elif operation=='acquire':
                values=[cache.acquire(key) for cache in caches]
                self.assertEqual(values[0] is None,values[1] is None)
            elif operation=='release':
                if key in caches[0].entries and caches[0].entries[key].pins:
                    for cache in caches:
                        cache.release(cache.entries[key])
            elif operation=='touch':
                priorities[key]=(rng.randrange(4),step)
                if key in caches[1].entries:
                    caches[1].touch(caches[1].entries[key])
            elif operation=='rebuild':
                caches[1].rebuild()
            elif operation=='abort':
                if key in caches[0].entries and caches[0].entries[key].pins==0:
                    for cache in caches:
                        cache.abort(cache.entries[key])
            self.assertEqual(snapshot(caches[0]),snapshot(caches[1]),(step,operation,key))
            self.assertEqual(removed[0],removed[1])
            expected=[entry.key for entry in caches[0]._victims(False,key)]
            actual=[entry.key for entry in caches[1]._victims(False,key)]
            self.assertEqual(expected,actual,(step,operation,key))
        for cache in caches:
            for entry in tuple(cache.entries.values()):
                while entry.pins:
                    cache.release(entry)
            cache.close()

    def test_same_layer_quotas_and_failed_prefetch_keep_original_admission(self):
        for cls in (TierCache,staged.HeapTierCache):
            cache=cls(4,score=lambda key:key[1],quotas={0:2,1:2})
            for key in ((0,1),(0,2),(1,1),(1,2)):
                publish(cache,key)
            self.assertIsNone(publish(cache,(0,0),prefetch=True))
            self.assertEqual(cache.evictions,0)
            self.assertIsNotNone(publish(cache,(0,3)))
            self.assertNotIn((0,1),cache.entries)
            self.assertIn((1,1),cache.entries)
            cache.close()

    def test_dispose_failure_and_force_close_failure_keep_entry_evictable(self):
        broken=[True]
        def dispose(value):
            if broken[0]:
                raise IOError('dispose test failure')
        cache=staged.HeapTierCache(1,score=lambda key:key,dispose=dispose)
        entry=publish(cache,0)
        with self.assertRaisesRegex(IOError,'dispose test failure'):
            publish(cache,1)
        self.assertIs(cache.entries[0],entry)
        self.assertEqual(entry.pins,0)
        self.assertEqual([entry.key for entry in cache._victims(False,1)],[0])
        with self.assertRaisesRegex(IOError,'dispose test failure'):
            cache.close()
        self.assertIs(cache.entries[0],entry)
        broken[0]=False
        self.assertIsNotNone(publish(cache,1))
        cache.close()

    def test_last_release_index_failure_retains_final_pin_for_retry(self):
        broken=[False]
        def score(key):
            if broken[0]:
                raise MemoryError('index test failure')
            return key
        cache=staged.HeapTierCache(2,score=score)
        entry=publish(cache,0,pin=True)
        broken[0]=True
        with self.assertRaisesRegex(MemoryError,'index test failure'):
            cache.release(entry)
        self.assertEqual(entry.pins,1)
        self.assertNotIn(entry.key,cache._heap_versions)
        broken[0]=False
        cache.release(entry)
        self.assertEqual(entry.pins,0)
        self.assertEqual([entry.key for entry in cache._victims(False,1)],[0])
        cache.close()

    def test_loader_failure_and_raw_epoch_pins_do_not_count_new_demand(self):
        cache=staged.BoundedCache(None,'ram',3,'test',adaptive=True,external_capacity=True)
        for key in range(3):
            cache.acquire(key,1,lambda key=key:key).close()
        metadata=(dict(cache.history),dict(cache.last),cache.clock,cache.hits,cache.misses)
        raw=cache.cache
        entries=[raw.acquire(key) for key in range(3)]
        raw.rebuild()
        self.assertEqual(raw.heap,[])
        for entry in entries:
            raw.release(entry)
        self.assertEqual(metadata,(dict(cache.history),dict(cache.last),cache.clock,cache.hits,cache.misses))
        def fail():
            raise IOError('loader test failure')
        with self.assertRaisesRegex(IOError,'loader test failure'):
            cache.acquire(4,1,fail)
        self.assertNotIn(4,cache.entries)
        self.assertTrue(all(entry.pins==0 for entry in cache.entries.values()))
        cache.close()

    def test_popped_candidate_score_error_preserves_original_exception_and_recovers_all_entries(self):
        broken=[False]
        def score(key):
            if broken[0] and key==1:
                raise MemoryError('original score failure')
            return key
        cache=staged.HeapTierCache(2,score=score)
        publish(cache,0);publish(cache,1)
        generation=cache.generation
        broken[0]=True
        with patch.object(cache,'_index',side_effect=RuntimeError('cleanup must not replace error')):
            with self.assertRaisesRegex(MemoryError,'original score failure'):
                publish(cache,2,size=2)
        self.assertTrue(cache._heap_dirty)
        self.assertEqual(set(cache.entries),{0,1})
        self.assertEqual(cache.generation,generation)
        self.assertTrue(all(entry.pins==0 for entry in cache.entries.values()))
        broken[0]=False
        self.assertIsNotNone(publish(cache,2,size=2))
        self.assertEqual(set(cache.entries),{2})
        self.assertFalse(cache._heap_dirty)
        cache.close()

    def test_stale_score_reindex_failure_recovers_both_candidates(self):
        priority={0:0,1:1,2:2}
        cache=staged.HeapTierCache(2,score=priority.__getitem__)
        publish(cache,0);publish(cache,1)
        priority[0]=-1
        with patch.object(heapq,'heappush',side_effect=MemoryError('stale index failure')):
            with self.assertRaisesRegex(MemoryError,'stale index failure'):
                publish(cache,2,size=2)
        self.assertTrue(cache._heap_dirty)
        self.assertEqual(set(cache.entries),{0,1})
        self.assertIsNotNone(publish(cache,2,size=2))
        self.assertEqual(set(cache.entries),{2})
        cache.close()

    def test_finally_reinsertion_failure_repairs_entries_not_yet_reinserted(self):
        cache=staged.HeapTierCache(2,score=lambda key:key)
        publish(cache,0);publish(cache,1)
        victims=cache._victims(False,2)
        self.assertEqual(next(victims).key,0)
        self.assertEqual(next(victims).key,1)
        with patch.object(heapq,'heappush',side_effect=MemoryError('finally index failure')):
            with self.assertRaisesRegex(MemoryError,'finally index failure'):
                next(victims)
        self.assertTrue(cache._heap_dirty)
        self.assertEqual(set(cache.entries),{0,1})
        self.assertIsNotNone(publish(cache,2,size=2))
        self.assertEqual(set(cache.entries),{2})
        cache.close()

    def test_ready_unpinned_publication_index_failure_recovers_published_entry(self):
        cache=staged.HeapTierCache(1,score=lambda key:key)
        entry=cache.reserve(0,1)
        with patch.object(heapq,'heappush',side_effect=MemoryError('publish index failure')):
            with self.assertRaisesRegex(MemoryError,'publish index failure'):
                cache.publish(entry,0)
        self.assertTrue(entry.ready)
        self.assertEqual(entry.pins,0)
        self.assertTrue(cache._heap_dirty)
        self.assertEqual([entry.key for entry in cache._victims(False,1)],[0])
        self.assertFalse(cache._heap_dirty)
        self.assertIsNotNone(publish(cache,1))
        cache.close()

    def test_normal_reserve_iterator_close_keeps_dirty_repair_after_cleanup_failure(self):
        cache=staged.HeapTierCache(3,score=lambda key:key)
        for key in range(3):
            publish(cache,key)
        real_push=heapq.heappush
        calls=[0]
        def fail_once(heap,item):
            calls[0]+=1
            if calls[0]==1:
                raise MemoryError('close index failure')
            return real_push(heap,item)
        with patch.object(heapq,'heappush',side_effect=fail_once):
            self.assertIsNotNone(publish(cache,3))
        self.assertTrue(cache._heap_dirty)
        self.assertEqual(set(cache.entries),{1,2,3})
        self.assertIsNotNone(publish(cache,4))
        self.assertEqual(set(cache.entries),{2,3,4})
        self.assertFalse(cache._heap_dirty)
        cache.close()

    def test_direct_raw_pin_cycles_have_bounded_heap_without_touch_or_eviction(self):
        cache=staged.BoundedCache(None,'ram',3,'test',adaptive=True,external_capacity=True)
        cache.acquire(0,1,lambda:0).close()
        raw=cache.cache
        generation=raw.generation
        metadata=(dict(cache.history),dict(cache.last),cache.clock,cache.hits,cache.misses)
        for _ in range(1000):
            entry=raw.acquire(0)
            raw.release(entry)
            self.assertLessEqual(len(raw.heap),max(32,3*len(raw.entries)))
        self.assertEqual(raw.generation,generation)
        self.assertEqual(entry.generation,generation)
        self.assertEqual(metadata,(dict(cache.history),dict(cache.last),cache.clock,cache.hits,cache.misses))
        self.assertEqual([entry.key for entry in raw._victims(False,1)],[0])
        cache.close()


if __name__=='__main__':
    unittest.main(verbosity=2)
