"""Shared bounded-cache and direct shard-read regression tests."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mana_engine.core.budget import BudgetManager
from mana_engine.core.weight_runtime import BoundedCache, ShardReader


class WeightStorageTests(unittest.TestCase):
    def test_expired_evidence_keeps_residents_until_new_evidence_replaces_them(self):
        cache = BoundedCache(BudgetManager(60,0),'ram',60,'test',adaptive=True,fill_resident=True)
        try:
            for key in range(6):
                cache.acquire(key,10,lambda: object()).close()
            for _ in range(9):
                cache.freeze_retention()
                cache.acquire(5,10,lambda: object()).close()
            self.assertEqual(len(cache.retained),4)
            keep = set(cache.retained)
            for key in range(10,30):
                cache.acquire(key,10,lambda: object()).close()
                self.assertTrue(keep.issubset(cache.entries))
            cache.freeze_retention()
            self.assertTrue(any(k>=10 for k in cache.retained))
            self.assertLessEqual(cache.used,60)
        finally:
            cache.close()

    def test_adaptive_heap_preserves_leases_and_recovers_failed_admission(self):
        budget=BudgetManager(40,0)
        cache=BoundedCache(budget,'ram',40,'test',adaptive=True)
        leases=[cache.acquire(k,10,lambda: object()) for k in range(4)]
        with self.assertRaises(MemoryError): cache.acquire(9,10,lambda: object())
        self.assertEqual(len(cache.entries),4)
        leases[0].close()
        lease=cache.acquire(9,10,lambda: object()); lease.close()
        self.assertNotIn(0,cache.entries)
        self.assertTrue(all(k in cache.entries for k in (1,2,3)))
        for lease in leases[1:]: lease.close()
        for epoch in range(12):
            cache.freeze_retention()
            for k in (10,11,12,13):
                lease=cache.acquire(k,10,lambda: object()); lease.close()
        self.assertTrue(cache.retained.issubset({10,11,12,13}))
        self.assertLessEqual(len(cache.cache.heap),max(32,3*len(cache.entries)))
        cache.close()
        self.assertEqual(budget.snapshot()['current']['ram'],0)

    def test_retention_survives_a_larger_repeated_scan(self):
        def run(retain):
            budget=BudgetManager(40,0); cache=BoundedCache(budget,'ram',40,'test')
            for _ in range(3):
                if retain: cache.freeze_retention()
                for key in range(8):
                    lease=cache.acquire(key,10,lambda: object()); lease.close()
            hits=cache.hits
            self.assertLessEqual(budget.snapshot()['peak']['ram'],40)
            cache.close()
            self.assertEqual(budget.snapshot()['current']['ram'],0)
            return hits
        self.assertEqual(run(False),0)
        self.assertGreaterEqual(run(True),4)

    def test_unaligned_cross_chunk_and_eof_direct_reads(self):
        with tempfile.TemporaryDirectory() as d:
            payload = np.arange(8 * 2**20 + 8319, dtype=np.uint8)
            (Path(d) / 'shard.bin').write_bytes(payload.tobytes())
            reader = ShardReader(d)
            try:
                target = np.empty(len(payload) - 79, dtype=np.uint8)
                reader.read_into('shard.bin', 79, target)
                np.testing.assert_array_equal(target, payload[79:])
                with self.assertRaises(IOError):
                    reader.read_into('shard.bin', len(payload)-4, np.empty(16, dtype=np.uint8))
                with self.assertRaises(ValueError):
                    reader.read_into('../outside', 0, np.empty(1, dtype=np.uint8))
            finally:
                reader.close()

    def test_admission_leases_failure_and_window_preference(self):
        b = BudgetManager(20, 0)
        cache = BoundedCache(b, 'ram', 20, 'test')
        first = cache.acquire('first', 10, lambda: object())
        second = cache.acquire('second', 10, lambda: object())
        with self.assertRaises(MemoryError):
            cache.acquire('blocked', 10, lambda: object())
        first.close(); second.close()
        cache.protected.add('first')
        third = cache.acquire('third', 10, lambda: object())
        self.assertIn('first', cache.entries)
        self.assertNotIn('second', cache.entries)
        third.close()
        def fail(): raise IOError('injected read failure')
        with self.assertRaises(IOError):
            cache.acquire('bad', 10, fail)
        cache.close()
        self.assertEqual(b.snapshot()['current']['ram'], 0)
