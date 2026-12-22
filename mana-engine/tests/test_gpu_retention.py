import unittest
from mana_engine.core.budget import BudgetManager
from mana_engine.core.gpu_cache import ReuseRetention


class GpuRetentionTests(unittest.TestCase):
    def make(self,slots=8):
        return ReuseRetention(BudgetManager(0,0),'gpu',slots,'test',adaptive=True,
            external_capacity=True,fill_resident=True,decay=.9)

    def test_grouped_prefill_history_matches_sequential_routes(self):
        c=self.make(4)
        try:
            c.acquire((2,0),1,lambda:None).close();c.freeze_retention()
            expected=dict(c.history)
            layers={0:[[1,2],[1,3],[1,2]],1:[[4],[5],[4]]}
            for row in range(3):
                for key in expected:expected[key]*=.9
                for layer,rows in layers.items():
                    for expert in rows[row]:expected[layer,expert]=expected.get((layer,expert),0)+.9
            for layer,rows in layers.items():
                c.observe_routes(layer,rows)
                for e in dict.fromkeys(e for row in rows for e in row):c.acquire((layer,e),1,lambda:None).close()
            c.freeze_retention()
            self.assertEqual(set(c.history),set(expected))
            for key,value in expected.items():self.assertAlmostEqual(c.history[key],value,places=12)
            self.assertLessEqual(c.used,4)
        finally:c.close()

    def test_routed_reuse_wins_over_unique_load_count(self):
        c=self.make(4)
        try:
            rows=[[1,2],[1,3],[1,4],[1,5]]
            c.observe_routes(0,rows)
            for e in range(1,6):c.acquire((0,e),1,lambda:None).close()
            c.freeze_retention()
            self.assertIn((0,1),c.retained)
            self.assertGreater(c.history[0,1],3*c.history[0,5])
            self.assertLessEqual(len(c.retained),2)
        finally:c.close()

    def test_live_leases_survive_replacement_and_decay(self):
        c=self.make(2);held=c.acquire((0,1),1,lambda:'live')
        try:
            for e in range(2,10):
                c.acquire((1,e),1,lambda:None).close();c.freeze_retention()
                self.assertEqual(held.value,'live');self.assertIn((0,1),c.entries)
                self.assertLessEqual(c.used,2)
        finally:held.close();c.close()


    def test_frozen_batch_exact_history_heap_and_future_eviction(self):
        from mana_engine.backends.shared.compiled_decoder import CompiledDecoder
        from copy import deepcopy
        left,right=self.make(40),self.make(40)
        owners=[]
        try:
            for c in (left,right):
                for e in range(40):owners.append(c.acquire((0,e),1,lambda:None))
                c.freeze_retention()
                c.history[1,0]=17.;c.sizes[1,0]=1;c.last[1,0]=0
            rows=[[e for e in range(40) if (e+i)%3==0] for i in range(65)]
            rows[2]=[]
            for row in rows:
                for e in row:CompiledDecoder._record_access(left,left.entries[0,e])
                left._retention_dirty=False;left.freeze_retention()
            original=right.cache.rebuild;calls=[]
            def rebuild():calls.append(1);original()
            right.cache.rebuild=rebuild
            right.record_fixed_resident_steps([[right.entries[0,e] for e in row] for row in rows])
            self.assertEqual(len(calls),1)
            for field in ('history','last','sizes','clock','hits','step_counts','retained'):
                self.assertEqual(getattr(left,field),getattr(right,field),field)
            self.assertEqual(left.cache.heap,right.cache.heap)
            for owner in owners:owner.close()
            owners.clear()
            for e in range(41,48):
                for c in (left,right):c.acquire((0,e),1,lambda:None).close()
                self.assertEqual(set(left.entries),set(right.entries))
        finally:
            for owner in owners:owner.close()
            left.close();right.close()

    def test_batch_rejects_pending_prefill_and_unleased_slots(self):
        c=self.make(4)
        try:
            lease=c.acquire((0,0),1,lambda:None)
            c.observe_routes(0,[[0],[0]])
            with self.assertRaises(RuntimeError):c.record_fixed_resident_steps([[c.entries[0,0]]])
            c.freeze_retention();lease.close()
            with self.assertRaises(RuntimeError):c.record_fixed_resident_steps([[c.entries[0,0]]])
        finally:c.close()


if __name__=='__main__':unittest.main()
