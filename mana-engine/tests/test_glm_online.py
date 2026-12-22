import unittest
from types import SimpleNamespace
from mana_engine.adapters.glm.glm_online import GlmOnlinePlacement

class GlmOnlineTests(unittest.TestCase):
    def controller(self):
        groups={(l,e):{'weight':SimpleNamespace(nbytes=1024)} for l in (1,3) for e in range(4)}
        d=SimpleNamespace(_spec={'sparse':[False,True,False,True]},experts=4,topk=2,
            store=SimpleNamespace(index=SimpleNamespace(groups=groups)),model=SimpleNamespace(native_gpu_copy_mib=1))
        return GlmOnlinePlacement(d,64)
    def test_sparse_complete_tokens_and_partial_fault_boundaries(self):
        p=self.controller()
        p.observe([1,0,2])
        self.assertEqual(p.policy.successful_decode_tokens,0)
        p.observe([3,1,2,1,3,2,3,0,2])
        self.assertEqual(p.policy.successful_decode_tokens,2)
        self.assertEqual(p.policy.counts[(0,2)],2)
        self.assertEqual(p.policy.counts[(1,2)],2)
        self.assertFalse(p.pending)
    def test_empty_migration_plan_does_not_retire_or_republish_weights(self):
        from unittest.mock import Mock
        p=self.controller();d=p.decoder
        d.model.native_gpu_interval=16
        d.store.gpu=SimpleNamespace(slots=1,cache=SimpleNamespace(entries={(1,0):object()}))
        d.store.host=SimpleNamespace(cache=SimpleNamespace(entries={}))
        d._drain=Mock(side_effect=AssertionError('unnecessary drain'))
        d.release=Mock(side_effect=AssertionError('retired live descriptor leases'))
        d._publish=Mock(side_effect=AssertionError('unnecessary publication'))
        self.assertEqual(p.boundary(16),16)
        self.assertEqual(p.admitted,0)
        self.assertEqual(p.boundaries,1)
        for fn in (d._drain,d.release,d._publish):fn.assert_not_called()

    def test_rejects_bad_native_trace(self):
        for trace in ([1,0],[2,0,1],[3,0,1],[1,0,1,1,2,3]):
            with self.assertRaises(RuntimeError):self.controller().observe(trace)
if __name__=='__main__':unittest.main()
