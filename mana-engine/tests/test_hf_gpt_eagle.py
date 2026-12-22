"""Cold-fault ownership and committed-history ordering without GPU allocations."""
import ctypes as C
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from mana_engine.backends.gpt_oss.hf_gpt_eagle import NativeEagle


class EagleFaultTests(unittest.TestCase):
    def test_forward_rejects_reentry_before_touching_target_state(self):
        from mana_engine.backends.gpt_oss.gpt_eagle import GptEagleModel
        model=GptEagleModel.__new__(GptEagleModel)
        model.eagle=SimpleNamespace(active=True)
        with self.assertRaisesRegex(RuntimeError,'owns the model'):
            model.forward([1])

    def make(self, fail_commit=False, fail_load=False):
        events=[]
        engine=NativeEagle.__new__(NativeEagle)
        engine.demand_calls=engine.fault_committed_tokens=0
        engine.callback_error=None
        old=SimpleNamespace(close=lambda:events.append('close_old'))
        engine.epoch=old
        def commit():
            events.append('commit')
            if fail_commit:raise RuntimeError('commit failed')
            return 3
        def load(key):
            events.append(('load',key))
            if fail_load and key[1]==2:raise MemoryError('no unleased capacity')
            return SimpleNamespace(close=lambda:events.append(('release',key)))
        engine._commit_ready=commit
        engine.store=SimpleNamespace(_acquire_host=load,get_cpu_executor=lambda:None)
        table=C.c_uint64*9
        new=SimpleNamespace(cpu_table=table(*range(1,10)),gpu_table=table(*range(11,20)))
        cpu,gpu=table(),table()
        return engine,old,new,events,cpu,gpu

    def test_commit_precedes_pointer_retirement_and_admission(self):
        engine,old,new,events,cpu,gpu=self.make()
        with patch('mana_engine.backends.gpt_oss.hf_gpt_eagle.ResidentEpoch',return_value=new):
            self.assertEqual(engine._demand(4,(C.c_int64*2)(1,2),2,cpu,gpu,None),0)
        self.assertEqual(events[:4],['commit','close_old',('load',(4,1)),('load',(4,2))])
        self.assertEqual(list(cpu),list(range(1,10)))
        self.assertEqual(list(gpu),list(range(11,20)))
        self.assertIs(engine.epoch,new)
        self.assertEqual(engine.fault_committed_tokens,3)

    def test_failed_history_commit_keeps_old_pointer_owners(self):
        engine,old,new,events,cpu,gpu=self.make(fail_commit=True)
        self.assertEqual(engine._demand(0,(C.c_int64*1)(1),1,cpu,gpu,None),1)
        self.assertIs(engine.epoch,old)
        self.assertEqual(events,['commit'])
        self.assertIsInstance(engine.callback_error,RuntimeError)
        self.assertEqual(list(cpu),[0]*9)

    def test_failed_load_releases_partial_leases_and_does_not_publish(self):
        engine,old,new,events,cpu,gpu=self.make(fail_load=True)
        self.assertEqual(engine._demand(0,(C.c_int64*2)(1,2),2,cpu,gpu,None),1)
        self.assertIsNone(engine.epoch)
        self.assertIn(('release',(0,1)),events)
        self.assertIsInstance(engine.callback_error,MemoryError)
        self.assertEqual(list(cpu),[0]*9)


if __name__=='__main__':unittest.main()
