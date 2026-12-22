"""A queued GPU tensor must not release weight ownership before completion."""
from types import SimpleNamespace
import unittest

from mana_engine.core.execution import CudaCompletion, WeightLease, submit_expert


class EventCompletionTests(unittest.TestCase):
    def test_timeout_keeps_weights_and_inputs_owned(self):
        class Event:
            ready=False
            def record(self,stream):pass
            def query(self):return self.ready
            def synchronize(self):self.ready=True
        event=Event();fake=SimpleNamespace(cuda=SimpleNamespace(Event=lambda:event,current_stream=lambda:None))
        class Executor:
            def supports(self,*args):return True
            def submit(self,*args):return CudaCompletion(fake,'queued tensor')
        released=[];lease=WeightLease('weight bytes',lambda:released.append(True));inputs=object()
        ticket=submit_expert(Executor(),None,lease,inputs,'cuda')
        self.assertFalse(ticket.completion.done())
        with self.assertRaises(TimeoutError):ticket.result(timeout=0)
        self.assertEqual(released,[]);self.assertIs(ticket.inputs,inputs)
        with self.assertRaises(RuntimeError):lease.close()
        self.assertEqual(ticket.result(),'queued tensor')
        self.assertEqual(released,[True]);self.assertIsNone(ticket.inputs)
        ticket.close();self.assertEqual(released,[True])


if __name__=='__main__':unittest.main()
