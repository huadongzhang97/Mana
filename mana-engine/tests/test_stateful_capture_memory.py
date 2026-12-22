import unittest

class StatefulCaptureMemoryTests(unittest.TestCase):
    def test_capture_outputs_without_committing_state_then_real_replay(self):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.stateful_decode_graph import StatefulCudaGraphSegment
        t=load_torch()
        if not t.cuda.is_available():self.skipTest('CUDA required')
        state=t.tensor([3.,7.],device='cuda');x=t.tensor([2.,4.],device='cuda');original=state.clone()
        def step(value):
            state.mul_(.75).add_(value)
            return state.square()
        graph=StatefulCudaGraphSegment(t,step,[state],warmup=4,commit_first_replay=False)
        try:
            expected=original*.75+x
            result=graph(x)
            t.testing.assert_close(state,original,rtol=0,atol=0)
            t.testing.assert_close(result,expected.square(),rtol=0,atol=0)
            result=graph(x)
            t.testing.assert_close(state,expected,rtol=0,atol=0)
            t.testing.assert_close(result,expected.square(),rtol=0,atol=0)
        finally:graph.close()

    def test_warmup_failure_restores_original_state(self):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.stateful_decode_graph import StatefulCudaGraphSegment
        t=load_torch()
        if not t.cuda.is_available():self.skipTest('CUDA required')
        state=t.full((4096,),3.,device='cuda');x=t.ones_like(state);original=state.clone()
        def fail(value):
            state.add_(value)
            raise RuntimeError('injected warmup failure')
        graph=StatefulCudaGraphSegment(t,fail,[state],commit_first_replay=False)
        try:
            with self.assertRaisesRegex(RuntimeError,'injected warmup failure'):graph(x)
            t.testing.assert_close(state,original,rtol=0,atol=0)
        finally:graph.close()

if __name__=='__main__':unittest.main()
