import unittest


class StatefulGraphTest(unittest.TestCase):
    def test_warmup_rollback_replay_and_reset(self):
        from mana_engine.core.weight_runtime import load_torch
        t = load_torch()
        if not t.cuda.is_available():
            self.skipTest('CUDA required')
        from mana_engine.backends.shared.stateful_decode_graph import StatefulCudaGraphSegment
        with t.inference_mode():
            state = t.tensor([3., 7.], device='cuda')
            x = t.tensor([2., 4.], device='cuda')
            def step(value):
                state.mul_(.75).add_(value)
                return state.square()
            graph = StatefulCudaGraphSegment(t, step, [state], warmup=4)
            try:
                expected = state.clone()
                for i in range(8):
                    if i == 4:
                        state.zero_()
                        expected.zero_()
                    expected = expected*.75+x
                    actual = graph(x)
                    t.testing.assert_close(state, expected, rtol=0, atol=0)
                    t.testing.assert_close(actual, expected.square(), rtol=0, atol=0)
                    x.add_(.125)
                self.assertEqual(graph.capture_count, 1)
            finally:
                graph.close()


if __name__=='__main__':
    unittest.main()
