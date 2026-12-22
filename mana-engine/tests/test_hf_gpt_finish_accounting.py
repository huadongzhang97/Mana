"""Committed storage-hit accounting is separate from attempted execution work."""
import ctypes
from types import SimpleNamespace
import unittest

from mana_engine.backends.gpt_oss.hf_gpt_native import GptNativePipeline


class GptFinishStorageTests(unittest.TestCase):
    def pipeline(self, status=0):
        p = GptNativePipeline(SimpleNamespace(store=SimpleNamespace(), torch=None))
        p.ctx = ctypes.c_void_p(123)
        p.active = True
        p.stream = SimpleNamespace(cuda_stream=0)
        p._signature = (2, 6, 64, 64, 4, 2)
        p._next_layer = 2
        recorded = []
        p.epoch = SimpleNamespace(gpu_keys={(0, 0), (1, 0)},
                                  record_success=recorded.append)
        def end(ctx, stream, output):
            r = output._obj
            r.status, r.jobs, r.cpu_experts, r.gpu_experts, r.cpu_ns = status, 2, 8, 4, 1000
            return 0
        def routes(ctx, output):
            output[:] = (0, 1, 2, 3)*2
            return 0
        p.dll = SimpleNamespace(gpt_native_end=end, gpt_native_get_routes=routes)
        return p, recorded

    def test_success_storage_hits_follow_committed_routes_not_attempt_counters(self):
        p, recorded = self.pipeline()
        result = p.finish()
        self.assertEqual(result['status'], 0)
        self.assertEqual(len(recorded), 1)
        self.assertEqual(p._counters['native_cpu_hits'], 6)
        self.assertEqual(p._counters['native_gpu_hits'], 2)
        self.assertEqual(p._counters['native_cpu_experts'], 8)
        self.assertEqual(p._counters['native_gpu_experts'], 4)

    def test_fault_does_not_commit_attempted_storage_hits(self):
        p, recorded = self.pipeline(status=1)
        p.finish()
        self.assertEqual(recorded, [])
        self.assertEqual(p._counters['native_cpu_hits'], 0)
        self.assertEqual(p._counters['native_gpu_hits'], 0)
        self.assertEqual(p._counters['native_fault_tokens'], 1)


if __name__ == '__main__':
    unittest.main()
