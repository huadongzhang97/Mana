"""Persistent CPU workers must preserve original FP8/MXFP4 FFN arithmetic."""
from mana_engine.layout import native_artifact_path, project_path
import os
import sys
import unittest
from pathlib import Path


class TeamFormatsTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'linux', 'Linux per-thread CPU affinity')
    def test_physical_pinning_respects_allowed_cores_and_restores_caller(self):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        if not native_artifact_path('build/hf/hf_cpu_team.dll').is_file():
            self.skipTest('native CPU team library required')
        original = os.sched_getaffinity(0)
        groups = {}
        for cpu in sorted(original):
            siblings = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
            groups.setdefault(siblings.read_text().strip(), []).append(cpu)
        if len(groups) < 2:
            self.skipTest('two allowed physical cores required')
        first, second = list(groups.values())[:2]
        # Leave the SMT siblings of the first core available; the worker must pick the second core.
        allowed = set(first + [second[-1]])
        t = load_torch()
        x = t.ones((1, 32), dtype=t.bfloat16)
        payload = {}
        for name, rows in [('gate_up_proj', 64), ('down_proj', 32)]:
            payload[name+'_blocks'] = t.full((rows, 16), 17, dtype=t.uint8)
            payload[name+'_scales'] = t.full((rows, 1), 125, dtype=t.uint8)
        team = HFCpuExperts(t, threads=2, execution='team')
        try:
            expected = team.compute(x, [payload], 'gpt_oss')
            self.assertEqual(team.lib.hf_cpu_team_configure(1, 1, 1, 64), 0)
            os.sched_setaffinity(0, {first[0]})
            with self.assertRaises(RuntimeError):
                team.compute(x, [payload], 'gpt_oss')
            self.assertEqual(os.sched_getaffinity(0), {first[0]})
            os.sched_setaffinity(0, allowed)
            task_dir = Path('/proc/self/task')
            before = set(task_dir.iterdir())
            actual = team.compute(x, [payload], 'gpt_oss')
            self.assertEqual(os.sched_getaffinity(0), allowed)
            worker_masks = [os.sched_getaffinity(int(p.name)) for p in set(task_dir.iterdir()) - before]
            self.assertIn({second[-1]}, worker_masks)
            t.testing.assert_close(actual, expected, rtol=0, atol=0)
        finally:
            os.sched_setaffinity(0, original)
            team.close()

    def test_encodings_architectures_and_thread_counts(self):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        t = load_torch()
        if not (native_artifact_path('build/hf/hf_cpu_team.dll')).exists():
            self.skipTest('native CPU team DLL required')
        t.manual_seed(20261020)
        h, m = 160, 128
        reference = HFCpuExperts(t, threads=2)
        try:
            for bits in (4, 8):
                for arch in ('gpt_oss', 'mimo_v2', 'glm5_next', 'minimax_m2'):
                    if bits==8 and arch=='gpt_oss':
                        continue
                    payloads=[]
                    for expert in range(3):
                        p={}
                        roles=(('gate_up_proj',2*m,h),('down_proj',h,m)) if arch=='gpt_oss' else (
                            ('gate_proj',m,h),('up_proj',m,h),('down_proj',h,m))
                        for name, rows, cols in roles:
                            if bits==4:
                                p[name+'_blocks']=t.randint(0,256,(rows,cols//2),dtype=t.uint8)
                                p[name+'_scales']=t.randint(121,125,(rows,cols//32),dtype=t.uint8)
                            else:
                                p[name+'.weight']=(t.randn(rows,cols)*.2).to(t.float8_e4m3fn)
                                p[name+'.weight_scale_inv']=t.rand((rows+127)//128,(cols+127)//128)*.4+.1
                        payloads.append(p)
                    x=(t.randn(1,h)*.4).bfloat16()
                    expected=reference.compute(x,payloads,arch)
                    for threads in (1,4,16):
                        team=HFCpuExperts(t,threads=threads,execution='team')
                        try:
                            for _ in range(3):
                                actual=team.compute(x,payloads,arch)
                                t.testing.assert_close(actual,expected,rtol=0,atol=0)
                            self.assertEqual(team.team_stats()['reference_fallback_calls'],0)
                        finally:
                            team.close()
        finally:
            reference.close()


if __name__=='__main__':
    unittest.main()
