"""A failed context exits only the isolated child and publishes one fatal event."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


class WorkerFatalTests(unittest.TestCase):
    def test_cuda_failure_exits_isolated_worker(self):
        program = """
import json, sys
from unittest.mock import patch
from types import SimpleNamespace
from mana.serving import worker

def fail(*args, **kw):
    raise RuntimeError("CUDA error: an illegal memory access was encountered")

engine = SimpleNamespace(model=SimpleNamespace(cuda_failed=True), generate=fail,
                         protocol_prefix=lambda *a, **kw: '')
def run(self, open_engine, serve):
    serve(engine, [dict(messages=[], max_tokens=1)])
    raise AssertionError("returned to a failed device")
with patch.object(worker, 'Path', lambda _: SimpleNamespace(read_text=lambda **kw: '{"family":"minimax"}')), \\
        patch.object(worker.WindowSession, 'run', run):
    sys.argv = ['worker', 'unused']
    worker.main()
"""
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).resolve().parents[1]),
                                             env.get('PYTHONPATH', '')])
        child = subprocess.run([sys.executable, '-B', '-c', program], env=env,
                               capture_output=True, encoding='utf-8', timeout=30)
        self.assertEqual(child.returncode, 70, child.stderr)
        events = [json.loads(line) for line in child.stdout.splitlines()]
        self.assertEqual([event['event'] for event in events], ['loading', 'fatal'])
        self.assertEqual(events[-1]['code'], 'cuda_context_failed')
        self.assertIn('illegal memory access', child.stderr)
