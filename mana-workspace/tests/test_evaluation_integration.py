"""Lifecycle, entrypoint and resource-contract integration, no GPU required."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace
from mana.serving.service import load_profile
from mana.evaluation.protocol import load_protocol
from mana.evaluation.runner import run
from mana.evaluation.cli import run_command


class HarnessIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.config=self.root/'profile.json'
        self.raw=dict(schema_version=1,name='fixture',model=dict(family='reference',format='reference',path='.'),
            execution=dict(context=128,cpu_threads=2,prefix_cache=False),
            measurement=dict(timeout_seconds=1,warmups=0,repeats=1),
            cases=[dict(id='ppl',category='ppl',kind='likelihood',text='a b')])
        self.save()
    def save(self):
        self.config.write_text(json.dumps(self.raw),encoding='utf-8')
    def test_profile_and_harness_share_exact_resolved_settings(self):
        manager=SimpleNamespace(models=[],load=Mock())
        load_profile(manager,self.config)
        resolved=load_protocol(self.config)
        self.assertEqual(manager.load.call_args.args[1],resolved['model']['settings'])
        self.assertEqual(manager.models[0]['capabilities'],resolved['model']['capabilities'])
    def test_studio_rejects_hard_cap_instead_of_ignoring_it(self):
        self.raw['measurement']['process_limit_gib']=2;self.save()
        manager=SimpleNamespace(models=[],load=Mock())
        with self.assertRaises(ValueError):load_profile(manager,self.config)
        manager.load.assert_not_called()
    def test_timeout_records_partial_status_and_owned_cleanup(self):
        proc=Mock();proc.poll.return_value=None;proc.pid=12345;proc.returncode=-1
        proc.wait.side_effect=subprocess.TimeoutExpired('fixture',.01)
        output=self.root/'result'
        with patch('mana.evaluation.runner.source_manifest',return_value={}), \
             patch('mana.evaluation.runner.weight_manifest',return_value={}), \
             patch('mana.evaluation.runner.environment',return_value={}), \
             patch('mana.evaluation.runner.subprocess.Popen',return_value=proc), \
             patch('mana.evaluation.runner.time.monotonic',side_effect=[0,2]), \
             patch('mana.evaluation.runner.cleanup') as cleanup:
            self.assertEqual(run(self.config,output),2)
        cleanup.assert_called_once_with(proc,output/'ownership.json')
        state=json.loads((output/'supervisor.json').read_text())
        self.assertEqual(state['status'],'timeout')
        self.assertTrue((output/'report.md').exists())
    def test_existing_results_are_never_overwritten(self):
        target=self.root/'old';target.mkdir();(target/'result.json').write_text('original')
        with self.assertRaises(FileExistsError):run(self.config,target)
        self.assertEqual((target/'result.json').read_text(),'original')
    def test_check_does_not_compare_failed_candidate(self):
        args=SimpleNamespace(command='check',config=str(self.config),baseline='old',output=str(self.root/'candidate'))
        with patch('mana.evaluation.runner.run',return_value=2), \
             patch('mana.evaluation.compare.load_run',return_value={}), \
             patch('mana.evaluation.compare.compare_paths') as comparison:
            self.assertEqual(run_command(args),2)
        comparison.assert_not_called()
        data=json.loads((Path(args.output)/'comparison.json').read_text())
        self.assertEqual(data['status'],'not_comparable')
    def test_matrix_continues_other_models_and_returns_failure(self):
        args=SimpleNamespace(command='matrix',configs=[str(self.config),str(self.config)],output=str(self.root/'matrix'))
        with patch('mana.evaluation.runner.run',side_effect=[2,0]) as runner:
            self.assertEqual(run_command(args),2)
            self.assertEqual(runner.call_count,2)
        rows=json.loads((Path(args.output)/'matrix.json').read_text())
        self.assertEqual([r['exit_code'] for r in rows],[2,0])


if __name__=='__main__':unittest.main()
