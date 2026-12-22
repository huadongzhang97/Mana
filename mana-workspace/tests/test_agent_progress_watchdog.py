from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from mana.agent.control import ExecutionClock
from mana.agent.desktop_tools import DesktopTools, _same_view
from mana_engine.backends.deepseek41.runtime import DeepSeek41Model


class ProgressTests(unittest.TestCase):
    def test_cli_supervises_advancing_child_receipts(self):
        from mana.agent.cli import supervise
        from mana.agent.processes import ProcessTree
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'run'
            config=dict(output=str(out),workspace=folder,task='fixture',timeout=2,timeout_mode='idle')
            script="""from pathlib import Path
import json,sys,time
out=Path(sys.argv[1])
child=out/'subagents'/'one'
child.mkdir(parents=True)
with (child/'events.jsonl').open('w') as stream:
    for n in range(1,8):
        print(json.dumps(dict(event='model_progress',phase='prefill',completed_tokens=n)),file=stream,flush=True)
        time.sleep(.45)
(out/'result.json').write_text(json.dumps(dict(status='completed')))
"""
            def worker(module,payload,stdout,stderr):
                return ProcessTree('mana.agent.command_worker',dict(argv=[sys.executable,'-c',script,str(out)],cwd=folder),stdout,stderr)
            with patch('mana.agent.cli.ProcessTree',side_effect=worker), patch('mana.evaluation.provenance.source_manifest',return_value={}):
                self.assertEqual(supervise(config),0)

    def test_workspace_default_advances_while_explicit_cap_and_stalled_counter_expire(self):
        from mana.agent.service import AgentService, WorkspaceEngine
        from test_agent_product import FakeManager
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            manager=FakeManager(root/'model',[])
            manager.current['capabilities']['agent_timeout_seconds']=1
            service=AgentService(manager,root/'sessions',[root])
            advancing=True
            def generate(engine,messages,tokens,definitions,on_token=None,on_progress=None):
                for n in range(1,18):
                    time.sleep(.1)
                    on_progress(dict(phase='prefill',completed_tokens=n if advancing else 1,input_tokens=20))
                return dict(text='done',output_includes_eos=True,output_tokens=1)
            try:
                with patch.object(WorkspaceEngine,'generate_tools',generate), patch('mana.evaluation.provenance.source_manifest',return_value={}):
                    for advancing,overrides,expected in [(True,{},'completed'),(True,{'timeout':1},'timeout'),(False,{},'timeout')]:
                        row=service.submit(dict(task='Answer briefly.',protocol='native',**overrides))
                        self.assertEqual(row['options']['timeout_mode'],'total' if overrides else 'idle')
                        end=time.monotonic()+12
                        while row['status'] in ('queued','running') and time.monotonic()<end:
                            time.sleep(.05)
                            row=service.read(row['id'])
                        self.assertEqual(row['status'],expected,row.get('result'))
                        self.assertIsNotNone(manager.current)
                        if expected=='timeout':
                            self.assertIn('active time limit' if overrides else 'No new execution progress',row['result']['error'])
            finally:
                service.close()

    def test_prefill_beyond_total_wait_and_duplicate_counters(self):
        now = [0.]
        idle = dict(timeout=900, timeout_mode='idle')
        with patch('mana.agent.control.time.monotonic', side_effect=lambda: now[0]):
            clock = ExecutionClock()
            for i in range(1, 5):
                now[0] += 450
                self.assertGreater(clock.remaining(idle), 0)
                clock.observe(dict(event='model_progress', phase='target-prefill', completed_tokens=i*100))
            self.assertLess(clock.remaining(dict(timeout=900)), 0)
            clock.waiting(True)
            now[0] += 3600
            clock.waiting(False)
            self.assertEqual(clock.remaining(idle), 900)
            for count in (400, 0, 400):
                now[0] += 300
                clock.observe(dict(event='model_progress', phase='prefill', completed_tokens=count))
                clock.observe(dict(event='tool_result', result=dict(ok=False)))
            self.assertEqual(clock.remaining(idle), 0)
            self.assertEqual(clock.seconds(), (2700, 3600))

    def test_independent_child_and_summary_progress(self):
        now = [0.]
        with patch('mana.agent.control.time.monotonic', side_effect=lambda: now[0]):
            clock = ExecutionClock()
            config = dict(timeout_mode='idle', timeout=10)
            clock.observe(dict(event='model_progress', received_characters=500), 'parent')
            now[0] = 8
            clock.observe(dict(event='model_progress', received_characters=2), 'child')
            now[0] = 16
            clock.observe(dict(event='context_summary_start'), 'parent')
            clock.observe(dict(event='model_progress', received_characters=1), 'parent')
            now[0] = 25
            self.assertEqual(clock.remaining(config), 1)

    def test_native_generation_extends_only_on_advancing_events_and_preserves_ownership(self):
        model = object.__new__(DeepSeek41Model)
        model.timeout = 10
        model._generating = True
        clock = [0.]
        events = iter([(8, 'progress', 20), (16, 'progress', 40), (24, 'token', 0),
                       (32, 'progress', 40), (35, 'progress', 40), (36, 'result', 0)])
        class Events:
            def get(self, timeout):
                clock[0], kind, count = next(events)
                return dict(event=kind, completed_tokens=count)
        model.events = Events()
        with tempfile.TemporaryDirectory() as folder, patch('mana_engine.backends.deepseek41.runtime.time.monotonic', side_effect=lambda: clock[0]):
            model.cancel_marker = Path(folder)/'stop'
            reader = model._events()
            for _ in range(5):
                self.assertFalse(model.cancel_marker.exists())
                next(reader)
            self.assertEqual(next(reader)['event'], 'cancelled')
            self.assertTrue(model.cancel_marker.exists())

    def test_desktop_retry_is_bound_to_the_operation_and_observed_content(self):
        tools = DesktopTools()
        signature = dict(title='Example', focused=True, controls=(), related=(), pixels='a', text='Total 10')
        state = dict(observation='one', options=dict(window='w'), signature=signature, thumbnail=bytes(96))
        tools._desktop_stall = (tools._input_key('press', dict(key='Escape')), 2, state)
        tools._desktop_state = dict(state, observation='fresh')
        args = dict(key='Escape', observation='fresh')
        self.assertTrue(tools.blocked_desktop_retry('desktop_press', args))
        self.assertFalse(tools.blocked_desktop_retry('desktop_press', dict(args,key='Tab')))
        tools._desktop_state = dict(state, observation='fresh', signature=dict(signature,pixels='b',text='Total 11'))
        self.assertFalse(tools.blocked_desktop_retry('desktop_press', args))
        self.assertFalse(_same_view(state, dict(state,options=dict(window='other'))))
