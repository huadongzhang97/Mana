"""Crash boundaries, independent delivery checks and UI approval scoping."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from mana.agent.completion import Completion
from mana.agent.deliverables import output_versions, workspace_delivery
from mana.agent.extended_tools import AgentTools
from mana.agent.observations import ReadProgress
from mana.agent.runtime import run_task
from mana.agent.state import uncertain_effect
from mana.agent.storage import write_json
from test_agent_closeout import ScriptedEngine, frame


class ReleaseSafety(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / 'log'
        self.out.mkdir()
        self.cfg = dict(workspace=str(self.root), task='Save result.txt in the workspace.',
                        permission_mode='workspace', max_steps=6, max_tokens=256, subagents_enabled=False)
        self.tools = AgentTools(self.cfg,self.out)
        self.addCleanup(self.tools.close)

    def test_empty_or_old_file_cannot_prove_delivery(self):
        task='Save the verified receipt ID in result.txt in the workspace.'
        path=self.root/'result.txt'
        path.write_text('old')
        old=output_versions(task,self.tools)
        self.assertIn('result.txt',old)
        self.assertTrue(workspace_delivery(task,self.tools,old))
        path.write_text('')
        self.assertTrue(workspace_delivery(task,self.tools,old))
        path.write_text('delivered')
        self.assertEqual([],workspace_delivery(task,self.tools,old))

    def test_ambiguous_mutation_stops_followup_calls_even_in_same_turn(self):
        def lose_result(call):
            (self.root/'result.txt').write_text('one')
            raise BrokenPipeError('lost acknowledgement')
        self.tools.execute=Mock(side_effect=lose_result)
        item=frame('native','create_file',path='result.txt',content='one')
        r=run_task(ScriptedEngine('native',[item+'\n'+item,'Done.']),self.cfg,self.tools,self.out)
        self.assertEqual(self.tools.execute.call_count,1)
        self.assertEqual(r['status'],'incomplete',r)
        self.assertIn('unknown',r['error'])
        self.assertEqual(r['tool_calls'],2)
        self.assertEqual(json.loads((self.out/'checkpoint.json').read_text())['uncertain_effect'],'create_file')

    def recovery(self, committed, approval=None):
        old=self.root/'old'
        call=dict(id='call_1', type='function', function=dict(name='create_file',arguments=dict(path='result.txt',content='ok')))
        task=self.cfg['task']
        write_json(old/'checkpoint.json',dict(messages=[dict(role='system',content='s'),
            dict(role='user',content=task),dict(role='assistant',content='',tool_calls=[call])],
            completion=Completion(task).checkpoint(),measure_task=task,delivery_start={}))
        (self.root/'result.txt').write_text('ok')
        write_json(old/'calls/call_1.json',dict(call=call,status='completed' if committed else 'started',result=dict(ok=True)))
        if approval:
            write_json(old/'interaction.json',dict(kind='approval',status='cancelled',
                       payload=dict(tool='create_file',call_id=approval,arguments=call['function']['arguments'])))
            from mana.agent.state import recover_history
            messages, _ = recover_history(old)
            return json.loads(messages[-1]['content'])
        cfg=dict(self.cfg,task='Continue',resume_from=str(old))
        self.tools.execute=Mock(side_effect=AssertionError('must not replay'))
        result=run_task(ScriptedEngine('native',['Done.']),cfg,self.tools,self.out)
        self.tools.execute.assert_not_called()
        return result

    def test_crash_after_commit_folds_missing_receipt_into_state(self):
        self.assertEqual(self.recovery(True)['status'],'completed')
        state=json.loads((self.out/'checkpoint.json').read_text())
        self.assertIn('edit',state['completion']['actions'])

    def test_crash_at_unknown_point_cannot_report_completion(self):
        self.assertEqual(self.recovery(False)['status'],'incomplete')

    def test_cancelled_approval_only_proves_non_dispatch_for_the_exact_call(self):
        self.assertTrue(self.recovery(False,'call_other')['outcome_unknown'])
        self.assertTrue(self.recovery(False,'call_1')['skipped'])

    def test_only_operator_declared_reads_exempt_from_unknown_write_stop(self):
        self.tools.extensions={'mcp_servers':{'test':{'read_only_tools':['read']}}}
        for name in ('read','modify'):
            self.assertEqual(uncertain_effect('mcp_call',dict(server='test',tool=name),
                             dict(outcome_unknown=True),self.tools),name!='read')

    def test_edit_window_grant_does_not_silently_confirm_file_picker(self):
        t=self.tools
        t._desktop_windows={'a','b'}
        t._desktop_parents={'b':'a'}
        t.device_grants.add(('desktop',0,('window','a')))
        t._desktop_state=dict(observation='v',options=dict(window='b'),
                              save_picker=dict(filename_control='field'))
        args=dict(observation='v',key='Enter')
        self.assertTrue(t.device_approval('desktop_press',args))
        self.assertTrue(t.device_approval('desktop_type',dict(observation='v',text='x',submit=True)))
        self.assertFalse(t.device_approval('desktop_press',dict(args,key='Escape')))
        t._desktop_state.pop('save_picker')
        self.assertFalse(t.device_approval('desktop_press',args))

    def test_browser_refresh_ids_are_not_progress(self):
        p=ReadProgress()
        for i,text in enumerate(('one','one','two','two'),1):
            r=dict(ok=True,url='page',elements=[dict(ref=str(i),label=text)])
            self.assertEqual(p.finish_round([p.record(i,'browser_snapshot',{},r)]),i%2==0)

    def test_deleting_search_text_does_not_delete_records(self):
        c=Completion('Delete the selected records in the window.')
        view=dict(observation='a',window='w',focused=True,focused_control=dict(role='Edit'))
        c.record('desktop_type',dict(text='query'),dict(ok=True,after=view))
        c.record('desktop_press',dict(key='Backspace'),dict(ok=True,after=view))
        self.assertTrue(c.remaining([],answer='Done.')[1])

    def test_plan_reconciliation_uses_no_duplicate_write(self):
        todo=[dict(step='Write result',status='in_progress')]
        done=[dict(step='Write result',status='completed')]
        steps=[frame('native','update_plan',steps=todo),
               frame('native','create_file',path='result.txt',content='ok'),'Done.',
               frame('native','update_plan',steps=done),'Done.']
        result=run_task(ScriptedEngine('native',steps),self.cfg,self.tools,self.out)
        self.assertEqual(result['status'],'completed',result)
        turn=json.loads((self.out/'turn-004.json').read_text())
        self.assertNotIn('create_file',[x['function']['name'] for x in turn['tools']])
        self.assertEqual(len(result['changes']),1)
