"""Cross-family execution, continuation and admission checks for Agent closeout."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from mana.agent.extended_tools import AgentTools
from mana.agent.runtime import run_task
from mana.agent.observations import ReadProgress
from mana.agent.completion import derived_fields, explain_measures, measure_question
from mana.agent.native_protocols import PROTOCOLS,native_messages
from mana.agent.limits import validate_limits
from mana.agent.service import AgentService
from mana.agent.storage import write_json
from test_agent_product import FakeManager


def frame(protocol,tool_name,**args):
    if protocol=='harmony':
        return json.dumps(dict(tool_calls=[dict(name=tool_name,arguments=args)]))
    if protocol in ('native','mimo'):
        return '<tool_call>'+json.dumps(dict(name=tool_name,arguments=args))+'</tool_call>'
    if protocol=='glm':
        params=''.join('<arg_key>'+k+'</arg_key><arg_value>'+v+'</arg_value>' for k,v in args.items())
        return '<tool_call>'+tool_name+params+'</tool_call>'
    prefix='｜DSML｜ ' if protocol=='dsml41' else '｜DSML｜' if protocol=='dsml' else ''
    outer=prefix+('calls' if protocol=='dsml41' else 'tool_calls') if prefix else 'minimax:tool_call'
    params=''.join('<'+prefix+'parameter name="'+k+'"'+(' string="true"' if prefix else '')+'>'+v+'</'+prefix+'parameter>' for k,v in args.items())
    return '<'+outer+'><'+prefix+'invoke name="'+tool_name+'">'+params+'</'+prefix+'invoke></'+outer+'>'


class ScriptedEngine:
    supports_agent_stream=False
    def __init__(self,protocol,responses):self.protocol=protocol;self.responses=iter(responses)
    def generate_tools(self,messages,tokens,definitions):
        native_messages(messages,self.protocol)  # Every tool result must remain paired.
        return dict(text=next(self.responses),agent_protocol=self.protocol,output_tokens=10,finish_reason='stop')


class CloseoutTests(unittest.TestCase):
    def test_new_readback_after_fix_gets_its_own_remaining_round(self):
        with tempfile.TemporaryDirectory() as directory:
            work=Path(directory); out=work/'trace'; out.mkdir()
            cfg=dict(workspace=str(work),task='Complete the requested changes.',permission_mode='workspace',
                     max_steps=6,max_tokens=256,subagents_enabled=False)
            engine=ScriptedEngine('native',['Done.',frame('native','create_file',path='one',content='one'),'Done.',
                                           frame('native','read_file',path='one'),'Done.'])
            def remaining(self, plan, verify=False, answer=''):
                if not (work/'one').exists(): return 'incomplete',['Apply the required mode']
                traces=(out/'events.jsonl').read_text(encoding='utf8')
                if '"read_file"' not in traces: return 'incomplete',['Read back the stored value']
                return 'completed',[]
            with patch('mana.agent.runtime.Completion.remaining',remaining):
                result=run_task(engine,cfg,AgentTools(cfg,out),out)
            self.assertEqual(result['status'],'completed',result.get('error'))
            self.assertEqual(result['steps'],5)

    def test_window_inspection_and_workspace_output_are_separate_actions(self):
        from mana.agent.completion import requirements
        from mana.agent.deliverables import workspace_delivery
        from types import SimpleNamespace

        for task in ("核对两个窗口。在工作区保存 summary.json，并报告总数。",
                     "Compare two windows. Save summary.json in the workspace."):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                self.assertEqual(requirements(task), {"desktop_observe"})
                root = Path(directory)
                tools = SimpleNamespace(path=lambda name: root / name)
                (root / "wrong.json").write_text("{}")
                self.assertTrue(workspace_delivery(task, tools))
                (root / "summary.json").write_text("{}")
                self.assertEqual(workspace_delivery(task, tools), [])
        task = "在窗口点击保存文件，然后在工作区保存 summary.json。"
        self.assertTrue({"desktop_save","desktop_input"} <= requirements(task))
        self.assertEqual(workspace_delivery("How do I save summary.json in the workspace?", None), [])

    def test_fixture_requires_basis_before_writes_and_recalls_choice(self):
        task="Create sales.db with a view containing 'average_sales'."
        ask=measure_question('average_sales',task)
        self.assertIn('per order line',ask)
        self.assertIn('per calendar day',ask)
        self.assertIsNone(measure_question('average_sales',task.replace("'.","' per order line.")))
        self.assertTrue(measure_question('average_sales',"Create /tmp/sales.db with average_sales, per day or per order line?"))
        self.assertIsNone(measure_question('average_sales','建库，average_sales 按天算。'))
        self.assertEqual(derived_fields('建库并计算平均销量。'),('平均销量',))
        for name,reply,expected in [('day','Per calendar day.','completed'),('line','Per order line.','completed'),
                                    ('empty','','incomplete'),('undecided','yes','incomplete'),('cancel','取消','cancelled')]:
            with self.subTest(name=name):
                work=self.root/name;work.mkdir();out=work/'run';out.mkdir()
                cfg=dict(workspace=str(work),task=task,permission_mode='workspace',max_steps=4,max_tokens=256,
                         subagents_enabled=False)
                asked=[]
                def interact(kind,payload):
                    self.assertEqual(kind,'question')
                    self.assertFalse((work/'artifact').exists())
                    asked.append(payload)
                    return {'answer':reply}
                engine=ScriptedEngine('native',[frame('native','create_file',path='artifact',content='test'),
                                                'average_sales = total units '+reply.lower()])
                result=run_task(engine,cfg,AgentTools(cfg,out,interact=interact),out)
                self.assertEqual(result['status'],expected,result)
                self.assertTrue(asked)
                self.assertEqual((work/'artifact').exists(),expected=='completed')
                if expected=='completed':
                    state=json.loads((out/'task-state.json').read_text(encoding='utf8'))
                    self.assertEqual(state['user_confirmed_calculation_basis']['average_sales']['answer'],reply)
                    follow=work/'next';follow.mkdir()
                    resumed=dict(cfg,task='Continue',resume_from=str(out))
                    engine=ScriptedEngine('native',['average_sales = total units '+reply.lower()])
                    result=run_task(engine,resumed,AgentTools(resumed,follow),follow)
                    self.assertEqual(result['status'],'completed',result)

    def test_explained_metric_is_not_repeated_for_paraphrased_pin(self):
        pin={'assumption.average_sales':'For each item, total units divided by the number of order lines.'}
        for body in ['**`average_sales`**：每个商品的总销量除以该商品的订单行数。',
                     '| average_sales |\n| 2.00 |\n`average_sales` = average units per order line.']:
            self.assertEqual(explain_measures(('average_sales',),pin,body,'Create a DB.'),(body,[]))
        bare='| average_sales |\n| 2.00 |'
        answer,missing=explain_measures(('average_sales',),pin,bare,'Create a DB.')
        self.assertFalse(missing)
        self.assertEqual(answer.count(pin['assumption.average_sales']),1)

    def test_completed_plan_closes_data_tools_but_can_reopen_a_specific_check(self):
        filename=self.root/'report.txt';filename.write_text('verified')
        initial=[{'step':'Check report','status':'in_progress'}]
        done=[dict(initial[0],status='completed')]
        fresh=done+[{'step':'Inspect trailing newline','status':'in_progress'}]
        for item,finish in [('same',False),('additional',True)]:
            out=self.root/item;out.mkdir()
            plan=lambda rows:frame('native','update_plan',steps=rows)
            read=frame('native','read_file',path='report.txt')
            turns=[plan(initial),read,plan(done),plan(fresh if finish else initial)]
            if finish:turns += [read,plan([dict(x,status='completed') for x in fresh])]
            turns+=['Verified.']
            cfg=dict(workspace=str(self.root),task='Check my report.',permission_mode='workspace',
                     max_steps=12,max_tokens=256,subagents_enabled=False)
            result=run_task(ScriptedEngine('native',turns),cfg,AgentTools(cfg,out),out)
            self.assertEqual(result['status'],'completed',result)
            def offered(step):
                turn=json.loads((out/('turn-%03d.json'%step)).read_text())
                return {d['function']['name'] for d in turn['tools']}
            self.assertNotIn('read_file',offered(4))
            self.assertEqual('read_file' in offered(5),finish)

    def test_named_derived_measure_requires_a_visible_definition(self):
        task="Create a report with the field 'conversion_rate' defined as completed visits divided by all visits."
        self.assertEqual(derived_fields(task),('conversion_rate',))
        self.assertFalse(derived_fields("Read the saved 'conversion_rate' from the report."))
        self.assertFalse(derived_fields('Create an inventory table.'))
        bare='| conversion_rate |\n| 0.75 |'
        statement='conversion_rate = completed visits divided by all visits.'
        pin=frame('native','pin_context',key='assumption.conversion_rate',
                  text='Completed visits divided by all visits.')
        for i,turns,status in [(1,[bare,statement],'completed'),(2,[bare,bare],'incomplete'),
                               (3,[pin,bare],'completed')]:
            out=self.root/str(i);out.mkdir()
            cfg=dict(workspace=str(self.root),task=task,permission_mode='workspace',
                     max_steps=6,max_tokens=256,subagents_enabled=False)
            result=run_task(ScriptedEngine('native',turns),cfg,AgentTools(cfg,out),out)
            self.assertEqual(result['status'],status,result)
            if status=='completed':
                self.assertIn('divided by all visits',result['final_answer'])
                self.assertIn('divided by all visits',json.loads((out/'messages.json').read_text(encoding='utf8'))[-1]['content'])
        self.assertEqual(explain_measures(('conversion_rate',),{},'conversion_rate: 2.5%',task)[1],['conversion_rate'])

    def test_unchanged_readbacks_lead_to_closeout_or_honest_stop(self):
        (self.root/'data.txt').write_text('four items')
        read=frame('native','read_file',path='data.txt')
        for suffix,task,turns,status,steps in [
            ('finish','Summarize the items',[read,read,'Assuming a box is one unit, the count is four.'],'completed',3),
            ('loop','Summarize the items',[read]*6,'incomplete',4),
            ('poll','Monitor the items repeatedly',[read]*4+['four items'],'completed',5),
        ]:
            with self.subTest(task=task,suffix=suffix):
                out=self.root/suffix;out.mkdir()
                cfg=dict(workspace=str(self.root),task=task,permission_mode='read-only',
                         max_steps=10,max_tokens=256,subagents_enabled=False)
                result=run_task(ScriptedEngine('native',turns),cfg,AgentTools(cfg,out),out)
                self.assertEqual((result['status'],result['steps']),(status,steps),result)
                events=[json.loads(s) for s in (out/'events.jsonl').read_text().splitlines()]
                self.assertEqual(any(e['event']=='repeated_readback' for e in events),suffix!='poll')
                if suffix=='finish':
                    messages=json.loads((out/'turn-003.json').read_text())['messages']
                    self.assertTrue(any(m.get('mana_internal') and 'ask the user' in m['content'] for m in messages))

    def test_recombined_database_reads_respect_changes_and_scope(self):
        checks=ReadProgress()
        def run(step,query,output,db='example.db'):
            body="import sqlite3; c=sqlite3.connect("+repr(db)+").cursor(); "
            for q in query:
                body+='c.execute('+repr(q)+'); print(c.fetchall()); '
            return checks.record(step,'exec_command',dict(argv=['python','-c',body]),
                                 dict(ok=True,exit_code=0,output=output,truncated=False))
        one='SELECT v FROM alpha';two='SELECT v FROM beta'
        self.assertEqual(run(1,[one,two],'one\ntwo'),0)
        self.assertEqual(run(2,[two],'two'),1)
        self.assertEqual(run(3,[two],'changed'),0)
        self.assertEqual(run(4,[one],'one','other.db'),0)
        self.assertEqual(run(5,['SELECT v FROM gamma'],'one'),0)
        self.assertEqual(run(6,['UPDATE alpha SET v=1'],'one'),0)
        self.assertEqual(run(7,[one],'one'),0)
        self.assertEqual(run(8,[one],'one'),7)

    def test_new_check_in_same_batch_outweighs_duplicate(self):
        progress=ReadProgress()
        def read(step,path):
            return progress.record(step,'read_file',dict(path=path),dict(ok=True,content='same'))
        self.assertEqual(progress.finish_round([read(1,'a')]),0)
        self.assertEqual(progress.finish_round([read(2,'a')]),1)
        self.assertEqual(progress.finish_round([read(3,'a'), read(3,'b')]),0)
        self.assertEqual(progress.finish_round([read(4,'b')]),1)
        progress.record(5,'ask_user',{},dict(ok=True,answer='Use metric B.'))
        self.assertEqual(progress.finish_round([read(6,'b')]),0)

    def test_declined_shell_closes_the_turn_without_retrying_or_running_following_calls(self):
        out=self.root/'deny';out.mkdir()
        cfg=dict(workspace=str(self.root),task='Run these commands',permission_mode='ask',
                 allow_exec=True,max_steps=24,max_tokens=256,subagents_enabled=False)
        calls=[frame('native','exec_command',argv=['python','--version']),
               frame('native','create_file',path='skipped.txt',content='should be skipped')]
        asked=[]
        tools=AgentTools(cfg,out,lambda kind,p:asked.append(p['tool']) or {'approved':False})
        result=run_task(ScriptedEngine('native',[''.join(calls)]),cfg,tools,out)
        self.assertEqual(asked,['exec_command'])
        self.assertEqual((result['status'],result['steps']),('incomplete',1))
        self.assertIn('declined',result['error'])
        self.assertFalse((self.root/'skipped.txt').exists())

    def test_packaged_shell_python_uses_system_interpreter(self):
        from mana.agent.processes import user_executable
        self.assertEqual(user_executable('python'),sys.executable)
        with patch.object(sys,'frozen',True,create=True):
            self.assertEqual(user_executable('python'),'python')
            self.assertEqual(user_executable('sqlite3'),'sqlite3')

    def test_shell_search_reports_readonly_reason_and_stops_on_repeat(self):
        out=self.root/'run';out.mkdir()
        cfg=dict(workspace=str(self.root),task='Execute a script',permission_mode='read-only',
                 max_steps=24,max_tokens=256,extensions={'desktop':True,'browser':{'allow_public':True}})
        calls=[frame('native','search_tools',query=query) for query in ('exec_command','terminal')]
        result=run_task(ScriptedEngine('native',calls),cfg,AgentTools(cfg,out),out)
        self.assertEqual((result['status'],result['steps']),('incomplete',2),result)
        self.assertIn('read-only',result['error'])
        self.assertEqual(result['final_answer'],'')

    def test_repeated_empty_search_stops_and_concrete_progress_resets_it(self):
        for use_file in (False,True):
            out=self.root/str(use_file);out.mkdir()
            (self.root/'answer.txt').write_text('blue')
            cfg=dict(workspace=str(self.root),task='What is the answer?',permission_mode='read-only',
                     max_steps=24,max_tokens=256,extensions={'desktop':True,'browser':{'allow_public':True}})
            search=frame('native','search_tools',query='zz_unavailable_zz')
            calls=[search,search]
            calls+=([frame('native','read_file',path='answer.txt'),search,'blue'] if use_file else [search])
            result=run_task(ScriptedEngine('native',calls),cfg,AgentTools(cfg,out),out)
            self.assertEqual(result['status'],'completed' if use_file else 'incomplete',result)
            if not use_file:self.assertEqual(result['steps'],3)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.cleanup_temp)
        self.root=Path(self.tmp.name)/'work';self.root.mkdir()

    def cleanup_temp(self):
        # Short-lived Windows file-sharing locks can outlive the last state write.
        # Retry only this owned temp directory, never ignore a persistent failure.
        for attempt in range(20):
            try:
                self.tmp.cleanup()
                return
            except OSError as exc:
                if os.name!='nt' or getattr(exc,'winerror',None) not in (32,267) or attempt==19:raise
                time.sleep(.05)

    def test_all_native_protocols_can_repair_failed_check_and_continue(self):
        for protocol in PROTOCOLS.values():
            with self.subTest(protocol=protocol):
                work=self.root/protocol;work.mkdir()
                (work/'value.txt').write_text('before')
                commands={'check':dict(argv=[sys.executable,'-c',"from pathlib import Path; assert Path('value.txt').read_text() == 'after'"],cwd='.',timeout_seconds=10)}
                out=work/'run';out.mkdir()
                config=dict(task='fix',workspace=str(work),output=str(out),max_steps=6,max_tokens=128,
                    permission_mode='workspace',commands=commands,verify='check')
                engine=ScriptedEngine(protocol,[
                    frame(protocol,'run_command',name='check'),
                    frame(protocol,'read_file',path='value.txt'),
                    frame(protocol,'replace_text',path='value.txt',old_text='before',new_text='after'),
                    frame(protocol,'run_command',name='check'),
                    json.dumps(dict(final='fixed')) if protocol=='harmony' else 'fixed'])
                result=run_task(engine,config,AgentTools(config,out),out)
                self.assertEqual(result['status'],'verified')
                self.assertNotEqual(result['commands'][0]['exit_code'],0)
                self.assertEqual(result['commands'][-1]['exit_code'],0)
                follow=work/'follow';follow.mkdir()
                next_config=dict(config,output=str(follow),resume_from=str(out),followup='read the result',verify=None)
                engine=ScriptedEngine(protocol,[frame(protocol,'read_file',path='value.txt'),
                    json.dumps(dict(final='after')) if protocol=='harmony' else 'after'])
                result=run_task(engine,next_config,AgentTools(next_config,follow),follow)
                self.assertEqual(result['status'],'completed')
                self.assertEqual(result['tool_calls'],1)
                self.assertEqual((work/'value.txt').read_text(),'after')

    def test_continue_preserves_limits_and_protocol_unless_overridden(self):
        manager=FakeManager(Path(self.tmp.name)/'models',['done','done again'])
        service=AgentService(manager,Path(self.tmp.name)/'sessions',[self.root])
        self.addCleanup(service.close)
        row=service.submit(dict(task='first',permission='read-only',protocol='native',
                                timeout=3600,max_steps=9,max_tokens=512))
        def wait(ident):
            for _ in range(200):
                row=service.read(ident)
                if row['status'] not in ('queued','running'):return row
                time.sleep(.02)
            self.fail('not finished')
        self.assertEqual(wait(row['id'])['status'],'completed')
        next_row=service.submit(dict(session_id=row['id'],task='second'))
        self.assertEqual(wait(next_row['id'])['status'],'completed')
        for key,value in dict(protocol='native',timeout=3600,max_steps=9,max_tokens=512).items():
            self.assertEqual(next_row['options'][key],value)

    def test_cli_resume_rejects_output_exceeding_backend_before_load(self):
        from mana.agent.cli import add_commands,run_command
        previous=self.root/'previous';previous.mkdir()
        model=dict(family='deepseek41',format='gguf',path=str(self.root),settings=dict(context=8192))
        write_json(previous/'resolved.json',dict(model=model,workspace=str(self.root),task='x',max_steps=8,
            max_tokens=1024,max_total_tokens=6144,timeout=3600,command_timeout=30,permission_mode='workspace'))
        write_json(previous/'messages.json',[dict(role='system',content='s'),dict(role='user',content='x')])
        p=argparse.ArgumentParser();add_commands(p.add_subparsers(dest='command'))
        with patch('mana.agent.cli.supervise') as supervise:
            args=p.parse_args(['resume','--run',str(previous),'--max-tokens','5000'])
            with self.assertRaisesRegex(ValueError,'at most 4096'):run_command(args)
            supervise.assert_not_called()
            args=p.parse_args(['resume','--run',str(previous)])
            run_command(args)
            cfg=supervise.call_args.args[0]
            self.assertEqual(cfg['timeout'],3600);self.assertEqual(cfg['max_steps'],8)

    def test_boolean_limits_and_context_overcommit_are_rejected(self):
        model=dict(settings=dict(context=2048),capabilities=dict(max_output_tokens=4096))
        for values in [dict(max_tokens=True),dict(max_tokens=2048),dict(max_tokens=4097),dict(max_tokens=128,timeout=0)]:
            with self.assertRaises(ValueError):validate_limits(values,model)
        self.assertEqual(validate_limits(dict(max_tokens=128),model)['timeout'],900)



if __name__=='__main__':unittest.main()
