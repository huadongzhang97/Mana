"""Context lifecycle tests use scripted inference; no weights/GPU or network needed."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from mana.agent.context import ContextManager, ContextLimit, summary_content, sync_task_state
from mana.agent.context_config import context_options
from mana.agent.context_history import HistoryStore
from mana.agent.extended_tools import AgentTools
from mana.agent.control import Control, Interrupted
from mana.agent.runtime import run_task
from mana.agent.state import recover_history
from mana.agent.storage import write_json, read_json
from mana.agent.native_protocols import native_messages


SUMMARY = dict(goal='Continue the project', constraints=['Do not edit upstream'],
    decisions=['A failed the accuracy check; use B. Source: experiment receipt'],
    progress=['B implemented, not yet verified'], open_questions=['Run regression'],
    next_steps=['Verify B without repeating A'])


def response(text, **extra):
    return dict(text=text, output_tokens=80, output_includes_eos=True, **extra)


class ScriptedEngine:
    supports_agent_stream = False
    def __init__(self, summary=None):
        self.calls = []
        self.summary = summary if summary is not None else response(json.dumps(SUMMARY))
    def count_tools(self, messages, definitions):
        return (len(json.dumps(messages, ensure_ascii=False))+3)//4
    def generate_tools(self, messages, tokens, definitions):
        self.calls.append((copy.deepcopy(messages), tokens, definitions))
        if isinstance(self.summary, Exception): raise self.summary
        return self.summary


class ContextTests(unittest.TestCase):
    def test_post_action_labels_survive_tight_compaction_without_live_ids(self):
        from mana.agent.context import archived_window_text
        class Meter(ScriptedEngine):
            def count_tools(self, messages, definitions):
                marker=next((m for m in messages if m.get('mana_compaction')),None)
                if not marker:return 6900
                return 6200 if marker.get('mana_window_text') else 6040
        manager=self.manager(Meter(), model=dict(settings=dict(context=8192)),
                             context_management=dict(mode='rules',keep_rounds=4))
        rows=self.history()[:6]
        for idx,name in [(3,'desktop_focus'),(5,'desktop_scroll')]:
            view=dict(window='handle-'+str(idx),title='Panel '+str(idx),static_labels=True,
                      controls=[['Data '+str(idx),'Text',2,3,None,[]]],observation='old-id')
            rows[idx].update(name=name,content=json.dumps(dict(ok=True,after=view)))
        packed,count=manager.fit(rows,[],2048,4096)
        self.assertEqual(count,6200)
        self.assertGreaterEqual(8192-count-64,1792)
        saved=next(x for x in packed if x.get('mana_compaction'))
        self.assertIn('Data 3',saved['content'])
        self.assertNotIn('handle-',saved['content'])
        self.assertNotIn('old-id',saved['content'])
        self.assertEqual(rows[-1],packed[-1])
        for bad in (dict(ok=False),dict(observe_again=True)):
            payload=json.loads(rows[-1]['content'])
            payload.update(bad)
            self.assertFalse(archived_window_text([dict(rows[-1],content=json.dumps(payload))],[]))

    def test_stalled_action_allows_a_different_action_next_turn(self):
        from unittest.mock import Mock
        from mana.agent.desktop_tools import definitions
        calls=iter([('desktop_scroll',dict(observation='a',x=1,y=1,direction='down')),
                    ('desktop_click',dict(observation='a',label='More options'))])
        class Engine(ScriptedEngine):
            def generate_tools(inner,messages,tokens,definitions):
                item=next(calls,None)
                if item is None:return response('The options are open.')
                return response('<tool_call>'+json.dumps(dict(name=item[0],arguments=item[1]))+'</tool_call>')
        self.tools.definitions=definitions(False)
        self.tools.context_definitions=lambda _:self.tools.definitions
        self.tools._desktop_state=dict(options=dict(window='w'),observation='a')
        self.tools.blocked_desktop_retry=lambda name,args:name=='desktop_scroll'
        self.tools.execute=Mock(return_value=dict(ok=True,changed_fields=['controls'],
            after=dict(observation='b',window='w',focused=True)))
        result=run_task(Engine(),dict(self.config,task='Open the options',model={}),self.tools,self.out)
        self.assertEqual(result['status'],'completed',result)
        self.tools.execute.assert_called_once()
        self.assertEqual(self.tools.execute.call_args[0][0]['function']['name'],'desktop_click')
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.work = self.root/'work'; self.work.mkdir()
        self.out = self.root/'run'; self.out.mkdir()
        self.config = dict(task='Keep the project independent', workspace=str(self.work),
            model=dict(settings=dict(context=6000)), max_tokens=128, max_steps=5,
            subagents_enabled=False, context_management=dict(summary_tokens=256),
            permission_mode='read-only')
        self.tools = AgentTools(self.config, self.out); self.addCleanup(self.tools.close)
        self.events = []; self.charges = []
    def manager(self, engine=None, **options):
        config = copy.deepcopy(self.config); config.update(options)
        return ContextManager(engine or ScriptedEngine(), config, self.tools, self.out,
            lambda kind, **values:self.events.append(dict(event=kind, **values)),
            lambda result, elapsed:self.charges.append((result, elapsed)), lambda:None)
    def history(self):
        rows = [dict(role='system', content='Test instructions'),
                dict(role='user', content='Keep the project independent')]
        for i in range(7):
            rows += [dict(role='assistant', content=('conclusion-%s '%i)*210,
                     tool_calls=[dict(id='c'+str(i), type='function', function=dict(name='read_file', arguments=dict(path='x')))]),
                     dict(role='tool', name='read_file', tool_call_id='c'+str(i),
                          content=json.dumps(dict(ok=True,content=('evidence-%s '%i)*45)))]
            if i in (1,3):rows.append(dict(role='user', content='Constraint '+str(i)+': do not alter source',mana_guidance_id=str(i)))
        return rows
    def test_grows_before_compacting_existing_tool_history(self):
        rows=self.history()
        engine=ScriptedEngine()
        observed=engine.count_tools(rows,[])
        engine.prepare_context=lambda *args: dict(input_tokens=observed,context_tokens=16384)
        manager=self.manager(engine,model=dict(settings=dict(context=1024),context_growth=dict(minimum=1024,maximum=16384)))
        unchanged,count=manager.fit(rows,[],256,4096)
        self.assertIs(unchanged,rows)
        self.assertEqual(count,observed)
        self.assertEqual(manager.config['model']['active_context'],16384)
        self.assertEqual(engine.calls,[])
        self.assertEqual(self.events[-1]['context_tokens'],16384)

    def test_semantic_summary_preserves_all_humans_recent_rounds_and_pairing(self):
        rows=self.history(); original=copy.deepcopy(rows); engine=ScriptedEngine();manager=self.manager(engine)
        out,count=manager.fit(rows,[],128,4096)
        self.assertEqual(rows,original)
        self.assertTrue(any(m.get('mana_compaction') and 'accuracy check' in m['content'] for m in out))
        for m in rows:
            if m['role']=='user':self.assertIn(m,out)
        self.assertEqual(out[-4:],rows[-4:])
        for protocol in ('native','harmony','dsml','dsml41','minimax','mimo','glm'):
            native_messages(out,protocol)
        self.assertLess(count,engine.count_tools(rows,[]));self.assertLessEqual(count,6000-128-64)
        self.assertEqual(len(self.charges),1);self.assertEqual(engine.calls[0][2],[])
        self.assertEqual(self.events[-1]['method'],'semantic')
        self.assertTrue(list((self.out/'history').glob('*.json')))
    def test_tool_clearing_avoids_summary_inference_when_sufficient(self):
        rows=self.history()
        for i,row in enumerate(rows):
            if row['role']=='assistant':row['content']='inspected'
            if row['role']=='tool':row['content']=json.dumps(dict(ok=True,content='large '*(1600 if i<len(rows)-4 else 10)))
        engine=ScriptedEngine(); manager=self.manager(engine)
        out,count=manager.fit(rows,[],128,4096)
        self.assertEqual(engine.calls,[])
        self.assertEqual(self.events[-1]['method'],'tool_clear')
        ref=json.loads(next(m['content'] for m in out if m['role']=='tool'))['reference']
        self.assertIn('large',self.tools.read_history(ref)['content'])
        self.assertEqual(out[-4:],rows[-4:])
    def test_invalid_summary_falls_back_and_is_charged(self):
        engine=ScriptedEngine(response('not JSON'));manager=self.manager(engine)
        out,count=manager.fit(self.history(),[],128,4096)
        self.assertEqual(len(self.charges),1)
        self.assertEqual(self.events[-1]['method'],'rules')
        self.assertTrue(self.events[-1]['fallback_reason'])
        self.assertTrue(any('conclusion-' in m['content'] for m in out if m.get('mana_compaction')))
    def test_truncated_summary_never_becomes_state(self):
        manager=self.manager(ScriptedEngine(response(json.dumps(SUMMARY),finish_reason='length')))
        out,_=manager.fit(self.history(),[],128,4096)
        self.assertEqual(self.events[-1]['method'],'rules')
        self.assertIn('truncated',self.events[-1]['fallback_reason'])
    def test_protected_input_overflow_never_calls_generation(self):
        engine=ScriptedEngine();manager=self.manager(engine)
        rows=[dict(role='system',content='s'),dict(role='user',content='x'*30000)]
        with self.assertRaises(ContextLimit):manager.fit(rows,[],128,4096)
        self.assertEqual(engine.calls,[])
        self.assertTrue((self.out/'context-overflow.json').exists())

    def test_runtime_uses_remaining_window_instead_of_failing_by_22_tokens(self):
        class Engine(ScriptedEngine):
            def count_tools(self,messages,definitions):return 6102
            def generate_tools(inner,messages,tokens,definitions):
                self.assertEqual(tokens,2026)
                return response("Done.")
        config=dict(self.config,max_tokens=2048,model=dict(settings=dict(context=8192)))
        result=run_task(Engine(),config,self.tools,self.out)
        self.assertEqual(result["status"],"completed",result)
        self.assertEqual(result["context_usage"]["reserved_output_tokens"],2026)

    def test_large_generation_reserve_keeps_latest_actionable_tool_result(self):
        rows = self.history()[:4]
        rows[-1]['content'] = json.dumps(dict(ok=True, observation='fresh-observation', controls='visible '*2500))
        engine = ScriptedEngine()
        manager = self.manager(engine, model=dict(settings=dict(context=8192)))
        out, count = manager.fit(rows, [], 4096, 4096)
        self.assertGreater(count, 8192-4096-64)
        self.assertEqual(out[-1], rows[-1])
        self.assertFalse(engine.calls)

    def test_reclaim_old_exchange_before_shortening_requested_tool_output(self):
        rows=self.history()[:6]
        rows[2]['content']='x'*24500
        manager=self.manager(model=dict(settings=dict(context=8192)),
                             context_management=dict(mode='rules',keep_rounds=8))
        self.assertGreater(manager.count(rows,[]),8192-2048-64)
        self.assertLess(manager.count(rows,[]),8192-128-64)
        packed,count=manager.fit(rows,[],2048,4096)
        self.assertLessEqual(count,8192-2048-64)
        self.assertEqual(packed[:2],rows[:2])
        self.assertEqual(packed[-1],rows[-1])

    def test_runtime_does_not_publish_unsupported_success_as_final(self):
        engine = ScriptedEngine(response('I fixed the Python code and all tests passed.'))
        config = dict(self.config, task='Fix the Python code and run tests.', model={}, max_steps=1)
        result = run_task(engine, config, self.tools, self.out)
        self.assertEqual(result['status'], 'verification_failed')
        self.assertEqual(result['final_answer'], '')
        self.assertIn('all tests passed', result['partial_answer'])

    def test_recent_oversized_exchange_is_archived_whole(self):
        rows=self.history()[:6]
        rows[2]['content']='very long output '*4000
        manager=self.manager(context_management=dict(mode='rules',keep_rounds=8))
        out,n=manager.fit(rows,[],128,4096)
        self.assertLessEqual(n,6000-128-64)
        self.assertTrue(all(m in out for m in rows if m['role']=='user'))
        native_messages(out,'harmony')
        archived=manager.history.read('h:'+manager.latest['archive']+':2')
        self.assertTrue(archived['content'].startswith('very long output'))
    def test_summary_attempt_and_output_budget_are_bounded(self):
        engine=ScriptedEngine();manager=self.manager(engine,context_management=dict(max_summary_calls=0))
        manager.fit(self.history(),[],128,4096)
        self.assertEqual(engine.calls,[])
        other=self.manager(engine)
        other.fit(self.history(),[],128,160)
        self.assertEqual(engine.calls,[])
    def test_disabled_compaction_still_checks_capacity(self):
        engine=ScriptedEngine();manager=self.manager(engine,context_management=dict(mode='off'))
        with self.assertRaises(ContextLimit):manager.fit([dict(role='user',content='x'*30000)],[],128,4096)
        self.assertEqual(engine.calls,[])
    def test_cancellation_is_not_converted_into_summary_fallback(self):
        manager=self.manager(ScriptedEngine(Interrupted('cancelled')))
        with self.assertRaises(Interrupted):manager.fit(self.history(),[],128,4096)
    def test_summary_schema_rejects_actions_missing_fields_and_duplicates(self):
        for text in ['{}',json.dumps(dict(SUMMARY,next_steps=dict(command='delete'))),
                     '<tool_call>{"name":"create_file","arguments":{}}</tool_call>',
                     '{"goal":"a","goal":"b"}']:
            with self.subTest(text=text),self.assertRaises((ValueError,TypeError)):
                summary_content(response(text))
    def test_json_and_harmony_summary_envelopes(self):
        for protocol in ('json','harmony'):
            self.assertEqual(summary_content(response(json.dumps(dict(final=json.dumps(SUMMARY))),agent_protocol=protocol)),SUMMARY)
    def test_policy_validation(self):
        for config in [dict(mode='magic'),dict(summary_tokens=True),dict(trigger_fraction=float('nan')),
                       dict(target_fraction=.9),dict(keep_rounds=0),dict(extra=True)]:
            with self.subTest(config=config),self.assertRaises(ValueError):context_options(config)
    def test_history_pagination_and_session_isolation(self):
        ident=self.tools.history_store.archive([dict(role='tool',content='unique-evidence '+'x'*20000)])
        hit=self.tools.search_history('unique-evidence')['matches'][0]
        first=self.tools.read_history(hit['reference'],max_chars=500)
        self.assertEqual(first['next_offset'],500)
        second=self.tools.read_history(hit['reference'],offset=500,max_chars=500)
        self.assertEqual(len(second['content']),500)
        other=self.root/'other';other.mkdir()
        outsider=HistoryStore(other); outsider.archive([dict(role='user',content='secret-sibling')])
        self.assertEqual(self.tools.search_history('secret-sibling')['matches'],[])
        with self.assertRaises(ValueError):self.tools.read_history('../other/messages.json')
        with self.assertRaises(ValueError):outsider.read(hit['reference'])
    def test_history_reference_survives_resume(self):
        ident=self.tools.history_store.archive([dict(role='assistant',content='original finding')])
        write_json(self.out/'resolved.json',self.config)
        resumed=self.root/'resumed';resumed.mkdir()
        store=HistoryStore(resumed,self.out)
        self.assertEqual(store.read('h:'+ident+':0')['content'],'original finding')
    def test_state_changes_visible_and_notes_bounded(self):
        rows=[dict(role='system',content='s'),dict(role='user',content='task')]
        self.tools.pin_context('constraint','Do not touch upstream; source: initial user')
        self.tools.update_plan([dict(step='Verify',status='in_progress')])
        self.tools.remember('Evidence is in results.json')
        synced=sync_task_state(rows,self.tools,self.out)
        self.assertIn('Do not touch upstream',synced[2]['content'])
        self.tools.remember('Verification passed')
        updated=sync_task_state(synced,self.tools,self.out)
        self.assertEqual(sum(bool(m.get('mana_state')) for m in updated),1)
        self.assertNotIn('Evidence is in',updated[2]['content'])
        with self.assertRaises(ValueError):self.tools.pin_context('x','a'*2001)
    def test_native_desktop_preserves_the_previous_prompt_and_only_current_note_is_protected(self):
        from mana_engine.adapters.qwen.qwen4_chat import Qwen4ChatEncoder
        def transcript(rows):
            return ''.join(x.text for x in Qwen4ChatEncoder(None).encode(rows,add_generation_prompt=True,reasoning_effort='off'))
        rows=[dict(role='system',content='Use the current observation'),dict(role='user',content='Inspect the window')]
        self.tools._desktop_state=dict(options=dict(window='w'),observation='first')
        first=sync_task_state(rows,self.tools,self.out,preserve_desktop_prefix=True)
        rows=first+[dict(role='assistant',content='Looking at the next page.'),dict(role='user',mana_internal=True,content='Desktop response')]
        self.tools._desktop_state['observation']='second'
        rows=sync_task_state(rows,self.tools,self.out,preserve_desktop_prefix=True)
        self.assertTrue(transcript(rows).startswith(transcript(first)))
        self.assertEqual(sum(bool(r.get('mana_state')) for r in rows),1)
        self.assertFalse(rows[len(first)-1]['mana_state'])
        self.assertIn('second',rows[-1]['content'])
        self.assertNotIn('second',first[-1]['content'])
        guided=sync_task_state(rows+[dict(role='user',content='Stop editing')],self.tools,self.out,preserve_desktop_prefix=True)
        self.assertEqual(guided[-1]['content'],'Stop editing')

    def test_queued_guidance_survives_crash_without_duplication(self):
        rows=[dict(role='system',content='s'),dict(role='user',content='task')]
        write_json(self.out/'checkpoint.json',dict(messages=rows))
        control=Control(self.out);control.queue_message('Do not modify upstream')
        control.drain_messages() # crash after dequeue but before checkpoint
        recovered,_=recover_history(self.out)
        self.assertEqual(recovered[-1]['content'],'Do not modify upstream')
        write_json(self.out/'checkpoint.json',dict(messages=recovered))
        again,_=recover_history(self.out)
        self.assertEqual(recovered,again)
    def test_runtime_does_not_send_over_capacity_prompt(self):
        engine=ScriptedEngine();config=dict(self.config,task='x'*30000)
        result=run_task(engine,config,self.tools,self.out)
        self.assertEqual(result['status'],'context_limit');self.assertEqual(engine.calls,[])
    def test_tool_exception_becomes_paired_receipt_without_automatic_replay(self):
        class Engine(ScriptedEngine):
            def generate_tools(inner,messages,tokens,definitions):
                inner.calls.append(messages)
                if len(inner.calls)==1:return response('<tool_call>{"name":"read_file","arguments":{"path":"x"}}</tool_call>')
                return response('Could not read; error is recorded.')
        def fail(call):raise RuntimeError('backend disconnected')
        self.tools.execute=fail
        engine=Engine();config=dict(self.config,model={})
        result=run_task(engine,config,self.tools,self.out)
        self.assertEqual(result['status'],'completed',result)
        self.assertEqual(result['tool_calls'],1)
        receipt=read_json(next((self.out/'calls').glob('*.json')))
        self.assertTrue(receipt['result']['outcome_unknown'])
        rows=read_json(self.out/'messages.json');native_messages(rows,'harmony')
    def test_identical_failed_operations_stop_with_receipts(self):
        engine=ScriptedEngine(response('<tool_call>{"name":"read_file","arguments":{"path":"missing"}}</tool_call>'))
        result=run_task(engine,dict(self.config,max_steps=10,model={}),self.tools,self.out)
        self.assertEqual(result['status'],'step_limit')
        self.assertEqual(result['tool_calls'],5)
        self.assertIn('five times',result['error'])

    def test_repeated_compaction_keeps_constraints_and_prior_summary(self):
        engine=ScriptedEngine();manager=self.manager(engine)
        first,_=manager.fit(self.history(),[],128,4096)
        expanded=copy.deepcopy(first)
        for i in range(7):
            expanded.append(dict(role='assistant',content=('additional finding %d '%i)*150))
        second,_=manager.fit(expanded,[],128,4096)
        for row in self.history():
            if row['role']=='user':self.assertIn(row,second)
        self.assertTrue(any('accuracy check' in m['content'] for m in second if m.get('mana_compaction')))
        self.assertEqual(manager.summary_calls,3)
        self.assertIn('accuracy check',engine.calls[1][0][1]['content'])
        for messages,tokens,definitions in engine.calls:
            self.assertLessEqual(engine.count_tools(messages,definitions)+tokens+64,6000)

    def test_full_runtime_resume_summary_and_budget_across_protocols(self):
        from mana.agent.cli import resume_config
        protocols=('native','harmony','dsml','dsml41','minimax','mimo','glm','json')
        for protocol in protocols:
            with self.subTest(protocol=protocol):
                prior=self.root/('prior-'+protocol);prior.mkdir()
                rows=self.history()
                write_json(prior/'resolved.json',self.config)
                write_json(prior/'checkpoint.json',dict(messages=rows,plan=[dict(step='Verify B',status='pending')],
                    memory='A already failed',context_pins={'upstream':'Do not modify upstream'}))
                target=self.root/('resumed-'+protocol);target.mkdir()
                config=resume_config(prior,'Continue the verification',target)
                config['model']['settings']['context']=7000
                class Engine(ScriptedEngine):
                    def generate_tools(inner,messages,tokens,definitions,**kwargs):
                        native_messages(messages,protocol if protocol!='json' else 'native')
                        inner.calls.append((messages,tokens,definitions))
                        text=json.dumps(SUMMARY) if not definitions else 'B verified from the retained state.'
                        if definitions:
                            self.assertEqual(tools.plan,[dict(step='Verify B',status='pending')])
                            tools.update_plan([dict(step='Verify B',status='completed')])
                        if protocol in ('json','harmony'):text=json.dumps(dict(final=text))
                        return response(text,agent_protocol=protocol)
                engine=Engine();tools=AgentTools(config,target)
                result=run_task(engine,config,tools,target)
                self.assertEqual(result['status'],'completed',result)
                self.assertEqual(result['summary_calls'],1)
                self.assertEqual(result['output_tokens'],160)
                self.assertEqual(result['summary_output_tokens'],80)
                self.assertEqual(result['compactions'],1)
                self.assertEqual(result['context_pins'],{'upstream':'Do not modify upstream'})
                self.assertTrue(all(m in read_json(target/'messages.json') for m in rows if m['role']=='user'))
                self.assertLessEqual(len(engine.calls),2)

    def test_lazy_tool_discovery_advertises_next_turn_and_preserves_permissions(self):
        from mana.agent.tool_catalog import ToolCatalog,definition
        from mana.agent.protocol import function
        defs=[function('optional_'+str(i),'Inspect optional source '+str(i),{},[]) for i in range(40)]
        defs += [function('read_file','Read a local file',{},[])]
        catalog=ToolCatalog(defs)
        first={d['function']['name'] for d in catalog.visible([])}
        self.assertIn('search_tools',first);self.assertIn('read_file',first)
        self.assertNotIn('optional_23',first)
        result=catalog.search('optional_23',limit=1)
        self.assertTrue(result['available_next_turn'])
        self.assertIn('optional_23',{d['function']['name'] for d in catalog.visible([])})
        self.assertEqual(catalog.search('disabled_tool')['tools'],[])
        full=ToolCatalog(defs,'full')
        self.assertEqual(len(full.visible([])),len(defs))
        # A retained tool call remains renderable even on resume.
        restored=ToolCatalog(defs)
        visible=restored.visible([dict(role='assistant',content='',tool_calls=[dict(function=dict(name='optional_17'))])])
        self.assertIn('optional_17',{d['function']['name'] for d in visible})

    def test_runtime_tool_discovery_refreshes_without_a_restart(self):
        from mana.agent.tool_catalog import ToolCatalog,definition
        from mana.agent.protocol import function
        extras=[function('optional_'+str(i),'Inspect optional source '+str(i),{},[]) for i in range(40)]
        self.tools.definitions+=extras
        self.tools.catalog=ToolCatalog([d for d in self.tools.definitions if d['function']['name']!='search_tools'])
        self.tools.optional_23=lambda:dict(evidence='found')
        class Engine(ScriptedEngine):
            def generate_tools(inner,messages,tokens,definitions):
                names={d['function']['name'] for d in definitions};inner.calls.append(names)
                if len(inner.calls)==1:
                    self.assertNotIn('optional_23',names)
                    return response('<tool_call>{"name":"search_tools","arguments":{"query":"optional_23","limit":1}}</tool_call>')
                if len(inner.calls)==2:
                    self.assertIn('optional_23',names)
                    return response('<tool_call>{"name":"optional_23","arguments":{}}</tool_call>')
                return response('Found evidence')
        result=run_task(Engine(),dict(self.config,model={}),self.tools,self.out)
        self.assertEqual(result['status'],'completed',result)
        self.assertEqual(result['tool_calls'],2)
        self.assertIn('optional_23',read_json(self.out/'checkpoint.json')['selected_tools'])

    def test_fallback_retains_last_semantic_state_without_recursive_growth(self):
        manager=self.manager()
        rows,_=manager.fit(self.history(),[],128,4096)
        manager.options['max_summary_calls']=0
        lengths=[]
        for n in range(3):
            rows += [dict(role='assistant',content=('finding %d '%n)*300) for _ in range(7)]
            rows,_=manager.fit(rows,[],128,4096)
            summary=next(m for m in rows if m.get('mana_compaction'))
            self.assertEqual(summary['mana_semantic_summary'],SUMMARY)
            self.assertIn('accuracy check',summary['content'])
            lengths.append(len(summary['content']))
        self.assertLess(max(lengths)-min(lengths),200)

    def test_first_large_tool_result_is_offloaded_and_recoverable(self):
        rows=self.history()[:4]
        rows[3]['content']=json.dumps(dict(ok=True,content='payload '+ 'x'*40000,exit_code=0))
        manager=self.manager()
        out,count=manager.fit(rows,[],128,4096)
        self.assertLessEqual(count,6000-128-64)
        native_messages(out,'harmony')
        payload=json.loads(out[3]['content'])
        self.assertTrue(payload['archived'])
        self.assertEqual(payload['status']['exit_code'],0)
        self.assertIn('payload',self.tools.read_history(payload['reference'])['content'])
        self.assertEqual(out[:3],rows[:3])

    def test_question_answer_is_preserved_as_human_instruction(self):
        class Engine(ScriptedEngine):
            def generate_tools(inner,messages,tokens,definitions):
                inner.calls.append(messages)
                if len(inner.calls)==1:return response('<tool_call>{"name":"ask_user","arguments":{"question":"Which folder?"}}</tool_call>')
                return response('Use the selected folder')
        self.tools.interact=lambda kind,payload:dict(answer='Use output only; do not edit upstream')
        result=run_task(Engine(),dict(self.config,model={}),self.tools,self.out)
        self.assertEqual(result['status'],'completed',result)
        rows=read_json(self.out/'messages.json')
        self.assertTrue(any(m['role']=='user' and 'Use output only' in m['content'] for m in rows))
        native_messages(rows,'harmony')

    def test_service_preserves_context_policy_across_continuation(self):
        from test_agent_product import FakeManager
        from mana.agent.service import AgentService
        from unittest.mock import patch
        import time
        with patch('mana.serving.service.discover',return_value=[]):
            manager=FakeManager(self.root/'manager',['first','second'])
        service=AgentService(manager,self.root/'sessions',[self.work]);self.addCleanup(service.close)
        first=service.submit(dict(task='first',permission='read-only',subagents_enabled=False,
            context_management=dict(mode='rules',summary_tokens=256),tool_discovery='full'))
        deadline=time.monotonic()+5
        while service.read(first['id'])['status'] in ('queued','running') and time.monotonic()<deadline:time.sleep(.02)
        self.assertEqual(service.read(first['id'])['status'],'completed')
        second=service.submit(dict(session_id=first['id'],task='continue'))
        self.assertEqual(second['options']['context_management']['mode'],'rules')
        self.assertEqual(second['options']['context_management']['summary_tokens'],256)
        self.assertEqual(second['options']['tool_discovery'],'full')
        while service.read(first['id'])['status'] in ('queued','running') and time.monotonic()<deadline:time.sleep(.02)
        self.assertEqual(service.read(first['id'])['status'],'completed')

    def test_lost_summary_response_charges_reserved_budget(self):
        manager=self.manager(ScriptedEngine(RuntimeError('lost response')))
        manager.fit(self.history(),[],128,4096)
        self.assertEqual(len(self.charges),1)
        self.assertTrue(self.charges[0][0]['usage_estimated'])
        self.assertEqual(self.charges[0][0]['output_tokens'],256)
        self.assertEqual(self.events[-1]['method'],'rules')


if __name__=='__main__':unittest.main()
