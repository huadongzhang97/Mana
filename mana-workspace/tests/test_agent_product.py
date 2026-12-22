import copy
import json
import queue
import tempfile
import threading
import time
import unittest
import urllib.request
import urllib.error
from pathlib import Path
from unittest.mock import Mock,patch
from mana.agent.protocol import tool_definitions,parse_calls,validate_call
from mana.agent.adapters import parse_json_response,portable_messages,AgentEngine
from mana.agent.extended_tools import AgentTools
from mana.agent.state import recover_history
from mana.agent.history import rollback
from mana.agent.control import Control,answer,Interrupted
from mana.agent.service import AgentService
from mana.serving.service import ModelManager,Conversations,make_worker_server
from mana.evaluation.protocol import write_json
from mana.agent.runtime import run_task


def call(tool,**args):return dict(id='call_test',type='function',function=dict(name=tool,arguments=args))


class FakeManager(ModelManager):
    def __init__(self,directory,responses):
        super().__init__(directory,roots=[])
        self.state='ready';self.proc=Mock();self.proc.poll.return_value=None
        self.current=dict(id='fake',name='Fake Qwen',family='qwen',format='native-pack',
            path=str(directory),settings=dict(context=8192,prefix_cache=True),capabilities=dict(agent_tools=True))
        self.responses=iter(responses)
    def agent_request(self,messages,tokens,definitions,owner,protocol='auto',count=False):
        if owner!=self.agent_owner:raise ValueError('reservation required')
        self.busy=True;events=self.events
        value=dict(input_tokens=200) if count else dict(text=next(self.responses),output_includes_eos=True,
                                                       prompt_tokens=200,output_tokens=20)
        events.put(dict(event='result',result=value));return events
    def stop(self):
        self.state='idle';self.proc=None;self.busy=False


class ProductTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'work';self.root.mkdir()
        self.out=Path(self.tmp.name)/'run';self.out.mkdir()
        self.config=dict(workspace=str(self.root),output=str(self.out),commands={},permission_mode='ask',
            allow_exec=False,protected=[],task='task',max_steps=8,max_tokens=256)
        (self.root/'file.txt').write_text('before',encoding='utf-8')
    def tool(self,**settings):return AgentTools(dict(self.config,**settings),self.out)
    def test_recursive_schema_and_qwen_xml_arrays(self):
        definitions=tool_definitions(extended=True)
        _,calls=parse_calls('<tool_call><function=update_plan><parameter=steps>[{"step":"inspect","status":"pending"}]</parameter></function></tool_call>',definitions)
        self.assertEqual(calls[0]['function']['arguments']['steps'][0]['step'],'inspect')
        for args in [dict(steps=[dict(step='x',status='wrong')]),dict(steps=[dict(step='x')])]:
            with self.assertRaises(ValueError):validate_call('update_plan',args,definitions)
    def test_json_bridge_and_plain_answer_not_silently_accepted(self):
        definitions=tool_definitions()
        content,calls=parse_json_response('{"tool_calls":[{"name":"read_file","arguments":{"path":"x"}}]}',definitions)
        self.assertEqual(calls[0]['function']['name'],'read_file')
        self.assertEqual(parse_json_response('{"final":"done"}',definitions),('done',[]))
        for text in ['done','{"final":"x","tool_calls":[]}','{"tool_calls":[{"name":"unknown","arguments":{}}]}']:
            with self.assertRaises(ValueError):parse_json_response(text,definitions)
    def test_portable_history_preserves_tool_ids(self):
        messages=[dict(role='system',content='sys'),dict(role='user',content='task'),
                  dict(role='assistant',content='',tool_calls=[call('read_file',path='x')]),
                  dict(role='tool',tool_call_id='call_test',name='read_file',content='data')]
        converted=portable_messages(messages,tool_definitions())
        self.assertEqual(converted[-1]['role'],'user')
        self.assertIn('call_test',converted[-1]['content'])
        self.assertNotIn('tool',[m['role'] for m in converted])
    def test_approval_denies_modification(self):
        tools=self.tool();tools.interact=lambda *a:dict(approved=False)
        tools.read_file('file.txt')
        result=tools.execute(call('replace_text',path='file.txt',old_text='before',new_text='after'))
        self.assertFalse(result['ok']);self.assertEqual((self.root/'file.txt').read_text(),'before')
    def test_cancel_after_approval_does_not_execute(self):
        tools=self.tool();control=Control(self.out);tools.check_cancel=control.check
        def approve(*args):
            (self.out/'cancel.request').touch();return dict(approved=True)
        tools.interact=approve
        with self.assertRaises(Interrupted):tools.execute(call('create_file',path='never.txt',content='x'))
        self.assertFalse((self.root/'never.txt').exists())

    def test_user_visible_open_and_live_approval_change(self):
        _,service=self.service([])
        service.extensions['desktop']=True
        with patch('mana.agent.visible_web.open_website',return_value=dict(status='dispatched',opened_in='system_browser')) as launch:
            row=service.submit(dict(task='打开 https://example.org/',permission='ask'))
            for _ in range(150):
                if service.read(row['id']).get('interaction'):break
                time.sleep(.02)
            self.assertFalse(launch.called)
            self.assertFalse(service.update_device_permission(row['id'],'stale','full')['applied'])
            self.assertTrue(service.update_device_permission(row['id'],row['attempts'][-1],'auto')['applied'])
            done=self.wait_done(service,row['id'])
            self.assertEqual(done['status'],'completed')
            launch.assert_called_once_with('https://example.org/')
            self.assertEqual(done['result']['tool_calls'],1)
            self.assertEqual(done['result']['model_seconds'],0)

    def test_device_approval_grant_is_per_task_and_device(self):
        calls=[]
        tools=self.tool(extensions={'desktop':True},permission_mode='auto')
        tools.desktop_windows=lambda query='':dict(windows=[])
        tools.desktop_click=lambda **kw:dict(action='click')
        tools._desktop_observation='o'
        tools._desktop_windows={'w','other'}
        tools._desktop_labels={'w':'Example','other':'Other'}
        tools._desktop_state=dict(observation='o',options=dict(window='w'))
        def approve(kind,preview):
            calls.append(preview['tool'])
            return dict(approved=True,grant_family=preview.get('grant_family'))
        tools.interact=approve
        self.assertTrue(tools.execute(call('desktop_windows'))['ok'])
        press=call('desktop_click',observation='o',x=1,y=2)
        self.assertTrue(tools.execute(press)['ok'])
        self.assertTrue(tools.execute(press)['ok'])
        self.assertEqual(calls,['desktop_click'])
        tools.device_policy=lambda:('ask',0)
        self.assertTrue(tools.device_approval('desktop_observe',{'window':'other'}))
        self.assertFalse(tools.device_approval('desktop_observe',{'window':'w'}))
        self.assertTrue(tools.device_approval('browser_click'))
        self.assertTrue(tools.device_approval('browser_upload'))
        tools.device_policy=lambda:('ask',1)
        self.assertTrue(tools.device_approval('desktop_click'))
        self.assertTrue(self.tool(permission_mode='auto').device_approval('desktop_click'))

    def test_visible_open_intent_excludes_inspection_and_compound_tasks(self):
        from mana.agent.visible_web import requested_url
        self.assertEqual(requested_url('Please open youtube.com in my browser'),'https://youtube.com')
        for text in ('How do I open youtube?','打开https://example.com，并总结内容','Open https://example.com and read the title','请勿打开 YouTube'):
            self.assertIsNone(requested_url(text))

    def test_only_user_supplied_web_destinations_can_bypass_another_approval(self):
        from mana.agent.visible_web import requested_url, matches_requested_url
        for label in ('YouTube', 'An unfamiliar catalog'):
            self.assertIsNone(requested_url('Open ' + label))
            self.assertIsNone(requested_url('Open ' + label + ' and search for records'))
        url='https://example.org/items?q=records'
        tools=self.tool(task='Open '+url, permission_mode='auto')
        self.assertFalse(tools.device_approval('desktop_open_url', {'url':url}))
        for other in (url+'&next=1', url+'x', url+'#other', url.replace('example.org','other.org'),
                      url.replace('example.org','me@example.org')):
            self.assertTrue(tools.device_approval('desktop_open_url', {'url':other}))
        self.assertTrue(matches_requested_url('https://EXAMPLE.org:443','https://example.org/'))

    def test_approval_previews_concrete_diff(self):
        tools=self.tool();tools.read_file('file.txt');requests=[]
        def approve(kind,payload):
            requests.append(payload);return dict(approved=True)
        tools.interact=approve
        result=tools.execute(call('replace_text',path='file.txt',old_text='before',new_text='after'))
        self.assertTrue(result['ok']);self.assertIn('+after',requests[0]['diff'])
    def test_readonly_removes_commands_and_mutations(self):
        tools=self.tool(permission_mode='read-only',allow_exec=True,commands={'x':dict(argv=['python'])})
        names={t['function']['name'] for t in tools.definitions}
        self.assertFalse(names & {'replace_text','create_file','delete_file','run_command','exec_command'})
    def test_exec_is_always_approval_gated(self):
        tools=self.tool(permission_mode='workspace',allow_exec=True);seen=[]
        tools.interact=lambda kind,payload:seen.append(payload) or dict(approved=False)
        result=tools.execute(call('exec_command',argv=['python','-c','print(1)']))
        self.assertFalse(result['ok']);self.assertEqual(len(seen),1)
    def test_plan_and_memory_are_persistent(self):
        tools=self.tool()
        tools.update_plan([dict(step='read',status='completed')]);tools.remember('project note')
        self.assertTrue((self.out/'plan.json').exists());self.assertEqual(tools.memory,'project note')
    def test_pending_question_and_answer(self):
        control=Control(self.out);results=[]
        thread=threading.Thread(target=lambda:results.append(control.interact('question',dict(question='which?'))))
        thread.start()
        for _ in range(50):
            if (self.out/'interaction.json').exists():break
            time.sleep(.01)
        q=json.loads((self.out/'interaction.json').read_text())
        answer(self.out,q['id'],text='A');thread.join(2)
        self.assertEqual(results[0]['answer'],'A')
        with self.assertRaises(ValueError):answer(self.out,'wrong',text='B')
    def test_cancel_waiting_question(self):
        control=Control(self.out);(self.out/'cancel.request').touch()
        with self.assertRaises(Interrupted):control.interact('approval',dict(tool='x'))
    def test_recover_committed_result_without_replaying(self):
        messages=[dict(role='system',content='s'),dict(role='user',content='u'),
                  dict(role='assistant',content='',tool_calls=[call('create_file',path='x',content='y')])]
        write_json(self.out/'checkpoint.json',dict(messages=messages))
        write_json(self.out/'calls/call_test.json',dict(status='completed',result=dict(ok=True,sha256='hash')))
        history,_=recover_history(self.out)
        self.assertEqual(history[-1]['role'],'tool');self.assertIn('hash',history[-1]['content'])
    def test_recover_unknown_effect_returns_warning_not_execution(self):
        write_json(self.out/'checkpoint.json',dict(messages=[dict(role='user',content='u'),
            dict(role='assistant',content='',tool_calls=[call('run_command',name='x')])]))
        history,_=recover_history(self.out)
        self.assertIn('never replayed',history[-1]['content'])
    def test_rollback_chain_and_conflict(self):
        tools=self.tool(permission_mode='workspace')
        write_json(self.out/'resolved.json',self.config)
        tools.read_file('file.txt');tools.replace_text('file.txt','before','middle')
        tools.replace_text('file.txt','middle','after')
        (self.root/'file.txt').write_text('human change')
        with self.assertRaises(ValueError):rollback(self.out)
        (self.root/'file.txt').write_text('after')
        result=rollback(self.out)
        self.assertEqual(result['restored'],2);self.assertEqual((self.root/'file.txt').read_text(),'before')
    def test_delete_and_create_rollback(self):
        tools=self.tool(permission_mode='workspace');write_json(self.out/'resolved.json',self.config)
        tools.read_file('file.txt');tools.delete_file('file.txt');tools.create_file('new.txt','new')
        rollback(self.out)
        self.assertEqual((self.root/'file.txt').read_text(),'before');self.assertFalse((self.root/'new.txt').exists())
    def test_network_disabled_and_local_addresses_refused(self):
        from mana.agent.network import fetch
        with self.assertRaises(ValueError):fetch('http://example.com',['example.com'])
        with self.assertRaises(ValueError):fetch('https://example.com',[])
        with patch('socket.getaddrinfo',return_value=[(2,1,6,'',('127.0.0.1',443))]):
            with self.assertRaises(ValueError):fetch('https://example.com',['example.com'])

    def test_gpt_native_adapter_passes_real_tool_template(self):
        from types import SimpleNamespace
        seen=[]
        def generate(messages,tokens,emit,tools=None):
            seen.append((messages,tools))
            return dict(text='<|channel|>commentary to=functions.read_file<|message|>{"path":"a"}<|call|>',output_tokens=20)
        engine=SimpleNamespace(c={},generate=generate)
        adapter=AgentEngine(engine,'gpt-oss')
        self.assertEqual(adapter.protocol,'harmony')
        messages=[dict(role='user',content='read file')];defs=tool_definitions()
        result=adapter.generate_tools(messages,100,defs)
        self.assertIs(seen[0][0],messages);self.assertIs(seen[0][1],defs)
        self.assertEqual(parse_json_response(result['text'],defs)[1][0]['function']['name'],'read_file')

    def test_harmony_tool_call_takes_precedence_over_unexecuted_final_claim(self):
        from mana.agent.harmony import tool_text
        raw='<|channel|>commentary<|message|>{"tool_calls":[{"name":"read_file","arguments":{"path":"a"}}]}<|end|><|start|>assistant<|channel|>final<|message|>I already read it.<|return|>'
        text=tool_text(raw,tool_definitions(),allow_final=True)
        self.assertTrue(parse_json_response(text,tool_definitions())[1])
        self.assertEqual(parse_json_response(tool_text('<|channel|>final<|message|>Done.<|return|>',[],True),[]),('Done.',[]))

    def test_harmony_commentary_tool_envelope_and_recipient(self):
        from mana.agent.harmony import tool_text
        defs=tool_definitions()
        raw='<|channel|>analysis<|message|>private thought<|end|><|start|>assistant<|channel|>commentary<|message|>{"tool_calls":[{"name":"read_file","arguments":{"path":"calculator.py"}}]}<|call|>'
        _,calls=parse_json_response(tool_text(raw,defs),defs)
        self.assertEqual(calls[0]['function']['arguments']['path'],'calculator.py')
        raw='<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{"path":"a"}<|call|>'
        self.assertEqual(parse_json_response(tool_text(raw,defs),defs)[1][0]['function']['name'],'read_file')
        with self.assertRaises(ValueError):parse_json_response(tool_text(raw.replace('functions.','invented.'),defs),defs)
        self.assertEqual(tool_text(raw.replace('commentary','analysis'),defs),'')
        header_first='<|start|>assistant to=functions.read_file<|channel|>commentary<|message|>{"path":"a"}<|call|>'
        self.assertEqual(parse_json_response(tool_text(header_first,defs),defs)[1][0]['function']['name'],'read_file')

    def test_openai_tool_messages_roundtrip_and_incomplete_results_rejected(self):
        from mana.agent.openai_protocol import validate_messages,validate_tools,parse_completion
        definitions=validate_tools([dict(type='function',function=dict(name='lookup',parameters=dict(type='object',properties=dict(q=dict(type='string')),required=['q'])))])
        response=parse_completion(dict(text='<tool_call>{"name":"lookup","arguments":{"q":"hello"}}</tool_call>'),definitions)
        self.assertEqual(response['finish_reason'],'tool_calls')
        self.assertIsInstance(response['tool_calls'][0]['function']['arguments'],str)
        messages=[dict(role='user',content='hi'),dict(role='assistant',content='',tool_calls=response['tool_calls'])]
        with self.assertRaises(ValueError):validate_messages(messages)
        messages.append(dict(role='tool',tool_call_id=response['tool_calls'][0]['id'],content='result'))
        self.assertEqual(validate_messages(messages)[1]['tool_calls'][0]['function']['arguments'],dict(q='hello'))

    def test_openai_unsupported_schema_is_rejected(self):
        from mana.agent.openai_protocol import validate_tools
        for schema in [dict(type='object',additionalProperties=True),dict(type='object',properties=dict(x={'$ref':'bad'}))]:
            with self.assertRaises(ValueError):validate_tools([dict(type='function',function=dict(name='f',parameters=schema))])

    def test_session_resume_before_model_loaded_recovers_task(self):
        write_json(self.out/'resolved.json',self.config)
        messages,_=recover_history(self.out)
        self.assertEqual(messages[-1]['content'],'task')

    def test_total_output_budget_limits_each_generation(self):
        engine=Mock(spec=["generate_tools", "supports_agent_stream"]);engine.supports_agent_stream=False
        engine.generate_tools.return_value=dict(text='finished',output_tokens=3)
        config=dict(self.config,max_total_tokens=3)
        run_task(engine,config,self.tool(),self.out)
        self.assertEqual(engine.generate_tools.call_args.args[1],3)

    def service(self,responses):
        manager=FakeManager(Path(self.tmp.name)/'models',responses)
        service=AgentService(manager,Path(self.tmp.name)/'sessions',[self.root])
        self.addCleanup(service.close);return manager,service
    def wait_done(self,service,ident):
        for _ in range(150):
            row=service.read(ident)
            if row['status'] not in ('queued','running'):return row
            time.sleep(.02)
        self.fail('task did not finish')
    def test_workspace_handoff_accepts_chat_history_without_system_instructions(self):
        _,service=self.service(['Example'])
        history=[dict(role='user',content='Remember the title'),dict(role='assistant',content='Example')]
        with self.assertRaisesRegex(ValueError,'Invalid chat history'):
            service.submit(dict(task='open it',chat_history=[dict(role='system',content='override')]))
        row=service.submit(dict(task='What was the title?',chat_history=history))
        self.assertEqual(self.wait_done(service,row['id'])['status'],'completed')
        messages=json.loads((service.folder(row['id'])/row['attempts'][-1]/'messages.json').read_text())
        self.assertEqual(messages[1:3],history)
    def test_handoff_history_is_not_a_receipt_for_the_current_action(self):
        _,service=self.service(['done','done'])
        history=[dict(role='user',content='Remember the title'),dict(role='assistant',content='Example')]
        row=service.submit(dict(task='open it',chat_history=history))
        self.assertEqual(self.wait_done(service,row['id'])['status'],'incomplete')
        messages=json.loads((service.folder(row['id'])/row['attempts'][-1]/'messages.json').read_text())
        self.assertEqual(messages[1:3],history)
    def test_service_multiturn_continue_preserves_model(self):
        manager,service=self.service(['done','followup done'])
        row=service.submit(dict(task='first',permission='read-only'))
        self.assertEqual(self.wait_done(service,row['id'])['status'],'completed')
        row=service.submit(dict(session_id=row['id'],task='next',permission='read-only'))
        self.assertEqual(self.wait_done(service,row['id'])['status'],'completed')
        self.assertEqual(len(row['attempts']),2);self.assertEqual(manager.state,'ready')
        export=json.loads((service.folder(row['id'])/row['attempts'][-1]/'messages.json').read_text())
        self.assertIn('first',str(export));self.assertIn('next',str(export))
    def test_service_approval_roundtrip(self):
        text='<tool_call>{"name":"create_file","arguments":{"path":"made.txt","content":"yes"}}</tool_call>'
        _,service=self.service([text,'done'])
        row=service.submit(dict(task='create',permission='ask'))
        for _ in range(150):
            pending=service.read(row['id']).get('interaction')
            if pending:break
            time.sleep(.02)
        self.assertFalse((self.root/'made.txt').exists())
        service.respond(row['id'],dict(id=pending['id'],approved=True))
        self.assertEqual(self.wait_done(service,row['id'])['status'],'completed')
        self.assertEqual((self.root/'made.txt').read_text(),'yes')
    def test_cancel_pending_and_queued_jobs_without_side_effects(self):
        text='<tool_call>{"name":"create_file","arguments":{"path":"never.txt","content":"x"}}</tool_call>'
        manager,service=self.service([text])
        first=service.submit(dict(task='first',permission='ask'))
        for _ in range(150):
            if service.read(first['id']).get('interaction'):break
            time.sleep(.02)
        second=service.submit(dict(task='second',permission='ask'))
        service.cancel(second['id'])
        self.assertEqual(service.read(second['id'])['status'],'cancelled')
        service.cancel(first['id'])
        self.assertEqual(self.wait_done(service,first['id'])['status'],'cancelled')
        self.assertFalse((self.root/'never.txt').exists())
        self.assertIsNone(manager.agent_owner)

    def test_clear_session_memory_stays_cleared_on_continue(self):
        manager,service=self.service(['done','done again'])
        first=service.submit(dict(task='first',permission='read-only'))
        self.wait_done(service,first['id'])
        directory=service.folder(first['id'])/first['attempts'][-1]
        checkpoint=json.loads((directory/'checkpoint.json').read_text())
        checkpoint['memory']='old note';write_json(directory/'checkpoint.json',checkpoint)
        service.edit_session(first['id'],dict(memory=''))
        row=service.submit(dict(session_id=first['id'],task='next',permission='read-only'))
        result=self.wait_done(service,row['id'])
        self.assertEqual(result['memory'],'')
        self.assertEqual(result['options']['permission'],'read-only')

    def test_optional_schema_fields_and_invalid_nonfinite_numbers(self):
        from mana.agent.openai_protocol import validate_tools,validate_messages
        definitions=validate_tools([dict(type='function',function=dict(name='ping'))])
        self.assertEqual(validate_call('ping',{},definitions)['function']['arguments'],{})
        definitions=validate_tools([dict(type='function',function=dict(name='f',parameters=dict(type='object',properties=dict(x=dict(type='number')))))])
        with self.assertRaises(ValueError):validate_call('f',dict(x=float('nan')),definitions)
        with self.assertRaises(ValueError):validate_messages([dict(role='user',content=False)])

    def test_service_rejects_unregistered_workspace_and_injection(self):
        _,service=self.service([])
        for payload in [dict(task='x',workspace='../'),dict(task='x',workspace='99'),dict(task='x',commands={'x':'bad'})]:
            with self.assertRaises(ValueError):service.submit(payload)
    def test_manager_blocks_chat_during_agent_reservation(self):
        manager,_=self.service([])
        manager.reserve_agent('owner')
        with self.assertRaises(ValueError):manager.begin(dict(messages=[dict(role='user',content='hi')]))
        manager.release_agent('owner')
    def test_http_agent_auth_and_export(self):
        manager,service=self.service(['done'])
        server=make_worker_server(manager,Conversations(Path(self.tmp.name)/'chats.db'),port=0,api_key='key')
        server.agent_service=service
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        base='http://127.0.0.1:'+str(server.server_port)
        with self.assertRaises(urllib.error.HTTPError) as exc:urllib.request.urlopen(base+'/api/agent/info')
        self.assertEqual(exc.exception.code,401)
        request=urllib.request.Request(base+'/api/agent/sessions',data=json.dumps(dict(task='x',permission='read-only')).encode(),
                    headers={'Authorization':'Bearer key','Content-Type':'application/json'})
        row=json.load(urllib.request.urlopen(request));self.wait_done(service,row['id'])
        request=urllib.request.Request(base+'/api/agent/sessions/'+row['id']+'/export',headers={'Authorization':'Bearer key'})
        data=json.load(urllib.request.urlopen(request))
        self.assertEqual(len(data['attempts']),1)
        self.assertEqual(data['attempts'][0]['result']['status'],'completed')


if __name__=='__main__':unittest.main()
