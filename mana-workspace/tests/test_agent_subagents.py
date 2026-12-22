"""Concurrency, inherited permissions, cancellation and real child task loops."""
import json,tempfile,threading,time,unittest
from pathlib import Path
from unittest.mock import Mock
from mana.agent.extended_tools import AgentTools
from mana.agent.runtime import run_task
from mana.agent.control import Control
from mana.agent.storage import write_json,read_json
from mana.agent.subagents import SubagentPool,DONE
from test_agent_product import call,FakeManager
from mana.agent.service import AgentService
from mana.agent.history import rollback

def response(text,tokens=12):return dict(text=text,output_tokens=tokens,output_includes_eos=True)
def tool(tool_name,**arguments):return '<tool_call>'+json.dumps(dict(name=tool_name,arguments=arguments))+'</tool_call>'

class RoutingEngine:
    supports_agent_stream=False
    def __init__(self):self.active=0;self.max_active=0;self.lock=threading.Lock();self.calls=[]
    def count_tools(self,*args):return 100
    def generate_tools(self,messages,tokens,definitions):
        task=messages[1]['content'];names={d['function']['name'] for d in definitions}
        with self.lock:self.active+=1;self.max_active=max(self.active,self.max_active);self.calls.append(task)
        try:
            time.sleep(.015)
            done=[m for m in messages if m['role']=='tool']
            if task=='parent':
                if not done:return response(tool('spawn_agent',name='reader A',task='child A')+tool('spawn_agent',name='reader B',task='child B'))
                if not any(m['role']=='user' and 'Harness collected child' in m.get('content','') for m in messages):return response('Early draft')
                return response('Summary: child A and child B inspected evidence.txt.')
            if task.startswith('child'):
                if 'spawn_agent' in names:raise AssertionError('child can recurse')
                if not done:return response(tool('read_file',path='evidence.txt'))
                return response(task+' evidence: '+json.loads(done[-1]['content'])['content'])
            if task=='writer':
                if not done:return response(tool('create_file',path='created.txt',content='child change'))
                return response('created')
            return response('done')
        finally:
            with self.lock:self.active-=1

class SubagentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.work=self.root/'work';self.work.mkdir();self.out=self.root/'run';self.out.mkdir()
        (self.work/'evidence.txt').write_text('nonce-7249')
        self.config=dict(task='parent',workspace=str(self.work),output=str(self.out),permission_mode='read-only',max_steps=12,max_tokens=128,max_total_tokens=4096,timeout=30,commands={})
        write_json(self.out/'resolved.json',self.config)
    def make_pool(self,engine=None,mode='read-only'):
        config=dict(self.config,permission_mode=mode)
        tools=AgentTools(config,self.out);self.addCleanup(tools.close)
        pool=SubagentPool(engine or RoutingEngine(),config,tools,self.out,Control(self.out));self.addCleanup(pool.close)
        return pool,tools
    def test_parent_auto_collects_real_independent_children(self):
        engine=RoutingEngine();tools=AgentTools(self.config,self.out)
        result=run_task(engine,self.config,tools,self.out)
        self.assertEqual(result['status'],'completed',result);self.assertIn('Summary:',result['final_answer'])
        self.assertEqual(len(result['subagents']),2);self.assertEqual(engine.max_active,1)
        self.assertTrue(all(c['status']=='completed' and 'nonce-7249' in c['final_answer'] for c in result['subagents']))
        self.assertGreater(result['shared_output_tokens'],result['output_tokens'])
        for child in result['subagents']:
            messages=read_json(self.out/'subagents'/child['id']/'messages.json')
            self.assertFalse(any(m['content']=='parent' for m in messages if m['role']=='user'))
    def test_permissions_never_escalate_and_child_writes_are_rollbackable(self):
        pool,tools=self.make_pool()
        ident=pool.spawn('child A','read','inherit')['agent_id'];pool.wait([ident],5)
        self.assertEqual(read_json(self.out/'subagents'/ident/'resolved.json')['permission_mode'],'read-only')
        pool.close()
        other=self.root/'other';other.mkdir();config=dict(self.config,output=str(other),permission_mode='workspace');write_json(other/'resolved.json',config)
        tools2=AgentTools(config,other);pool2=SubagentPool(RoutingEngine(),config,tools2,other,Control(other))
        try:
            ident=pool2.spawn('writer','write','inherit')['agent_id'];value=pool2.wait([ident],5)
            self.assertTrue(value['all_done']);self.assertEqual((self.work/'created.txt').read_text(),'child change')
            self.assertEqual(len(tools2.changes),1);self.assertEqual(rollback(other)['restored'],1);self.assertFalse((self.work/'created.txt').exists())
        finally:pool2.close();tools2.close()
    def test_child_cancel_does_not_release_model_before_response_drains(self):
        started=threading.Event();release=threading.Event()
        class Slow(RoutingEngine):
            def generate_tools(self,*args,**kwargs):started.set();release.wait(5);return response('done')
        pool,_=self.make_pool(Slow());ident=pool.spawn('slow','slow')['agent_id'];self.assertTrue(started.wait(2))
        pool.cancel(ident);self.assertTrue(pool.children[ident]['thread'].is_alive())
        release.set();value=pool.wait([ident],5);self.assertEqual(value['agents'][0]['status'],'cancelled')
        other=pool.spawn('done','next')['agent_id'];self.assertEqual(pool.wait([other],5)['agents'][0]['status'],'completed')
    def test_tools_overlap_while_model_inference_is_serial(self):
        barrier=threading.Barrier(2);engine=RoutingEngine();pool,_=self.make_pool(engine)
        original=AgentTools.read_file
        def blocked(tools,path,**kwargs):barrier.wait(timeout=3);return original(tools,path,**kwargs)
        from unittest.mock import patch
        with patch.object(AgentTools,'read_file',blocked):
            ids=[pool.spawn('child '+c,c)['agent_id'] for c in ('A','B')]
            value=pool.wait(ids,5)
        self.assertTrue(value['all_done']);self.assertTrue(all(c['status']=='completed' for c in value['agents']));self.assertEqual(engine.max_active,1)
    def test_active_message_reaches_next_boundary_and_budget_is_shared(self):
        started=threading.Event();release=threading.Event();seen=[]
        class Inbox(RoutingEngine):
            def generate_tools(self,messages,*args,**kwargs):
                seen.extend(m['content'] for m in messages if m['role']=='user')
                if 'extra direction' not in seen:started.set();release.wait(3)
                return response('done')
        pool,_=self.make_pool(Inbox());ident=pool.spawn('task','reader')['agent_id'];self.assertTrue(started.wait(2))
        pool.message(ident,'extra direction');release.set();pool.wait([ident],5);self.assertIn('extra direction',seen)
        pool.scheduler.used=pool.scheduler.total
        with self.assertRaises(ValueError):pool.spawn('more','overflow')
        with self.assertRaises(ValueError):pool.message('outside','x')
    def test_parent_cancel_closes_waiting_approval_child(self):
        pool,tools=self.make_pool(mode='ask');ident=pool.spawn('writer','write','inherit')['agent_id']
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            if pool.snapshot()[0]['status']=='waiting':break
            time.sleep(.02)
        self.assertEqual(pool.snapshot()[0]['status'],'waiting')
        (self.out/'cancel.request').touch();pool.close()
        self.assertFalse(pool.children[ident]['thread'].is_alive());self.assertFalse((self.work/'created.txt').exists())
    def test_service_restores_child_as_interrupted_without_replay(self):
        manager=FakeManager(self.root/'manager',[])
        folder=self.root/'service'
        ident='a'*32;attempt='b'*32;child='c'*32;run=folder/ident/attempt;run.mkdir(parents=True)
        write_json(folder/ident/'session.json',dict(id=ident,status='running',attempts=[attempt],title='test',updated_at=0))
        write_json(run/'subagents'/child/'agent.json',dict(id=child,name='old',status='running'))
        service=AgentService(manager,folder,[self.work]);self.addCleanup(service.close)
        row=service.read(ident);self.assertEqual(row['status'],'interrupted');self.assertEqual(row['subagents'][0]['status'],'interrupted')

    def test_child_artifact_is_imported_and_reusable_in_parent(self):
        class Exporter(RoutingEngine):
            def generate_tools(self,messages,*args,**kwargs):
                if not any(m['role']=='tool' for m in messages):return response(tool('export_file',path='evidence.txt',name='child-evidence.txt'))
                return response('published evidence')
        from unittest.mock import patch
        from mana.agent.artifacts import metadata
        pool,tools=self.make_pool(Exporter())
        with patch.object(AgentTools,'_preview_output',return_value={}):
            ident=pool.spawn('export','exporter')['agent_id'];result=pool.wait([ident],5)
        self.assertEqual(result['agents'][0]['status'],'completed')
        self.assertEqual(len(tools.artifacts),1)
        artifact=tools.artifacts[0]
        self.assertEqual(artifact['agent_id'],ident)
        self.assertEqual(metadata(self.out,artifact['name'])['display_name'],'child-evidence.txt')
        self.assertEqual(tools.artifact_path('@artifact/'+artifact['name']).read_text(),'nonce-7249')

    def test_concurrency_limit_and_cancelled_waiter_do_not_starve_next_child(self):
        started=threading.Event();release=threading.Event()
        class Blocking(RoutingEngine):
            def generate_tools(self,*args,**kwargs):started.set();release.wait(3);return response('done')
        pool,_=self.make_pool(Blocking());pool.limit=2
        first=pool.spawn('first','first')['agent_id'];self.assertTrue(started.wait(2))
        second=pool.spawn('second','second')['agent_id']
        with self.assertRaisesRegex(ValueError,'concurrency'):pool.spawn('third','third')
        pool.cancel(second)
        self.assertEqual(pool.wait([second],2)['agents'][0]['status'],'cancelled')
        third=pool.spawn('third','third')['agent_id'];release.set()
        self.assertTrue(pool.wait([first,third],5)['all_done'])
        self.assertFalse(pool.scheduler.busy)

    def test_child_approval_http_scope_auth_and_parent_guidance(self):
        import http.client
        from mana.serving.service import Conversations,make_worker_server
        ident='a'*32;attempt='b'*32
        directory=self.root/'service';self.out=directory/ident/attempt;self.out.mkdir(parents=True)
        self.config.update(output=str(self.out));write_json(self.out/'resolved.json',self.config)
        write_json(directory/ident/'session.json',dict(id=ident,status='running',attempts=[attempt],title='task',updated_at=0))
        manager=FakeManager(self.root/'manager',[])
        service=AgentService(manager,directory,[self.work]);self.addCleanup(service.close)
        service._update(ident,status='running');service.active=ident
        pool,tools=self.make_pool(mode='ask');service.pools[ident]=pool;service.controls[ident]=pool.control
        server=make_worker_server(manager,Conversations(self.root/'http.db'),port=0,api_key='key');server.agent_service=service
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        def request(path,body=None,key=True):
            c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=4)
            c.request('GET' if body is None else 'POST',path,
                None if body is None else json.dumps(body),
                {'Content-Type':'application/json',**({'Authorization':'Bearer key'} if key else {})})
            r=c.getresponse();code=r.status;data=json.loads(r.read());c.close();return code,data
        child=pool.spawn('writer','writer','inherit')['agent_id']
        deadline=time.monotonic()+4
        while time.monotonic()<deadline and not service.read(ident)['interactions']:time.sleep(.02)
        q=service.read(ident)['interactions'][0];base='/api/agent/sessions/'+ident
        self.assertEqual(q['agent_id'],child)
        self.assertEqual(request(base+'/agents/'+child,key=False)[0],401)
        self.assertEqual(request(base+'/agents/'+('f'*32))[0],400)
        self.assertEqual(request(base+'/answer',dict(id=q['id'],agent_id='f'*32,approved=True))[0],400)
        self.assertFalse((self.work/'created.txt').exists())
        self.assertEqual(request(base+'/answer',dict(id=q['id'],agent_id=child,approved=True))[0],200)
        pool.wait([child],5);self.assertEqual((self.work/'created.txt').read_text(),'child change')
        self.assertEqual(manager.state,'ready')
        # Guidance is also supported when delegation is disabled.
        service.pools.pop(ident)
        code,data=request(base+'/steer',dict(text='inspect first'));self.assertEqual(code,200)
        self.assertTrue(data['queued']);self.assertEqual(pool.control.drain_messages(),['inspect first'])
        self.assertEqual(service.read(ident)['conversation'][0]['guidance'][0]['text'],'inspect first')
        service.active=None

    def test_stream_callback_failure_drains_before_next_shared_request(self):
        from mana.agent.subagents import Scheduler,ScheduledEngine
        class Stream:
            supports_agent_stream=True
            def __init__(self):self.drained=False
            def generate_tools(self,messages,tokens,definitions,on_token=None):
                if on_token:on_token('chunk')
                self.drained=True
                return response('done')
        raw=Stream();scheduler=Scheduler(raw,100)
        engine=ScheduledEngine(scheduler,Control(self.out),lambda status:None)
        def broken(_):raise OSError('transcript write failed')
        with self.assertRaisesRegex(OSError,'transcript'):
            engine.generate_tools([],20,[],on_token=broken)
        self.assertTrue(raw.drained);self.assertFalse(scheduler.busy)
        self.assertEqual(engine.generate_tools([],20,[])['text'],'done')
