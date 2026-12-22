"""Independent child conversations with a shared, serialized model and bounded lifetime."""
from collections import deque
import copy
import json
from pathlib import Path
import shutil
import threading
import time
import uuid
from .control import Control,Interrupted
from .protocol import function,STRING,INTEGER
from .storage import read_json,write_json

DONE={'completed','verified','failed','cancelled','timeout','step_limit','token_limit','output_limit','context_limit','protocol_error','interrupted','verification_failed','incomplete'}
class TokenBudgetExceeded(ValueError):pass

def definitions():
    return [
      function('spawn_agent','Delegate a focused task to an independent child conversation. Tools may run concurrently; one resident model serializes inference. Default read-only; permission=inherit permits parent-authorized file tools. Children cannot spawn more agents. Returns agent_id; wait for and review its result.',dict(task=STRING,name=STRING,permission=dict(type='string',enum=['read-only','inherit'])),['task','name']),
      function('list_agents','Inspect child status, progress, results and errors for this attempt.',{},[]),
      function('wait_agents','Wait for the selected child tasks (or all when agent_ids omitted), at most 30 seconds per call. Returns current results; repeat when still running. Does not cancel work on timeout.',dict(agent_ids=dict(type='array',items=STRING),timeout_seconds=INTEGER),[]),
      function('message_agent','Send follow-up guidance to a running child, delivered at its next model boundary. For a finished child, spawn a new focused task using its result.',dict(agent_id=STRING,message=STRING),['agent_id','message']),
      function('cancel_agent','Cancel one child without unloading the shared model. An in-flight native model round drains before cancellation completes; owned child tools are stopped.',dict(agent_id=STRING),['agent_id'])]

def read_children(directory):
    rows=[]
    for path in sorted((Path(directory)/'subagents').glob('*/agent.json')):
        row=read_json(path);result_path=path.parent/'result.json'
        if result_path.exists():
            r=read_json(result_path)
            row.update(steps=r.get('steps',0),tool_calls=r.get('tool_calls',0),output_tokens=r.get('output_tokens',0),
                input_tokens_total=r.get('input_tokens_total',0),
                model_seconds=r.get('model_seconds',0),final_answer=r.get('final_answer','')[:8000],error=r.get('error'))
            if r.get('status') in DONE:row['status']=r['status']
        interaction=path.parent/'interaction.json'
        if interaction.exists():
            q=read_json(interaction)
            if q.get('status')=='pending' and row['status'] not in DONE:
                row.update(status='waiting',interaction=dict(q,agent_id=row['id'],agent_name=row['name']))
        rows.append(row)
    return rows

class ChildControl(Control):
    def __init__(self,directory,parent,pool):
        super().__init__(directory);self.parent=parent;self.pool=pool;self.inbox=deque();self.inbox_lock=threading.Lock()
        self.clock=getattr(parent,'clock',None)
    def check(self):
        self.parent.check();super().check()
    def interact(self,kind,payload):
        while not self.pool.interaction_lock.acquire(timeout=.1):self.check()
        try:self.check();return super().interact(kind,payload)
        finally:self.pool.interaction_lock.release()

class Scheduler:
    def __init__(self,engine,total):
        self.engine=engine;self.condition=threading.Condition();self.queue=deque();self.busy=False
        self.total=total;self.used=0;self.requests=0
    def invoke(self,method,control,args,kwargs,status,engine=None):
        ticket=object()
        with self.condition:
            self.queue.append(ticket)
            try:
                while self.busy or self.queue[0] is not ticket:
                    control.check();status('waiting_model');self.condition.wait(.1)
                control.check();self.queue.popleft();self.busy=True
            except BaseException:
                self.queue.remove(ticket);self.condition.notify_all();raise
        reserved=0;generated=None;callback_errors=[]
        try:
            status('thinking')
            if method=='generate_tools':
                remaining=self.total-self.used
                if remaining<=0:raise TokenBudgetExceeded('Shared parent and child output token budget exhausted.')
                args=list(args);reserved=min(args[1],remaining);args[1]=reserved;self.used+=reserved
                # Child cancellation must not abandon the shared native response queue.
                for name in ('on_token','on_progress'):
                    if kwargs.get(name):
                        original=kwargs[name]
                        def callback(value,fn=original):
                            try:control.check();fn(value)
                            except Interrupted:pass
                            except Exception as exc:
                                if not callback_errors:callback_errors.append(exc)
                        kwargs[name]=callback
            generated=getattr(engine if engine is not None else self.engine,method)(*args,**kwargs)
            if method=='generate_tools':
                from mana.serving.service import result_metrics
                actual=result_metrics(generated).get('output_tokens')
                if type(actual) is int:self.used+=actual-reserved
            control.check()
            if callback_errors:raise callback_errors[0]
            return generated
        finally:
            try:status('running')
            finally:
                with self.condition:self.busy=False;self.requests+=1;self.condition.notify_all()

class ScheduledEngine:
    def __init__(self,scheduler,control,status,engine=None):
        self.scheduler=scheduler;self.control=control;self.status=status
        self.engine=engine if engine is not None else scheduler.engine
        self.knowledge_lookup=getattr(scheduler.engine,'knowledge_lookup',None)
        self.supports_agent_stream=getattr(scheduler.engine,'supports_agent_stream',False) is True
        self.supports_agent_progress=getattr(scheduler.engine,'supports_agent_progress',False) is True
    def for_reasoning_effort(self, effort):
        factory = getattr(self.engine, 'for_reasoning_effort', None)
        if callable(factory):
            return ScheduledEngine(self.scheduler,self.control,self.status,factory(effort))

    def generate_tools(self,*args,**kwargs):return self.scheduler.invoke('generate_tools',self.control,args,kwargs,self.status,self.engine)
    def count_tools(self,*args,**kwargs):
        if not callable(getattr(self.scheduler.engine,'count_tools',None)):return None
        return self.scheduler.invoke('count_tools',self.control,args,kwargs,self.status,self.engine)

    def prepare_context(self,*args):
        return self.scheduler.invoke('prepare_context',self.control,args,{},self.status,self.engine)

class SubagentPool:
    def __init__(self,engine,config,tools,directory,control):
        self.config=config;self.tools=tools;self.directory=Path(directory);self.control=control or Control(directory)
        self.limit=config.get('max_subagents',4)
        self.scheduler=Scheduler(engine,config.get('max_total_tokens',32768))
        self.lock=threading.RLock();self.mutation_lock=threading.RLock();self.interaction_lock=threading.Lock()
        self.children={};self.consumed=set();self.imported=set();self.closed=False
        self.engine=ScheduledEngine(self.scheduler,self.control,lambda status:None)
        tools.subagent_pool=self;tools.mutation_lock=self.mutation_lock
        original=getattr(tools,'interact',None)
        if original:
            def interact(kind,payload):
                while not self.interaction_lock.acquire(timeout=.1):self.control.check()
                try:self.control.check();return original(kind,payload)
                finally:self.interaction_lock.release()
            tools.interact=interact
    def update(self,ident,**fields):
        with self.lock:
            child=self.children[ident]
            if all(child['meta'].get(k)==v for k,v in fields.items()):return
            child['meta'].update(fields,updated_at=time.time())
            write_json(child['path']/'agent.json',child['meta'])
    def snapshot(self):
        with self.lock:return read_children(self.directory)
    def spawn(self,task,name,permission='read-only'):
        if not isinstance(task,str) or not task.strip() or len(task)>16000:raise ValueError('Child task must be 1..16000 characters')
        if not isinstance(name,str) or not name.strip() or len(name)>80:raise ValueError('Child name must be 1..80 characters')
        if permission not in ('read-only','inherit'):raise ValueError('Unknown child permission')
        self.control.check()
        with self.lock:
            if self.closed:raise ValueError('Child task scope has closed')
            if len(self.children)>=8:raise ValueError('At most eight children per attempt')
            if sum(c['thread'].is_alive() for c in self.children.values())>=self.limit:raise ValueError('Child concurrency limit reached; wait for existing children')
            if self.scheduler.used>=self.scheduler.total:raise TokenBudgetExceeded('Shared output budget exhausted')
            ident=uuid.uuid4().hex;path=self.directory/'subagents'/ident;path.mkdir(parents=True)
            config=copy.deepcopy(self.config)
            for key in ('resume_from','followup','initial_plan','initial_memory','initial_context_pins','initial_selected_tools'):config.pop(key,None)
            mode='read-only' if permission=='read-only' or self.tools.read_only else self.tools.mode
            config.update(task=task,output=str(path),_is_subagent=True,subagents_enabled=False,
                permission_mode=mode,read_only=mode=='read-only',allow_exec=False,verify=None,
                max_steps=min(16,self.config['max_steps']),max_total_tokens=min(16384,self.config.get('max_total_tokens',32768)),
                protected=list(config.get('protected',[]))+[str(self.directory)],
                artifact_roots=list(config.get('artifact_roots',[]))+[str(self.directory)],
                delegation=dict(name=name,parent_task=self.config['task'][:4000]))
            write_json(path/'resolved.json',config)
            control=ChildControl(path,self.control,self)
            meta=dict(id=ident,name=name,task=task,status='queued',permission=mode,created_at=time.time(),updated_at=time.time(),activity='准备任务')
            child=dict(path=path,control=control,meta=meta)
            child['thread']=threading.Thread(target=self.run,args=(ident,config),daemon=True,name='mana-child-'+ident[:8])
            self.children[ident]=child;write_json(path/'agent.json',meta);child['thread'].start()
            return dict(agent_id=ident,name=name,status='queued',permission=mode,scheduling='independent tools; shared model inference queue')
    def run(self,ident,config):
        from .extended_tools import AgentTools
        from .runtime import run_task
        child=self.children[ident];control=child['control']
        def activity(event):
            kind=event['event']
            if kind=='tool_start':self.update(ident,activity=event['call']['function']['name'])
            elif kind=='model_start':self.update(ident,activity='模型思考')
        def status(value):
            if child['meta']['status']!='cancelling':self.update(ident,status=value)
        try:
            tools=AgentTools(config,child['path'],control.interact);tools.check_cancel=control.check;tools.mutation_lock=self.mutation_lock
            result=run_task(ScheduledEngine(self.scheduler,control,status),config,tools,child['path'],control=control,emit=activity)
            self.update(ident,status=result['status'],activity='已结束',finished_at=time.time())
        except BaseException as exc:
            write_json(child['path']/'result.json',dict(status='failed',error=str(exc)))
            self.update(ident,status='failed',activity='启动失败',error=str(exc))
    def select(self,ids):
        if ids is None:return list(self.children)
        if not isinstance(ids,list) or not ids or len(ids)>8 or len(set(ids))!=len(ids) or any(i not in self.children for i in ids):
            raise ValueError('Select child IDs from this attempt')
        return ids
    def import_results(self,rows):
        from .artifacts import folder,register,MAX_BYTES
        from .tools import WorkspaceTools
        for row in rows:
            ident=row['id']
            if row['status'] not in DONE or ident in self.imported:continue
            child=self.children[ident];source=child['path'];result=read_json(source/'result.json') if (source/'result.json').exists() else {}
            for artifact in result.get('artifacts',[]):
                dest=folder(self.directory);names={artifact['name']}
                if artifact.get('preview_name'):names.add(artifact['preview_name'])
                names.update(artifact.get('previews') or [])
                for name in names:
                    if not __import__('re').fullmatch(r'(?:file|svg|browser)-[0-9a-f]{32}\.[a-z0-9]+',name):raise ValueError('Invalid child artifact name')
                    target=dest/name;guard=WorkspaceTools(source,source/'__guard__')
                    original=guard.path('artifacts/'+name)
                    if not 0<original.stat().st_size<=MAX_BYTES:raise ValueError('Invalid child artifact size')
                    if sum(p.stat().st_size for p in dest.iterdir() if p.is_file())+original.stat().st_size>256*1024**2:raise ValueError('Parent artifact budget exceeded')
                    if not target.exists():
                        with original.open('rb') as src,target.open('xb') as dst:shutil.copyfileobj(src,dst)
                    if name.startswith('file-'):register(self.directory,target,name)
                if not hasattr(self.tools,'artifacts'):self.tools.artifacts=[]
                self.tools.artifacts.append(dict(artifact,agent_id=ident,agent_name=row['name']))
                if artifact['name'].startswith('file-'):
                    extra={k:v for k,v in artifact.items() if k not in ('name','display_name','mime_type','bytes')}
                    register(self.directory,dest/artifact['name'],artifact.get('display_name',artifact['name']),**extra)
            self.tools.changes.extend(dict(r,agent_id=ident) for r in result.get('changes',[]))
            self.imported.add(ident)
    def wait(self,agent_ids=None,timeout_seconds=30):
        if type(timeout_seconds) is not int or not 0<=timeout_seconds<=30:raise ValueError('Wait timeout must be 0..30 seconds')
        ids=self.select(agent_ids);end=time.monotonic()+timeout_seconds
        while any(self.children[i]['thread'].is_alive() for i in ids) and time.monotonic()<end:
            self.control.check();time.sleep(.1)
        rows=[r for r in self.snapshot() if r['id'] in ids]
        self.import_results(rows);self.consumed.update(r['id'] for r in rows if r['status'] in DONE)
        return dict(agents=rows,all_done=all(r['status'] in DONE for r in rows),shared_output_tokens=self.scheduler.used)
    def collect_before_final(self):
        if all(i in self.consumed for i in self.children):return None
        while any(c['thread'].is_alive() for c in self.children.values()):
            self.control.check();time.sleep(.1)
        return self.wait(timeout_seconds=0)
    def message(self,agent_id,message):
        self.select([agent_id])
        if not isinstance(message,str) or not message.strip() or len(message)>8000:raise ValueError('Message must be 1..8000 characters')
        child=self.children[agent_id]
        if not child['thread'].is_alive() or child['meta']['status'] in DONE:raise ValueError('Child has finished; spawn a follow-up task using its result')
        child['control'].queue_message(message)
        return dict(queued=True,delivery='next model boundary')
    def cancel(self,agent_id):
        self.select([agent_id]);child=self.children[agent_id]
        if child['thread'].is_alive():
            (child['path']/'cancel.request').touch();self.update(agent_id,status='cancelling',activity='等待当前推理结束并清理')
        return dict(agent_id=agent_id,status=child['meta']['status'])
    def close(self):
        self.closed=True
        for ident in self.children:self.cancel(ident)
        for child in self.children.values():child['thread'].join()
        self.import_results(self.snapshot())

class SubagentTools:
    def _pool(self):
        pool=getattr(self,'subagent_pool',None)
        if pool is None:raise ValueError('Subagents are unavailable in this task')
        return pool
    def spawn_agent(self,task,name,permission='read-only'):return self._pool().spawn(task,name,permission)
    def list_agents(self):return dict(agents=self._pool().snapshot())
    def wait_agents(self,agent_ids=None,timeout_seconds=30):return self._pool().wait(agent_ids,timeout_seconds)
    def message_agent(self,agent_id,message):return self._pool().message(agent_id,message)
    def cancel_agent(self,agent_id):return self._pool().cancel(agent_id)
