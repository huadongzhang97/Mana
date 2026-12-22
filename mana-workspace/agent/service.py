"""Durable workspace sessions with a serial task queue and a shared resident model."""
import copy
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
import uuid
from .adapters import AgentEngine
from .control import Control,ExecutionClock,Interrupted,answer,answered_questions
from .extended_tools import AgentTools
from .processes import user_executable
from .runtime import run_task
from .cli import render_report
from .state import recover_history
from .storage import write_json,read_json


class WorkspaceEngine:
    supports_agent_stream=True
    supports_agent_progress=True
    def __init__(self,manager,owner,control,protocol='auto',reasoning_effort=None):
        self.manager,self.owner,self.control,self.protocol=manager,owner,control,protocol
        self.options={'reasoning_effort':reasoning_effort} if reasoning_effort is not None else {}

    def for_reasoning_effort(self, effort):
        view = copy.copy(self)
        view.options = {'reasoning_effort': effort}
        return view

    def request(self,messages,tokens,definitions,count=False,on_token=None,on_progress=None,**options):
        self.control.check()
        events=self.manager.agent_request(messages,tokens,definitions,self.owner,self.protocol,count,**self.options,**options)
        try:
            while True:
                self.control.check()
                try:event=events.get(timeout=.25)
                except queue.Empty:continue
                if event['event']=='result':return event['result']
                if event['event']=='delta' and on_token:on_token(event['text'])
                if event['event']=='model_progress' and on_progress:on_progress(event['progress'])
                if event['event'] in ('fatal','request_error','cancelled'):
                    raise ValueError(event.get('message','Model stopped.'))
        except Interrupted:
            self.manager.interrupt_generation(events,owner=self.owner)
            raise
        finally:self.manager.finish(events)

    def generate_tools(self,messages,tokens,definitions,on_token=None,on_progress=None):
        return self.request(messages,tokens,definitions,on_token=on_token,on_progress=on_progress)

    def count_tools(self,messages,definitions):
        return self.request(messages,1,definitions,count=True)['input_tokens']

    def prepare_context(self,messages,definitions,output_tokens,trigger_fraction):
        return self.request(messages,output_tokens,definitions,trigger_fraction=trigger_fraction)


class AgentService:
    def __init__(self,manager,directory,workspaces,profile=None):
        self.manager=manager;self.directory=Path(directory).resolve();self.directory.mkdir(parents=True,exist_ok=True)
        self.roots=[Path(p).resolve(strict=True) for p in workspaces]
        if not self.roots or any(not p.is_dir() for p in self.roots):raise ValueError('agent workspaces must be directories')
        self.api_connection=None
        self.knowledge_lookup=None
        url=os.environ.get('MANA_WORKSPACE_RETRIEVAL_URL')
        if url:
            from .advanced_config import secure_url
            from .http_support import json_http
            endpoint=secure_url(url)
            def lookup(scope, query):
                headers={'X-MANA-Tenant':os.environ['MANA_WORKER_TENANT'],
                         'Authorization':'Bearer '+os.environ[os.environ.get('MANA_WORKER_KEY_ENV','MANA_API_KEY')]}
                return json_http(endpoint,'POST',dict(scope, query=query),headers)['sources']
            self.knowledge_lookup=lookup
        from .extensions_config import extensions_config
        self.extensions=extensions_config()
        from .context_config import context_options
        self.context_management=context_options();self.tool_discovery='auto'
        self.commands={};self.domains=[];self.profile=Path(profile).resolve() if profile else None
        if profile:
            raw=json.loads(self.profile.read_text(encoding='utf-8-sig'))
            self.context_management=context_options(raw.get('context_management'))
            self.tool_discovery=raw.get('tool_discovery','auto')
            if self.tool_discovery not in ('auto','full'):raise ValueError('invalid tool discovery mode')
            self.extensions=extensions_config(raw.get('extensions'),self.profile.parent)
            import math
            for name,c in raw.get('commands',{}).items():
                if not isinstance(name,str) or not name or not isinstance(c,dict) or set(c)-{'argv','cwd','timeout_seconds'}:raise ValueError('invalid agent command')
                argv=c.get('argv')
                if not isinstance(argv,list) or not argv or any(not isinstance(v,str) or not v or '\0' in v for v in argv):raise ValueError('invalid command argv')
                if Path(argv[0]).suffix.lower() in ('.cmd','.bat'):raise ValueError('batch files are unsupported')
                argv=list(argv)
                argv[0]=user_executable(argv[0])
                timeout=c.get('timeout_seconds',60)
                if type(timeout) not in (int,float) or not math.isfinite(timeout) or not 0<timeout<=3600:raise ValueError('invalid command timeout')
                self.commands[name]=dict(argv=argv,cwd=c.get('cwd','.'),timeout_seconds=timeout)
            domains=raw.get('network_domains',[])
            if not isinstance(domains,list) or any(not isinstance(d,str) or not d or '/' in d or ':' in d for d in domains):raise ValueError('invalid network domains')
            self.domains=[d.encode('idna').decode().lower() for d in domains]
        self.desktop_allowed = self.extensions['desktop']
        overrides=self.directory/'extensions.json'
        if overrides.is_file():
            saved = read_json(overrides)
            self.extensions=extensions_config(saved)
            self.extensions['desktop'] = self.desktop_allowed and saved.get('desktop', True)
        from .oauth import OAuthManager
        self.oauth=OAuthManager(self.extensions['mcp_servers'])
        self.tool_policy_path=self.directory/'tool-policy.json'
        self.disabled_tools=read_json(self.tool_policy_path) if self.tool_policy_path.exists() else []
        self.lock=threading.RLock();self.jobs=queue.Queue();self.active=None;self.closed=False;self.pools={};self.controls={}
        for p in self.directory.glob('*/session.json'):
            data=json.loads(p.read_text(encoding='utf-8'))
            if data.get('status') in ('queued','running','waiting'):
                data['status']='interrupted';write_json(p,data)
        from .subagents import read_children,DONE
        for record in self.directory.glob('*/session.json'):
            for attempt in read_json(record).get('attempts',[]):
                for child in read_children(record.parent/attempt):
                    if child['status'] not in DONE:
                        path=record.parent/attempt/'subagents'/child['id']
                        child.update(status='interrupted',error='Service restarted; child was not replayed.')
                        write_json(path/'agent.json',child)
                        write_json(path/'result.json',dict(status='interrupted',error=child['error']))
        self.thread=threading.Thread(target=self._loop,daemon=True);self.thread.start()

    def folder(self,ident):
        if not isinstance(ident,str) or not re.fullmatch('[0-9a-f]{32}',ident):raise ValueError('invalid session ID')
        folder=self.directory/ident
        if not (folder/'session.json').is_file():raise ValueError('session does not exist')
        return folder

    def read(self,ident):
        with self.lock:
            folder=self.folder(ident);data=json.loads((folder/'session.json').read_text(encoding='utf-8'))
            latest=folder/data['attempts'][-1] if data.get('attempts') else None
            if latest:
                for name,key in [('result.json','result'),('interaction.json','interaction')]:
                    if (latest/name).exists():data[key]=read_json(latest/name)
                pending=data.get('interaction',{})
                payload=pending.get('payload',{})
                if pending.get('status')=='pending' and 'approval_mode' in payload:
                    payload['approval_mode']=data.get('device_permission',payload['approval_mode'])
                if data['status']=='running' and data.get('interaction',{}).get('status')=='pending':data['display_status']='waiting'
            data['artifacts']=[];data['conversation']=[]
            for attempt in data.get('attempts',[]):
                saved=folder/attempt/'result.json'
                receipt=data.get('result',{}) if latest and attempt==latest.name else (read_json(saved) if saved.is_file() else {})
                artifacts=[dict(a,attempt=attempt) for a in receipt.get('artifacts',[])]
                data['artifacts'].extend(artifacts)
                config_path=folder/attempt/'resolved.json'
                saved_config=read_json(config_path) if config_path.exists() else {}
                data['conversation'].append(dict(attempt=attempt,task=saved_config.get('followup') or saved_config.get('task',''),
                    questions=answered_questions(folder/attempt),
                    guidance=[read_json(g) for g in sorted((folder/attempt/'guidance').glob('*.json'),key=lambda p:p.stat().st_mtime)],
                    subagents=receipt.get('subagents',[]),status=receipt.get('status','queued'),final_answer=receipt.get('final_answer',''),error=receipt.get('error'),
                    partial_answer=receipt.get('partial_answer',''),artifacts=artifacts))
            from .subagents import read_children
            data['subagents']=read_children(latest) if latest else []
            data['interactions']=[]
            if data.get('interaction',{}).get('status')=='pending' and data['status']=='running':data['interactions'].append(data['interaction'])
            data['interactions'].extend(c['interaction'] for c in data['subagents'] if c.get('interaction'))
            if data['interactions'] and data['status']=='running':data['display_status']='waiting'
            if latest:
                data['compaction_pending']=(folder/'compact.request').exists()
            control=self.controls.get(ident)
            if control and data['status']=='running':data['activity']=control.activity
            return data

    def request_compaction(self,ident):
        with self.lock:
            self.read(ident)
            (self.folder(ident)/'compact.request').touch()
            return dict(pending=True)

    def device_activity(self):
        with self.lock:
            ident=self.active or getattr(self,'last_active_session',None)
            if not ident:return dict(items=[])
            folder=self.folder(ident)
            session=read_json(folder/'session.json')
            run=folder/session['attempts'][-1]
            rows=[]
            for path in [run/'device-activity.json', *run.glob('subagents/*/device-activity.json')]:
                if not path.is_file():continue
                row=read_json(path)
                if not self.active:row=dict(row,active=False)
                if row['active'] or time.time()-row['time']<5:rows.append(row)
            return dict(id=ident,items=rows)

    def listing(self):
        with self.lock:
            result=[]
            for p in self.directory.glob('*/session.json'):
                row=json.loads(p.read_text(encoding='utf-8'))
                result.append({k:row.get(k) for k in ('id','title','status','workspace','updated_at','archived','model_name')})
            return sorted(result,key=lambda x:x['updated_at'],reverse=True)[:200]

    def info(self):
        return dict(workspaces=[dict(id=str(i),path=str(p)) for i,p in enumerate(self.roots)],
                    context_management=self.context_management,tool_discovery=self.tool_discovery,commands=list(self.commands),network_domains=self.domains,active=self.active,queue_size=self.jobs.qsize(),
                    subagents=dict(available=True,max_active=4,max_children=8,max_depth=1,model_scheduling='serialized'),
                    extensions=dict(documents=self.extensions['documents'],browser=self.extensions['browser'],desktop=self.extensions['desktop'],
                        ocr=bool(self.extensions['ocr']),vision=bool(self.extensions['vision']),semantic=bool(self.extensions['semantic']),search=self.extensions.get('search'),images=self.extensions.get('images'),authoring=True,terminal=True,
                        mcp_servers={name:dict(allowed_tools=s['allowed_tools'],read_only_tools=s['read_only_tools'],transport=s.get('transport','stdio'),oauth=bool(s.get('oauth'))) for name,s in self.extensions['mcp_servers'].items()}))

    def tool_policy(self, body=None):
        with self.lock:
            if body is not None:
                names=body.get('disabled')
                if not isinstance(names,list) or len(names)>512 or not all(isinstance(n,str) and re.fullmatch(r'[a-z][a-z0-9_]{0,79}',n) for n in names):
                    raise ValueError('disabled must contain tool names')
                if self.active or not self.jobs.empty():raise ValueError('wait for outstanding tasks')
                disabled=sorted(set(names))
                write_json(self.tool_policy_path,disabled)
                self.disabled_tools=disabled
            config=dict(workspace=str(self.roots[0]),commands=self.commands,allow_exec=True,extensions=self.extensions)
            registry=AgentTools(config,self.directory)
            try:return dict(disabled=self.disabled_tools,tools=[d['function']['name'] for d in registry.definitions],
                            mcp_servers=sorted(self.extensions.get('mcp_servers', {})))
            finally:registry.close()

    def configure_extensions(self,body):
        with self.lock:
            if self.active or not self.jobs.empty():raise ValueError('Wait for Agent tasks before changing tools')
            from .extensions_config import extensions_config
            from .oauth import OAuthManager
            value=extensions_config(body,self.profile.parent if self.profile else None)
            if value['desktop'] and not self.desktop_allowed:
                raise ValueError('Enable desktop in the trusted local Agent profile first')
            write_json(self.directory/'extensions.json',value)
            self.oauth.close();self.extensions=value;self.oauth=OAuthManager(value['mcp_servers'])
            return self.info()

    def upload(self,body):
        import base64
        from .tools import WorkspaceTools
        if not isinstance(body,dict) or set(body)-{'workspace','name','data'}:raise ValueError('invalid upload fields')
        index=body.get('workspace','0');name=body.get('name','')
        if not isinstance(index,str) or not index.isdigit() or int(index)>=len(self.roots):raise ValueError('unknown workspace')
        if not isinstance(name,str) or len(name)>200 or Path(name).name!=name or '/' in name or '\\' in name:raise ValueError('invalid file name')
        suffix=Path(name).suffix.lower()
        if suffix not in ('.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff','.pdf','.docx','.pptx','.xlsx','.txt','.md','.csv','.svg','.html','.json','.zip'):
            raise ValueError('unsupported attachment type')
        encoded=body.get('data')
        if not isinstance(encoded,str) or len(encoded)>12*1024*1024:raise ValueError('attachment too large')
        try:data=base64.b64decode(encoded,validate=True)
        except ValueError:raise ValueError('invalid attachment encoding')
        if not 0<len(data)<=8*1024*1024:raise ValueError('attachment must be 1 byte..8 MiB')
        guard=WorkspaceTools(self.roots[int(index)],self.directory,protected=[str(self.manager.directory)])
        folder=guard.path('agent-inputs',directory=True)
        folder.mkdir(exist_ok=True)
        if sum(p.stat().st_size for p in folder.iterdir() if p.is_file())+len(data)>256*1024*1024:
            raise ValueError('attachment folder exceeds 256 MiB; remove unused files before uploading')
        relative='agent-inputs/'+uuid.uuid4().hex+suffix;target=guard.path(relative)
        with target.open('xb') as f:f.write(data)
        return dict(path=relative,name=name,bytes=len(data))

    def submit(self,body,*,scheduled_resolver=None):
        if not isinstance(body,dict) or set(body)-{'session_id','task','workspace','permission','allow_exec','max_steps','max_tokens','timeout','verify','protocol','auto_output_tokens','subagents_enabled','max_subagents','context_management','tool_discovery','knowledge_scope','reasoning_effort','model','chat_history'}:
            raise ValueError('invalid task fields')
        history = body.get('chat_history', [])
        if not isinstance(history,list) or len(history)>64 or any(
            not isinstance(m,dict) or set(m)!={'role','content'} or
            m['role'] not in ('user','assistant') or not isinstance(m['content'],str) for m in history
        ) or sum(len(m['content']) for m in history)>16000:
            raise ValueError('Invalid chat history')
        scope=body.get('knowledge_scope')
        if scope is not None:
            if not self.knowledge_lookup:
                raise ValueError('Configure the workspace retrieval endpoint for this Agent worker')
            if not isinstance(scope,dict) or not isinstance(scope.get('app'),str) or set(scope)-{'app','conversation'} or scope.get('conversation') is not None and not isinstance(scope['conversation'],str):
                raise ValueError('invalid knowledge scope')
        task=body.get('task','')
        if not isinstance(task,str) or len(task)>100000:raise ValueError('invalid task')
        with self.lock:
            if self.closed or self.jobs.qsize()>=20:raise ValueError('task queue unavailable')
            selected=body.get('model')
            if not selected and body.get('session_id'):
                selected=self.read(body['session_id']).get('api_model')
            resolver=scheduled_resolver or self.api_connection
            remote=resolver(selected) if resolver and selected else None
            if remote:
                if not remote['tools']:raise ValueError('Tool use is disabled for this API connection.')
                model=dict(id=remote['id'],name=remote['model'],path=remote['id'],settings={'context':remote['context']},
                           capabilities={'agent_tools':True,'image_input':bool(remote.get('image_inputs'))},
                           reasoning_efforts=remote.get('reasoning_efforts',[]),
                           image_provider=remote.get('provider',''),external_api=True)
                snapshot={'state':'ready'}
            else:
                snapshot=self.manager.snapshot();model=copy.deepcopy(snapshot.get('model'))
            if snapshot['state']!='ready' or not model:raise ValueError('请先在模型库加载模型。')
            if not model.get('capabilities',{}).get('agent_tools'):raise ValueError('此模型路径没有 Agent 接口。')
            if snapshot.get('busy') and not snapshot.get('agent_owner') and not snapshot.get('stopping'):
                raise ValueError('聊天正在生成，请稍后提交。')
            if body.get('model') not in (None,model.get('id')):raise ValueError('The selected model is no longer loaded.')
            ident=body.get('session_id')
            from mana_engine.api import effort_options
            effort_options(body.get('reasoning_effort'),model.get('reasoning_efforts',()))
            resume=None
            if ident:
                folder=self.folder(ident);session=self.read(ident)
                if session['status'] in ('queued','running'):raise ValueError('该任务正在执行。')
                latest=folder/session['attempts'][-1]
                previous=json.loads((latest/'resolved.json').read_text(encoding='utf-8'))
                if Path(previous['model']['path'])!=Path(model['path']):raise ValueError('请加载此会话原先使用的模型再继续。')
                workspace=Path(session['workspace']);resume=str(latest)
                session.pop('result',None);session.pop('interaction',None);session.pop('display_status',None);session.pop('artifacts',None);session.pop('conversation',None);session.pop('subagents',None);session.pop('interactions',None)
            else:
                if not task.strip():raise ValueError('请输入任务。')
                index=body.get('workspace','0')
                if not isinstance(index,str) or not index.isdigit() or int(index)>=len(self.roots):raise ValueError('unknown workspace')
                workspace=self.roots[int(index)]
                ident=uuid.uuid4().hex;folder=self.directory/ident;folder.mkdir()
                session=dict(id=ident,title=task[:80],workspace=str(workspace),attempts=[],created_at=time.time(),archived=False,memory='')
            mode=body.get('permission',session.get('permission','ask'))
            if mode not in ('ask','auto','full','workspace','read-only'):raise ValueError('invalid permission mode')
            from .limits import validate_limits
            options=session.get('options',{})
            effort=effort_options(body.get('reasoning_effort',options.get('reasoning_effort')),model.get('reasoning_efforts',()))
            from .context_config import context_options
            context=context_options(body.get('context_management',options.get('context_management',self.context_management)))
            discovery=body.get('tool_discovery',options.get('tool_discovery',self.tool_discovery))
            if discovery not in ('auto','full'):raise ValueError('invalid tool discovery mode')
            inherited={k:body.get(k,options.get(k,default)) for k,default in
                       [('max_steps',24),('max_tokens',2048),('timeout',model.get('capabilities',{}).get('agent_timeout_seconds',900))]}
            validated=validate_limits(inherited,model)
            limits={k:validated[k] for k in inherited}
            default_timeout=model.get('capabilities',{}).get('agent_timeout_seconds',900)
            legacy_mode='idle' if options.get('timeout',default_timeout)==default_timeout else 'total'
            limits['timeout_mode']='total' if 'timeout' in body else options.get('timeout_mode',legacy_mode)
            auto_output=body.get('auto_output_tokens',options.get('auto_output_tokens',True))
            if type(auto_output) is not bool:raise ValueError('auto_output_tokens must be boolean')
            subagents_enabled=body.get('subagents_enabled',options.get('subagents_enabled',True))
            max_subagents=body.get('max_subagents',options.get('max_subagents',4))
            if type(subagents_enabled) is not bool or type(max_subagents) is not int or not 1<=max_subagents<=4:raise ValueError('Invalid subagent settings')
            allow_exec=body.get('allow_exec',options.get('allow_exec',False))
            if 'allow_exec' not in body and mode!=session.get('permission'):
                if mode=='full':allow_exec=True
                elif session.get('permission')=='full':allow_exec=False
            if type(allow_exec) is not bool:raise ValueError('allow_exec must be boolean')
            if mode=='read-only':allow_exec=False
            verify=body.get('verify',None if mode=='read-only' else options.get('verify')) or None
            if verify and (verify not in self.commands or mode=='read-only' or 'run_command' in self.disabled_tools):
                raise ValueError('invalid or disabled verification command')
            protocol=body.get('protocol',options.get('protocol','auto'))
            if protocol not in ('auto','json','native'):raise ValueError('invalid protocol')
            attempt=uuid.uuid4().hex;directory=folder/attempt
            protected=[str(self.directory),str(self.manager.directory)]
            if self.profile:protected.append(str(self.profile))
            config=dict(schema_version=2,tool_discovery=discovery,context_management=context,model=model,workspace=str(workspace),output=str(directory),
                task=task or (previous['task'] if resume else session['title']),subagents_enabled=subagents_enabled,max_subagents=max_subagents,auto_output_tokens=auto_output,permission_mode=mode,read_only=mode=='read-only',allow_exec=allow_exec,
                commands=copy.deepcopy(self.commands),disabled_tools=list(self.disabled_tools),extensions=copy.deepcopy(self.extensions),network_domains=self.domains,command_timeout=60,
                verify=verify,protocol=protocol,protected=protected,artifact_roots=[str(folder/a) for a in session['attempts']],max_total_tokens=32768,**limits,**effort)
            config["manual_compaction_file"]=str(folder/"compact.request")
            if scope is not None:config["knowledge_scope"]=scope
            if history:
                config['chat_history']=history
            if resume:
                _,checkpoint=recover_history(resume)
                config.update(resume_from=resume,followup=task,initial_memory=session.get('memory',checkpoint.get('memory','')),
                              initial_plan=checkpoint.get('plan',[]),initial_context_pins=checkpoint.get('context_pins',{}),initial_selected_tools=checkpoint.get('selected_tools',[]))
            tools=AgentTools(config,directory)
            for command in self.commands.values():
                if not tools.path(command['cwd'],directory=True).is_dir():raise ValueError('configured command cwd is missing')
            project=workspace/'AGENTS.md'
            if project.is_file():config['project_instructions']=tools._read(tools.path('AGENTS.md'))[1][:16000]
            directory.mkdir()
            write_json(directory/'resolved.json',config)
            session.update(status='queued',updated_at=time.time(),permission=mode,device_permission=mode,model_name=model['name'],
                options=dict(tool_discovery=discovery,context_management=context,subagents_enabled=subagents_enabled,max_subagents=max_subagents,permission=mode,allow_exec=allow_exec,verify=verify,protocol=protocol,auto_output_tokens=auto_output,**limits,**effort))
            if remote:session['api_model']=model['id']
            session['attempts'].append(attempt);write_json(folder/'session.json',session)
            self.controls[ident] = Control(directory)
            self.controls[ident].device_mode=mode
            self.jobs.put((ident,directory,config,resolver if remote else None))
            return self.read(ident)

    def _update(self,ident,**changes):
        with self.lock:
            path=self.folder(ident)/'session.json';data=json.loads(path.read_text(encoding='utf-8'))
            data.update(changes,updated_at=time.time());write_json(path,data)

    def _loop(self):
        while True:
            job=self.jobs.get()
            if job is None:return
            ident,directory,config,remote=job
            with self.lock:
                session = self.read(ident)
                if session['status'] != 'queued' or session['attempts'][-1] != directory.name:
                    continue
                self.active=ident
                self.last_active_session=ident
                control = self.controls[ident]
            self._update(ident,status='running')
            expired=threading.Event();finished=threading.Event()
            control.clock=ExecutionClock()
            def timeout():
                while not finished.is_set():
                    remaining=control.clock.remaining(config)
                    if remaining<=0:
                        from .control import timeout_message
                        control.timeout_error=timeout_message(config['timeout'],dict(control.activity),config['task'],config['timeout_mode'])
                        expired.set()
                        (directory/'cancel.request').touch()
                        return
                    finished.wait(min(1.,remaining))
            watcher=threading.Thread(target=timeout,daemon=True);watcher.start()
            reserved=False
            try:
                if remote:
                    from .api_engine import ApiEngine
                    engine=ApiEngine(remote,config['model']['id'],control,config.get('reasoning_effort'))
                else:
                    drain = getattr(self.manager,'wait_for_cancelled_stream',None)
                    if drain is not None:drain()
                    control.check()
                    with self.manager.lock:
                        current=self.manager.current
                        if (not current or current['path']!=config['model']['path'] or current['settings']!=config['model']['settings']
                                or current.get('context_growth')!=config['model'].get('context_growth')):
                            raise ValueError('Loaded model/settings changed while task was queued; resubmit.')
                        self.manager.reserve_agent(ident);reserved=True
                    engine=WorkspaceEngine(self.manager,ident,control,config['protocol'],config.get('reasoning_effort'))
                from mana.evaluation.provenance import source_manifest
                write_json(directory/'source.json',source_manifest())
                if config.get('knowledge_scope') is not None:
                    engine.knowledge_lookup=lambda query:self.knowledge_lookup(config['knowledge_scope'],query)
                tools=AgentTools(config,directory,control.interact);tools.check_cancel=control.check
                if remote:
                    engine.image_path=tools.artifact_path
                tools.device_policy=lambda: (control.device_mode,control.device_revision)
                control.device_recheck=tools.device_approval
                def register_pool(pool):
                    with self.lock:self.pools[ident]=pool
                result=run_task(engine,config,tools,directory,control=control,on_pool=register_pool,emit=control.track_activity)
                if expired.is_set():result.update(status='timeout',error=control.timeout_error)
            except Interrupted as exc:
                result=dict(status='timeout' if expired.is_set() else 'cancelled',error=str(exc))
            except Exception as exc:
                result=dict(status='timeout' if expired.is_set() else 'failed',error=control.timeout_error if expired.is_set() else str(exc))
                write_json(directory/'result.json',result)
            finally:
                finished.set()
                watcher.join()
                if reserved:self.manager.release_agent(ident)
                with self.lock:self.active=None;self.pools.pop(ident,None);self.controls.pop(ident,None)
            result['active_seconds'],result['operator_wait_seconds']=control.clock.seconds()
            write_json(directory/'result.json',result)
            render_report(config,result,directory)
            self._update(ident,status=result['status'],memory=result.get('memory',''))

    def cancel(self,ident):
        with self.lock:
            data=self.read(ident)
            if data['status']=='queued':
                self.controls.pop(ident, None)
                self._update(ident,status='cancelled');return
            if self.active!=ident:raise ValueError('task is not running')
            directory=self.folder(ident)/data['attempts'][-1]
            (directory/'cancel.request').touch()

    def respond(self,ident,body):
        with self.lock:
            data=self.read(ident)
            if self.active!=ident:raise ValueError('task is not awaiting a response')
            directory=self.folder(ident)/data['attempts'][-1]
            agent_id=body.get('agent_id')
            if agent_id:
                child=next((c for c in data['subagents'] if c['id']==agent_id),None)
                if child is None:raise ValueError('Unknown child')
                directory=directory/'subagents'/agent_id
            return answer(directory,body['id'],body.get('approved'),body.get('text',''),body.get('grant_family'))

    def update_device_permission(self,ident,attempt,mode):
        if mode not in ('ask','auto','full'):
            raise ValueError('Invalid device permission mode')
        with self.lock:
            control=self.controls.get(ident)
            if not control or control.directory.name!=attempt or control.device_mode not in ('ask','auto','full'):
                return dict(applied=False)
            if control.device_mode!=mode:
                control.device_revision+=1
                control.device_mode=mode
            self._update(ident,device_permission=mode)
            return dict(applied=True)

    def team_action(self,ident,operation,body):
        with self.lock:
            self.folder(ident)
            if operation=='steer':
                control=self.controls.get(ident)
                if control is None:raise ValueError('Task is not ready for guidance')
                if self.read(ident).get('result',{}).get('status') not in (None,'running'):
                    raise ValueError('Task has finished; send a follow-up message')
                if body.get('attempt') and body['attempt'] != control.directory.name:
                    raise ValueError('This agent turn has ended.')
                return control.queue_message(body.get('text'), body.get('id'))
            if self.active!=ident:raise ValueError('Task is not running')
            pool=self.pools.get(ident)
            if not pool:raise ValueError('Subagents are disabled for this task')
            if operation=='cancel':return pool.cancel(body.get('agent_id'))
            if operation=='message':return pool.message(body.get('agent_id'),body.get('text'))
            raise ValueError('Unknown child operation')

    def child_detail(self,ident,agent_id,attempt=None):
        row=self.read(ident);attempt=attempt or row['attempts'][-1]
        if attempt not in row['attempts'] or not isinstance(agent_id,str) or not re.fullmatch('[0-9a-f]{32}',agent_id):raise ValueError('Unknown child')
        root=self.folder(ident)/attempt/'subagents'/agent_id
        if not (root/'agent.json').is_file():raise ValueError('Unknown child')
        value=read_json(root/'agent.json')
        for name in ('result','messages','resolved'):
            if (root/(name+'.json')).exists():value[name]=read_json(root/(name+'.json'))
        return value

    def events(self,ident,cursor=0):
        data=self.read(ident);path=self.folder(ident)/data['attempts'][-1]/'events.jsonl'
        if cursor<0:raise ValueError('invalid cursor')
        if not path.exists():return dict(events=[],cursor=0,attempt=data['attempts'][-1])
        if cursor>path.stat().st_size:cursor=0
        rows=[]
        with path.open('rb') as stream:
            stream.seek(cursor)
            for _ in range(250):
                line=stream.readline()
                if not line.endswith(b'\n'):break
                rows.append(json.loads(line));cursor=stream.tell()
        return dict(events=rows,cursor=cursor,attempt=data['attempts'][-1])

    def changes(self,ident):
        data=self.read(ident);directory=self.folder(ident)/data['attempts'][-1]
        rows=[]
        from .history import change_receipts
        for receipt in sorted(change_receipts(directory)):
            value=json.loads(receipt.read_text(encoding='utf-8'))
            diff=receipt.parent/'change.diff'
            value['diff']=diff.read_text(encoding='utf-8')[:20000] if diff.exists() else ''
            rows.append(value)
        return rows[:100]

    def artifact_type(self,ident,attempt,name):
        from .artifacts import MIMES
        return MIMES.get(Path(name).suffix.lower(),'application/octet-stream')

    def artifact(self,ident,attempt,name):
        row=self.read(ident)
        if attempt not in row['attempts']:raise ValueError('Unknown attempt')
        if name.startswith('file-'):
            from .artifacts import metadata
            from .tools import WorkspaceTools
            root=self.directory/ident/attempt
            metadata(root,name)
            target=WorkspaceTools(root,root/'__guard__').path('artifacts/'+name)
            if target.stat().st_size>32*1024**2:raise ValueError('Artifact too large')
            return target.read_bytes()
        if not re.fullmatch(r'(?:browser-[0-9a-f]{32}\.png|svg-[0-9a-f]{32}\.(?:svg|png))',name):
            raise ValueError('unknown artifact')
        from .tools import WorkspaceTools
        guard=WorkspaceTools(self.directory,self.directory/'__artifact_guard__')
        path=guard.path(ident+'/'+attempt+'/artifacts/'+name)
        if not path.is_file() or path.stat().st_size>32*1024*1024:raise ValueError('invalid artifact')
        data=path.read_bytes()
        if name.endswith('.svg'):
            from .svg import validate_svg
            validate_svg(data.decode('utf-8'))
        elif not data.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('invalid PNG artifact')
        return data

    def edit_session(self,ident,body):
        if set(body)-{'title','memory','archived'}:raise ValueError('invalid session fields')
        if 'title' in body and (not isinstance(body['title'],str) or not 1<=len(body['title'])<=200):raise ValueError('invalid title')
        if 'memory' in body and (not isinstance(body['memory'],str) or len(body['memory'])>8000):raise ValueError('invalid memory')
        if 'archived' in body and type(body['archived']) is not bool:raise ValueError('invalid archive flag')
        with self.lock:
            if self.read(ident)['status'] in ('running','queued'):raise ValueError('wait until task stops')
            self._update(ident,**body)

    def rollback(self,ident):
        from .history import rollback
        with self.lock:
            if self.active or self.jobs.qsize():raise ValueError('stop tasks before rollback')
            row=self.read(ident)
            result=rollback(self.folder(ident)/row['attempts'][-1])
            self._update(ident,status='rolled_back')
            return result

    def close(self):
        with self.lock:
            self.closed=True
            if self.active:self.cancel(self.active)
            for row in self.listing():
                if row['status']=='queued':self._update(row['id'],status='cancelled')
            self.jobs.put(None)
        self.thread.join(timeout=20)
        self.oauth.close()
