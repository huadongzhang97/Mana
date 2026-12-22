"""Model worker: local model lifecycle, streaming chat and durable sessions."""
from mana.layout import project_path, PROJECT_ROOT
import argparse
import csv
from contextlib import closing, contextmanager
import hmac
import json
import math
import os
from pathlib import Path
import queue
import select
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from mana.serving.catalog import discover
from mana.serving.model_folders import browse_folders, initial_folders, validate_folders
from mana.agent.storage import write_json

from mana_engine.api import validate_settings
from mana_engine.api import effort_options

def validate_messages(messages):
    if not isinstance(messages,list) or not 1<=len(messages)<=4096:raise ValueError('messages must be a nonempty list')
    clean=[]
    for i,message in enumerate(messages):
        if not isinstance(message,dict) or message.get('role') not in ('system','user','assistant') or not isinstance(message.get('content'),str):
            raise ValueError('only system/user/assistant text messages are supported')
        if message['role']=='system' and i!=0:raise ValueError('system message must be first')
        clean.append(dict(role=message['role'],content=message['content']))
    if clean[-1]['role']!='user':raise ValueError('last message must be user')
    return clean

def result_metrics(result):
    """Normalize measured fields without relabeling whole-request reads as decode."""
    r=result
    count=r.get('output_tokens',r.get('generated_tokens',len(r.get('generated_ids',r.get('generated_token_ids',[])))))
    inputs=r.get('input_tokens',r.get('prompt_tokens',len(r.get('prompt_token_ids',r.get('prompt_ids',r.get('input_ids',[]))))))
    ttft=r.get('ttft_ms')
    if ttft is None and r.get('ttft_seconds') is not None:ttft=r['ttft_seconds']*1000
    return dict(ttft_ms=ttft,decode_tokens_per_second=r.get('decode_tokens_per_second',r.get('decode_tok_s',r.get('decode_toks_per_s'))),
        reused_prompt_tokens=r.get('reused_prompt_tokens',r.get('reused_prefix_tokens',(r.get('prefix_cache') or {}).get('reused_tokens',0))),
        expert_read_bytes=r.get('decode_expert_read_bytes',(r.get('decode_stats') or {}).get('expert_read_bytes',r.get('expert_read_bytes'))),
        expert_read_scope='decode',input_tokens=inputs,output_tokens=count,backend=r.get('backend'))

class Conversations:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self._transaction() as db:db.execute('CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, updated REAL, body TEXT)')
    def connect(self):return sqlite3.connect(str(self.path),timeout=15)
    @contextmanager
    def _transaction(self):
        # SQLite's context manager commits or rolls back but leaves the file open.
        with closing(self.connect()) as db, db:
            yield db
    def all(self):
        with self._transaction() as db:return [json.loads(x[0]) for x in db.execute('SELECT body FROM chats ORDER BY updated DESC')]
    def put(self,body):
        if not isinstance(body,dict) or not isinstance(body.get('messages'),list):raise ValueError('invalid conversation')
        key=body.get('id') or uuid.uuid4().hex
        if not isinstance(key,str) or len(key)>100:raise ValueError('invalid conversation id')
        # Preserve only documented UI fields; text is rendered as text, never HTML.
        title=body.get('title','新会话')
        if not isinstance(title,str):raise ValueError('invalid title')
        rows=[]
        for m in body['messages']:
            if not isinstance(m,dict) or m.get('role') not in ('user','assistant','system') or not isinstance(m.get('content'),str):raise ValueError('invalid message')
            rows.append({k:m[k] for k in ('role','content','metrics','reasoning_content') if k in m})
        record=dict(id=key,title=title[:200],messages=rows,updated=time.time(),model=body.get('model'),system=body.get('system',''))
        with self._transaction() as db:db.execute('INSERT OR REPLACE INTO chats VALUES (?,?,?)',(key,record['updated'],json.dumps(record,ensure_ascii=False)))
        return record
    def delete(self,key):
        with self._transaction() as db:db.execute('DELETE FROM chats WHERE id=?',(key,))

class ModelManager:
    def __init__(self,directory,roots=None):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.folders_file=self.directory.parent/'model-folders.json'
        self.roots=initial_folders(self.folders_file,roots)
        self.models=discover(self.roots);self.lock=threading.RLock()
        self.installation=dict(state='idle')
        self.drain = threading.Condition(self.lock)
        self.proc=None;self.state='idle';self.error=None;self.current=None;self.events=queue.Queue();self.log=None
        from .library import ModelLibrary
        self.library=ModelLibrary(self)
        self.load_stage=None
        self.agent_owner=None;self.busy=False;self.logfile=None;self.loaded_at=None;self.ownership_path=None
        self.stopping=False;self.terminal_seen=False
        self._system_cache=None;self._system_time=0;self._system_lock=threading.Lock()
    def refresh(self):
        with self.lock:
            self.models=discover(self.roots);return self.models
    def install_dependencies(self,ident):
        from mana_engine.dependencies import model_target,setup
        with self.lock:
            if self.library.pending_local():
                raise ValueError("Wait for the model library task to finish.")
            if self.installation['state']=='running':
                raise ValueError('Dependency installation is in progress.')
            if self.proc is not None or self.state=='loading' or self.busy or self.agent_owner:
                raise ValueError('Unload the current model before installing dependencies.')
            entry=next((m for m in self.models if m['id']==ident),None)
            optional = entry and (entry.get("auxiliary") or {}).get("missing_dependencies")
            if entry is None or not (entry.get('missing_dependencies') or optional):
                raise ValueError('No installable dependencies for this model.')
            parts=model_target(entry)
            if optional:
                extra=model_target(dict(entry,settings={"speculative":True}))
                parts=tuple(dict.fromkeys((*parts,*extra)))
            self.installation=dict(state='running',id=ident,stage='checking')
            def progress(stage):
                with self.lock:
                    self.installation=dict(state='running',id=ident,stage=stage)
            def install():
                try:
                    setup(parts,progress)
                    self.refresh()
                    result=dict(state='completed',id=ident)
                except Exception as exc:
                    result=dict(state='failed',id=ident,error=str(exc)[:350])
                with self.lock:
                    self.installation=result
            threading.Thread(target=install,name='mana-setup',daemon=True).start()
            return self.installation
    def set_folders(self,roots):
        roots=validate_folders(roots,check_exists=False)
        with self.lock:
            if self.library.pending_local():
                raise ValueError('Wait for the model library task to finish.')
            validate_folders([p for p in roots if p not in self.roots])
            models=discover(roots)
            write_json(self.folders_file,{'roots':roots})
            self.roots,self.models=roots,models
        return {'roots':roots}
    def snapshot(self):
        with self.lock:
            return dict(state=self.state,load_stage=self.load_stage if self.state=='loading' else self.state,error=self.error,model=self.current,busy=self.busy,loaded_at=self.loaded_at,
                log=str(self.logfile) if self.logfile else None,agent_owner=self.agent_owner,stopping=self.stopping)
    def load(self,ident,settings,context_growth=None):
        from mana_engine.dependencies import check_load,model_target,managed_worker,run_module,child_env
        from .catalog import context_ceiling
        from .context_window import validate_growth
        default_context=isinstance(settings,dict) and 'context' not in settings
        settings=validate_settings(settings)
        with self.lock:
            if self.installation['state']=='running':
                raise ValueError('Dependency installation is in progress.')
            if self.busy or self.state=='loading' or self.agent_owner:raise ValueError('正在执行任务，请先停止或等待完成。')
            entry=next((m for m in self.models if m['id']==ident),None)
            if entry is None:raise ValueError('unknown model')
            if entry.get("compatibility"):
                # Re-identify replacements and new Prepare bindings before choosing a worker.
                entry=next((m for m in self.refresh() if m["id"]==ident),None)
                if entry is None:raise ValueError("Model is no longer present")
            if 'capabilities' in entry:
                checked=dict(entry,settings=settings) if settings["speculative"] else entry
                check_load(checked)
                if not checked["available"]:raise ValueError(checked["note"])
            if not entry['available']:raise ValueError(entry['note'])
            if settings['gpu_mode']=='layer' and entry['format']!='gguf':
                raise ValueError('Layer splitting requires a local GGUF model.')
            ceiling=context_ceiling(entry)
            if settings["speculative"] and (entry.get("auxiliary") or {}).get("kind")=="DFlash":
                ceiling=min(ceiling,2048)
                settings["prefix_cache"]=False
            if context_growth is not None:
                context_growth=validate_growth(context_growth,ceiling)
                if not default_context and settings['context']!=context_growth['minimum']:
                    raise ValueError('Initial context must match the growth minimum.')
                settings['context']=context_growth['minimum']
            if default_context:settings['context']=min(settings['context'],ceiling)
            if settings['context']>ceiling:raise ValueError('Context exceeds the supported limit for this model: '+str(ceiling))
            if settings['speculative']:
                if entry.get("auxiliary"):
                    from .auxiliary import valid_draft
                    from mana_engine.api import resolve_import
                    target = Path(entry["path"])
                    if entry["format"] == "safetensors" and entry["family"] != "gpt-oss":
                        prepared = resolve_import(target)
                        target = Path(prepared["output"]) if prepared else None
                    draft = entry.get("draft_path")
                    if not draft or not valid_draft(target, entry["family"], Path(draft)):
                        raise ValueError("The draft is missing or incompatible. Refresh the model library.")
                draft=entry.get('draft_path')
                if not entry['speculative'] or not draft or (not entry.get("auxiliary") and not Path(draft).is_file()):
                    raise ValueError('Speculative decoding is unavailable for this model version.')
            self._stop()
            job=self.directory/uuid.uuid4().hex;job.mkdir()
            self.ownership_path=job/'ownership.json'
            spec={**entry,'settings':settings,'ownership_path':str(self.ownership_path)};path=job/'model.json'
            if context_growth is not None:spec['context_growth']=context_growth
            path.write_text(json.dumps(spec,ensure_ascii=False),encoding='utf-8')
            self.logfile=job/'worker.log';self.log=self.logfile.open('w',encoding='utf-8')
            self.current=spec;self.error=None;self.state='loading';self.load_stage='starting_worker';self.loaded_at=None
            self.events=queue.Queue()
            argv=([sys.executable,'--mana-worker'] if getattr(sys,'frozen',False) else
                  [sys.executable,'-u','-X','utf8','-m'])
            external='capabilities' in entry and managed_worker(model_target(spec))
            command=(run_module('mana.serving.worker', path, import_root=Path(__file__).resolve().parents[2]) if external
                     else argv+['mana.serving.worker',str(path)])
            try:self.proc=subprocess.Popen(command,env=child_env() if external else None,
                cwd=PROJECT_ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,
                text=True,encoding='utf-8',bufsize=1,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            except OSError as exc:
                self.state='error';self.error=str(exc);self.log.close();self.log=None
                raise
            proc=self.proc
            def receive():
                try:
                    for line in proc.stdout:
                        event=json.loads(line)
                        with self.lock:
                            if proc is not self.proc:break
                            if event['event']=='loading':
                                self.load_stage=event['stage'];self.state='loading';continue
                            if event['event']=='context_resized':
                                self.current['active_context']=event['context_tokens'];continue
                            if event['event']=='ready':
                                self.state='ready';self.loaded_at=time.time()
                                self.current['capacity_plan']=event.get('capacity_plan',{})
                                self.current['active_context']=event.get('context_tokens',settings['context'])
                                self.current['available_context']=event.get('available_context',settings['context'])
                                self.current['reasoning_efforts']=event.get('reasoning_efforts',[])
                            else:self._worker_event(proc,event)
                except Exception as exc:
                    self._worker_event(proc,dict(event='fatal',message=str(exc)))
                finally:
                    with self.lock:
                        if proc is self.proc and self.state!='error':
                            self._worker_event(proc,dict(event='fatal',message='模型进程已退出，请查看日志。'))
            threading.Thread(target=receive,daemon=True).start()
    def _worker_event(self,proc,event):
        with self.lock:
            if proc is not self.proc:return
            kind=event['event']
            if kind=='fatal':self.state='error';self.error=event['message']
            if kind in ('fatal','result','request_error','cancelled'):
                self.terminal_seen=True
                if self.stopping:
                    self.stopping=False;self.busy=False
                    self.drain.notify_all()
                    return
            if not self.stopping:self.events.put(event)

    def _begin_request(self):
        # A retired stream cannot finish or interrupt its successor.
        if self.ownership_path:self.ownership_path.with_name('generation.cancel').unlink(missing_ok=True)
        self.events=queue.Queue();self.busy=True;self.terminal_seen=False;self.stopping=False
        return self.events
    def _stop(self):
        proc=self.proc;self.proc=None
        if proc and proc.poll() is None:
            if self.busy or self.state=='loading':
                if os.name=='nt':subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=20,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                else:proc.terminate()
            else:
                try:proc.stdin.write('{"command":"close"}\n');proc.stdin.flush();proc.wait(timeout=10)
                except (OSError,ValueError,subprocess.TimeoutExpired):
                    if os.name=='nt':subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=20,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    else:proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill()
        if os.name=='nt' and self.ownership_path and self.ownership_path.is_file():
            owner=json.loads(self.ownership_path.read_text(encoding='utf-8'))
            # PID/start-time pair prevents terminating a recycled or unrelated process.
            if type(owner.get('pid')) is int and owner['pid']>1 and str(owner.get('start','')).isdigit():
                script="import os,sys;from pathlib import Path;p=int(sys.argv[1]);s=Path('/proc')/str(p)/'stat';v=s.read_text().split(') ',1)[1].split()[19] if s.exists() else '';os.kill(p,15) if v==sys.argv[2] else None"
                subprocess.run(['wsl.exe','-d',owner['distribution'],'--','python3','-c',script,str(owner['pid']),str(owner['start'])],capture_output=True,timeout=20,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.ownership_path=None
        if self.log:self.log.close();self.log=None
        self.events.put(dict(event='cancelled'))
        self.state='idle';self.current=None;self.loaded_at=None;self.busy=False;self.stopping=False
        self.drain.notify_all()
    def stop(self):
        with self.lock:self._stop()

    def interrupt_generation(self, events, owner=None):
        # Stop delivery immediately. Keep exclusive access until this worker
        # acknowledges cancellation or finishes its last synchronous operation.
        with self.lock:
            if not self.busy or self.stopping or events is not self.events or self.agent_owner!=owner or not self.current:
                return
            if self.terminal_seen:return
            self.stopping=True
            events.put(dict(event='cancelled',message='Generation stopped.'))
            if self.ownership_path:
                try:self.ownership_path.with_name('generation.cancel').touch()
                except OSError:pass  # Drain without discarding the resident weights.

    def stop_generation(self):
        with self.lock:self.interrupt_generation(self.events,self.agent_owner)
    def wait_for_cancelled_stream(self, timeout=15):
        """Allow a retiring generation to drain before admitting a new request."""
        with self.drain:
            if not self.stopping:return
            retired=self.events
            if not self.drain.wait_for(lambda: not self.stopping or self.events is not retired, timeout):
                raise ValueError('The model is still finishing the cancelled request. Wait before sending another message.')
    def begin(self,body):
        if not isinstance(body,dict):raise ValueError('request must be an object')
        if type(body.get('stream',False)) is not bool:raise ValueError('stream must be a boolean')
        definitions=None
        if 'tools' in body:
            from mana.agent.openai_protocol import validate_messages as tool_messages,validate_tools
            messages=tool_messages(body.get('messages'));definitions=validate_tools(body['tools'])
            if body.get('tool_choice','auto') not in ('auto','none'):raise ValueError('tool_choice supports auto or none')
            if body.get('tool_choice')=='none':definitions=[]
        else:
            if 'tool_choice' in body:raise ValueError('tool_choice requires tools')
            messages=validate_messages(body.get('messages'))
        tokens=body.get('max_tokens',body.get('max_completion_tokens',512))
        if type(tokens) is not int or not 1<=tokens<=4096:raise ValueError('max_tokens must be 1..4096')
        if body.get('temperature',0)!=0 or body.get('n',1)!=1:raise ValueError('当前执行器只支持 greedy（temperature=0、n=1）。')
        unsupported=set(body)-{'messages','max_tokens','max_completion_tokens','temperature','n','stream','model','tools','tool_choice','reasoning_effort'}
        if unsupported:raise ValueError('unsupported fields: '+', '.join(sorted(unsupported)))
        self.wait_for_cancelled_stream()
        with self.lock:
            if self.agent_owner:raise ValueError('Agent 任务正在使用模型，请等待或取消任务。')
            if self.state!='ready' or not self.proc:raise ValueError('请先加载模型。')
            if body.get('model') not in (None,self.current['id'],self.current['name']):raise ValueError('请求模型与已加载模型不一致。')
            if self.busy:raise ValueError('已有生成任务正在执行。')
            options=effort_options(body.get('reasoning_effort'),self.current.get('reasoning_efforts',()))
            events=self._begin_request()
            request=dict(messages=messages,max_tokens=tokens,**options)
            if definitions is not None:request.update(command='tool_completion',tools=definitions,stream=body.get('stream',False))
            try:self.proc.stdin.write(json.dumps(request,ensure_ascii=False)+'\n');self.proc.stdin.flush()
            except Exception:self.busy=False;raise
            return events
    def reserve_agent(self,owner):
        with self.lock:
            if self.state!='ready' or not self.proc:raise ValueError('请先在模型库加载模型。')
            if self.busy or self.agent_owner:raise ValueError('模型正在执行其他任务。')
            self.agent_owner=owner

    def release_agent(self,owner):
        with self.lock:
            if self.agent_owner==owner:self.agent_owner=None

    def agent_request(self,messages,tokens,definitions,owner,protocol='auto',count=False,reasoning_effort=None,trigger_fraction=None):
        with self.lock:
            if self.agent_owner!=owner or self.state!='ready' or self.busy or not self.proc:
                raise ValueError('Agent model reservation is unavailable')
            options=effort_options(reasoning_effort,self.current.get('reasoning_efforts',()))
            self._begin_request()
            body=dict(command='agent_count' if count else 'agent_generate',messages=messages,
                      max_tokens=tokens,tools=definitions,protocol=protocol,**options)
            if trigger_fraction is not None:body.update(command='agent_prepare',trigger_fraction=trigger_fraction)
            try:self.proc.stdin.write(json.dumps(body,ensure_ascii=False)+'\n');self.proc.stdin.flush()
            except Exception:self.busy=False;raise
            return self.events

    def finish(self,events=None):
        with self.lock:
            if not self.stopping and (events is None or events is self.events):self.busy=False
    def system(self):
        from mana_engine.api import physical_memory_status
        from shutil import which
        with self._system_lock:
            if self._system_cache is not None and time.monotonic()-self._system_time<15:return self._system_cache
            value=dict(memory=physical_memory_status(),gpu=None)
            device=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0].strip()
            try:
                binary=which('nvidia-smi') or ('/usr/lib/wsl/lib/nvidia-smi' if Path('/usr/lib/wsl/lib/nvidia-smi').is_file() else 'nvidia-smi')
                if not device or device == '-1':raise ValueError('No visible CUDA device')
                proc=subprocess.run([binary,'-i',device,'--query-gpu=name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],
                    capture_output=True,text=True,timeout=5,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                name,total,used,util=next(csv.reader(proc.stdout.splitlines()))
                value['gpu']=dict(name=name.strip(),total_bytes=int(total)*2**20,used_bytes=int(used)*2**20 if used.strip().isdigit() else None,
                                  utilization_percent=int(util) if util.strip().isdigit() else None)
            except (OSError,ValueError,subprocess.SubprocessError,StopIteration):pass
            self._system_cache=value;self._system_time=time.monotonic()
            return value
    def logs(self):
        if not self.logfile or not self.logfile.exists():return ''
        chunks=[]
        # Each backend writes inside this worker's own directory. Never mix
        # another benchmark or chat's global engine log into this view.
        for path in [self.logfile]+sorted(p for p in self.logfile.parent.glob('**/*.log') if p!=self.logfile):
            with path.open('rb') as f:
                f.seek(max(0,path.stat().st_size-12000))
                chunks.append('['+str(path.relative_to(self.logfile.parent))+']\n'+f.read().decode('utf-8','replace'))
        return '\n\n'.join(chunks)[-48000:]

def make_worker_server(manager,chats,host='127.0.0.1',port=8080,api_key=None):
    local_folders=host in ('127.0.0.1','localhost','::1') and not os.environ.get('MANA_WORKER_TENANT')
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def reply(self,status,data,kind='application/json; charset=utf-8'):
            payload=json.dumps(data,ensure_ascii=False).encode() if isinstance(data,(dict,list)) else data
            self.send_response(status)
            if status>=400:self.close_connection=True;self.send_header('Connection','close')
            self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(payload)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            media_type=kind.split(';',1)[0].strip()
            if media_type not in ('application/json','text/html','text/css','text/javascript','application/javascript','image/png','image/jpeg','image/webp') or (media_type=='text/html' and self.path.startswith('/api/agent/')):
                self.send_header('Content-Disposition','attachment')
                self.send_header('Content-Security-Policy',"default-src 'none'; sandbox")
            else:self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            try:self.wfile.write(payload)
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
        def authorize(self):
            tenant=os.environ.get('MANA_WORKER_TENANT')
            if tenant and (not api_key or self.headers.get('X-MANA-Tenant')!=tenant):
                self.reply(403,dict(error='Worker tenant mismatch'));return False
            if api_key and not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+api_key):
                self.reply(401,dict(error='API 密钥不正确。'));return False
            origin=self.headers.get('Origin')
            if origin and urlsplit(origin).netloc!=self.headers.get('Host'):
                self.reply(403,dict(error='cross-origin requests are disabled'));return False
            if not api_key and urlsplit('//'+self.headers.get('Host','')).hostname not in ('127.0.0.1','localhost','::1'):
                self.reply(403,dict(error='local server requires localhost; use an API key for LAN'));return False
            return True
        def body(self):
            size=int(self.headers.get('Content-Length','0'))
            limit=12*1024*1024 if urlsplit(self.path).path=='/api/agent/uploads' else 2*1024*1024
            if not 0<size<=limit:raise ValueError('request exceeds size limit')
            return json.loads(self.rfile.read(size))
        @staticmethod
        def listed_models():
            # A removed draft must not leave its switch enabled until the next restart.
            from .auxiliary import draft_present
            if any(m.get("auxiliary") and m.get("draft_path") and not draft_present(m)
                   for m in manager.models):
                manager.refresh()
            snapshot=manager.snapshot()
            active=snapshot.get('model') if snapshot['state']=='ready' else None
            return [dict(m, reasoning_efforts=active.get('reasoning_efforts',[]) if active and m['id']==active['id'] else [])
                    for m in manager.models]

        @staticmethod
        def model_metadata(model):
            info=dict(name=model['name'],available=model.get('available',True),reasoning_efforts=model.get('reasoning_efforts',[]))
            return dict(mana=info)

        def do_GET(self):
            path=urlsplit(self.path).path
            if not path.startswith(('/api/', '/v1/')):
                return self.reply(404,dict(error='not found'))
            if not self.authorize():return
            if path.startswith('/api/agent/'):
                return self.agent_api(path,'GET')
            if path=='/api/status':return self.reply(200,manager.snapshot())
            if path=='/api/models':
                return self.reply(200,dict(object='list',data=self.listed_models(),local_folders=local_folders))
            if path=='/api/library/dependencies':
                if not local_folders:return self.reply(403,dict(error='Local workspace required'))
                return self.reply(200,manager.installation)
            if path in ('/api/library','/api/library/transfer'):
                if not local_folders:return self.reply(403,dict(error='Local workspace required'))
                if path.endswith('/transfer'):return self.reply(200,manager.library.status())
                from .library import CATALOG
                return self.reply(200,dict(catalog=CATALOG,roots=manager.roots,transfer=manager.library.status()))
            if path=='/api/model-folders':
                if not local_folders:return self.reply(403,dict(error='Local workspace required'))
                return self.reply(200,dict(roots=manager.roots))
            if path=='/v1/models':
                return self.reply(200,dict(object='list',data=[
                    dict(id=m['id'],object='model',created=0,owned_by='mana',
                         **self.model_metadata(m))
                    for m in self.listed_models()]))
            if path=='/api/chats':return self.reply(200,chats.all())
            if path=='/api/logs':return self.reply(200,dict(text=manager.logs()))
            if path=='/api/system':
                return self.reply(200,manager.system())
            return self.reply(404,dict(error='not found'))
        def do_DELETE(self):
            if not self.authorize():return
            if self.path.startswith('/api/chats/'):
                chats.delete(self.path.rsplit('/',1)[1]);return self.reply(200,dict(ok=True))
            self.reply(404,dict(error='not found'))
        def do_POST(self):
            if not self.authorize():return
            try:
                body=self.body();path=urlsplit(self.path).path
                if path=='/api/library/dependencies':
                    if not local_folders:return self.reply(403,dict(error='Local workspace required'))
                    if not isinstance(body,dict) or set(body)!={'id'} or not isinstance(body['id'],str):
                        raise ValueError('Expected a local model ID.')
                    return self.reply(202,manager.install_dependencies(body['id']))
                if path in ('/api/library/pause','/api/library/resume','/api/library/cancel'):
                    if not local_folders:return self.reply(403,dict(error='Local workspace required'))
                    return self.reply(200,manager.library.control(path.rsplit('/',1)[1],body['task_id']))
                if path in ('/api/library/repository','/api/library/import','/api/library/download','/api/library/storage','/api/library/clean','/api/library/retry',
                            '/api/library/verify','/api/library/cancel-queued','/api/library/delete-preview','/api/library/delete',
                            '/api/library/prepare-preview','/api/library/prepare','/api/library/auxiliary'):
                    if not local_folders:return self.reply(403,dict(error='Local workspace required'))
                    if path.endswith('/repository'):
                        from .library import public_variants
                        return self.reply(200,public_variants(body["repo"]))
                    if path.endswith('/import'):
                        return self.reply(202,manager.library.start_public(body["id"], body["root"],
                                               repo=body["repo"], revision=body["revision"]))
                    if path.endswith('/storage'):
                        return self.reply(200,manager.library.storage())
                    if path.endswith('/clean'):
                        if not body.get("id") or not body.get("confirmation"):
                            raise ValueError("Confirm the model deletion first.")
                        return self.reply(200,manager.library.storage(body["id"],body["confirmation"]))
                    if path.endswith('/retry'):
                        return self.reply(202,manager.library.retry(body["task_id"]))
                    if path.endswith('/verify'):
                        return self.reply(202,manager.library.start_local('verify',body["id"],None))
                    if path.endswith('/prepare-preview'):
                        return self.reply(200,manager.library.preview(body['id']))
                    if path.endswith('/prepare'):
                        return self.reply(202,manager.library.start_local('prepare',body['id'],body['root'],body.get('reference')))
                    if path.endswith('/auxiliary'):
                        return self.reply(202,manager.library.start_local('auxiliary',body['id'],body['root']))
                    if path.endswith('/download'):
                        return self.reply(202,manager.library.start(body['id'],body['root']))
                    if path.endswith('/cancel-queued'):
                        return self.reply(200,manager.library.cancel_waiting(body['task_id']))
                    if path.endswith('/delete') and not body.get('confirmation'):
                        raise ValueError('Confirm the model deletion first.')
                    return self.reply(200,manager.library.remove(body['id'],body.get('confirmation') if path.endswith('/delete') else None))
                if path in ('/api/model-folders','/api/model-folders/browse'):
                    if not local_folders:return self.reply(403,dict(error='Local workspace required'))
                    result=browse_folders(body.get('path')) if path.endswith('/browse') else manager.set_folders(body['roots'])
                    return self.reply(200,result)
                if path.startswith('/api/agent/'):
                    return self.agent_api(path,'POST',body)
                if path=='/api/models/load':
                    manager.load(body['id'],body.get('settings',{}),body.get('context_growth'))
                    return self.reply(202,manager.snapshot())
                if path=='/api/stop':
                    agent=getattr(self.server,'agent_service',None)
                    owner=manager.snapshot().get('agent_owner')
                    if owner and agent:
                        try:agent.cancel(owner)
                        except ValueError:pass  # Task already finished.
                    else:manager.stop_generation()
                    return self.reply(200,manager.snapshot())
                if path=='/api/models/unload':
                    manager.stop();return self.reply(200,manager.snapshot())
                if path=='/api/models/refresh':return self.reply(200,manager.refresh())
                if path=='/api/chats':return self.reply(200,chats.put(body))
                if path=='/v1/chat/completions':return self.complete(body)
                self.reply(404,dict(error='not found'))
            except (ValueError,KeyError,TypeError) as exc:self.reply(400,dict(error=str(exc)))
            except Exception as exc:self.reply(500,dict(error=str(exc)))
        def agent_api(self,path,method,body=None):
            agent=getattr(self.server,'agent_service',None)
            if agent is None:return self.reply(404,dict(error='Agent service disabled'))
            try:
                parts=path.strip('/').split('/')
                if parts==['api','agent','activity'] and method=='GET':return self.reply(200,agent.device_activity())
                if parts==['api','agent','info'] and method=='GET':return self.reply(200,agent.info())
                if parts==['api','agent','tools']:return self.reply(200,agent.tool_policy(body if method=='POST' else None))
                if parts==['api','agent','extensions']:
                    if method=='GET':return self.reply(200,agent.extensions)
                    return self.reply(200,agent.configure_extensions(body))
                if parts==['api','agent','uploads'] and method=='POST':return self.reply(201,agent.upload(body))
                if len(parts) in (4,5) and parts[:3]==['api','agent','oauth']:
                    name=parts[3]
                    if method=='GET' and len(parts)==4:return self.reply(200,agent.oauth.status(name))
                    if method=='POST' and len(parts)==5:
                        if parts[4]=='start':return self.reply(200,agent.oauth.begin(name))
                        if parts[4]=='disconnect':
                            if agent.active:raise ValueError('wait for the active Agent task before disconnecting')
                            return self.reply(200,agent.oauth.disconnect(name))
                    return self.reply(404,dict(error='not found'))
                if parts==['api','agent','sessions']:
                    if method=='GET':return self.reply(200,agent.listing())
                    return self.reply(202,agent.submit(body))
                if len(parts)<4 or parts[2]!='sessions':return self.reply(404,dict(error='not found'))
                ident=parts[3];operation=parts[4] if len(parts)==5 else ''
                if len(parts)==7 and parts[4]=='artifacts' and method=='GET':
                    return self.reply(200,agent.artifact(ident,parts[5],parts[6]),agent.artifact_type(ident,parts[5],parts[6]))
                if len(parts)==6 and parts[4]=='agents':
                    if method=='GET':return self.reply(200,agent.child_detail(ident,parts[5],parse_qs(urlsplit(self.path).query).get('attempt',[None])[0]))
                    if method=='POST' and parts[5] in ('cancel','message'):return self.reply(200,agent.team_action(ident,parts[5],body))
                if len(parts)>5:return self.reply(404,dict(error='not found'))
                if method=='GET':
                    if operation=='events':
                        cursor=int(parse_qs(urlsplit(self.path).query).get('cursor',['0'])[0])
                        return self.reply(200,agent.events(ident,cursor))
                    if operation=='changes':return self.reply(200,agent.changes(ident))
                    if operation=='export':
                        row=agent.read(ident);folder=agent.folder(ident)
                        attempts=[]
                        for name in row['attempts']:
                            d=folder/name;entry=dict(id=name)
                            for f in ('resolved','result','messages','checkpoint'):
                                if (d/(f+'.json')).exists():entry[f]=json.loads((d/(f+'.json')).read_text(encoding='utf-8'))
                            attempts.append(entry)
                        return self.reply(200,dict(session=row,attempts=attempts))
                    if not operation:return self.reply(200,agent.read(ident))
                if method=='POST':
                    if operation=='device-permission':return self.reply(200,agent.update_device_permission(ident,body.get('attempt'),body.get('mode')))
                    if operation=='compact':return self.reply(200,agent.request_compaction(ident))
                    if operation=='steer':return self.reply(200,agent.team_action(ident,'steer',body))
                    if operation=='cancel':agent.cancel(ident);return self.reply(200,dict(ok=True))
                    if operation=='answer':return self.reply(200,agent.respond(ident,body))
                    if operation=='rollback':return self.reply(200,agent.rollback(ident))
                    if operation=='continue':return self.reply(202,agent.submit(dict(body,session_id=ident)))
                    if not operation:agent.edit_session(ident,body);return self.reply(200,agent.read(ident))
                return self.reply(404,dict(error='not found'))
            except (ValueError,KeyError,TypeError,OSError) as exc:return self.reply(400,dict(error=str(exc)))

        def complete(self,body):
            events=manager.begin(body);stream=body.get('stream',False)
            identifier='chatcmpl-'+uuid.uuid4().hex;model=manager.current['id'];created=int(time.time())
            started=False
            finished=False
            keepalive=time.monotonic()+15
            def send(data):
                self.wfile.write(('data: '+json.dumps(data,ensure_ascii=False)+'\n\n').encode());self.wfile.flush()
            try:
                if stream:
                    self.send_response(200);self.send_header('Content-Type','text/event-stream; charset=utf-8')
                    self.send_header('Cache-Control','no-cache');self.send_header('Connection','close');self.end_headers()
                    self.close_connection=True;started=True
                    send(dict(id=identifier,object='chat.completion.chunk',created=created,model=model,choices=[dict(index=0,delta=dict(role='assistant'),finish_reason=None)]))
                while True:
                    try:event=events.get(timeout=.5 if stream else 15)
                    except queue.Empty:
                        if stream and select.select([self.connection],[],[],0)[0] and not self.connection.recv(1,socket.MSG_PEEK):
                            raise ConnectionAbortedError()
                        if stream and time.monotonic()>=keepalive:
                            self.wfile.write(b': keepalive\n\n');self.wfile.flush()
                            keepalive=time.monotonic()+15
                        continue
                    kind=event['event']
                    if kind=='model_progress' and stream:
                        send(dict(id=identifier,object='chat.completion.chunk',model=model,created=created,
                                  choices=[dict(index=0,delta={},finish_reason=None)],mana_progress=event['progress']))
                    elif kind in ('delta','reasoning'):
                        delta={('content' if kind=='delta' else 'reasoning_content'):event['text']}
                        if stream:send(dict(id=identifier,object='chat.completion.chunk',model=model,created=created,choices=[dict(index=0,delta=delta,finish_reason=None)]))
                    elif kind=='result':
                        r=event['result'];metrics=result_metrics(r)
                        # A tool handoff can arrive as soon as the client sees the response.
                        manager.finish(events)
                        finished=True
                        count,inputs=metrics['output_tokens'],metrics['input_tokens']
                        response=dict(id=identifier,object='chat.completion',model=model,created=created,
                            choices=[dict(index=0,message=dict(role='assistant',content=r['text']),finish_reason=r.get('finish_reason','length' if count>=body.get('max_tokens',body.get('max_completion_tokens',512)) else 'stop'))],
                            usage=dict(prompt_tokens=inputs,completion_tokens=count,total_tokens=inputs+count),mana=metrics)
                        if r.get('tool_calls'):response['choices'][0]['message']['tool_calls']=r['tool_calls']
                        if r.get('reasoning_content'):response['choices'][0]['message']['reasoning_content']=r['reasoning_content']
                        if stream:
                            if 'tools' in body:
                                delta={}
                                remaining=r['text'][r.get('streamed_chars',0):]
                                if remaining:delta['content']=remaining
                                if r.get('tool_calls'):delta['tool_calls']=[dict(index=i,**c) for i,c in enumerate(r['tool_calls'])]
                                if delta:send(dict(id=identifier,object='chat.completion.chunk',model=model,created=created,choices=[dict(index=0,delta=delta,finish_reason=None)]))
                            reasoning=r.get('reasoning_content','')
                            send(dict(id=identifier,object='chat.completion.chunk',model=model,created=created,choices=[dict(index=0,delta={},finish_reason=response['choices'][0]['finish_reason'])],usage=response['usage'],mana=metrics,mana_text=r['text'],mana_reasoning=reasoning))
                            self.wfile.write(b'data: [DONE]\n\n');self.wfile.flush()
                        else:self.reply(200,response)
                        break
                    elif kind in ('fatal','request_error','cancelled'):
                        error=dict(error=event.get('message','Generation stopped.'))
                        if kind=='request_error' and event.get('code')=='invalid_tool_call':
                            manager.finish(events)
                            finished=True
                            error.update(code='invalid_tool_call',model=model,usage=event['usage'])
                        if stream:send(error)
                        else:self.reply(503,error)
                        break
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
                if not finished:manager.interrupt_generation(events)
            except Exception as exc:
                if started:
                    try:send(dict(error=str(exc)))
                    except OSError:pass
                else:self.reply(500,dict(error=str(exc)))
            finally:
                if not finished:manager.finish(events)
    return ThreadingHTTPServer((host,port),Handler)

def add_commands(commands):
    p=commands.add_parser('model-worker',help='run a headless model and agent service')
    p.set_defaults(handler=run_command)
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8080)
    p.add_argument('--api-key-env',default='MANA_API_KEY')
    p.add_argument('--models-root',action='append');p.add_argument('--data-dir',default=str(project_path('runs/studio')))
    p.add_argument('--profile',help='load the model and execution settings from a harness protocol')
    p.add_argument('--agent-workspace',action='append',help='register an Agent workspace; repeat for multiple projects')
    p.add_argument('--agent-profile',default=str(project_path('configs/agents/qwen-q2.json')),help='fixed Agent commands and network domains')
    p.add_argument('--no-agent',action='store_true')

def load_profile(manager,path):
    from mana.evaluation.protocol import load_protocol
    profile=load_protocol(path)
    if profile['measurement']['process_limit_gib'] is not None:
        raise ValueError('model-worker --profile does not apply experiment process hard caps; use mana eval run for this profile')
    spec=profile['model']
    entry=next((m for m in manager.models if Path(m['path']).resolve()==Path(spec['path']).resolve()),None)
    if entry is None:
        import hashlib
        entry=dict(spec,id=hashlib.sha256(spec['path'].lower().encode()).hexdigest()[:16],name=Path(spec['path']).name,
                   available=True,speculative=spec['capabilities']['speculative'],context_limit=None)
        manager.models.append(entry)
    if (entry['family'],entry['format'])!=(spec['family'],spec['format']):
        raise ValueError('profile family/format differs from discovered model')
    entry.update({k:v for k,v in spec.items() if k in ('draft_path','capabilities')})
    manager.load(entry['id'],spec['settings'])


def run_command(args):
    key=os.environ.get(args.api_key_env)
    if args.host not in ('127.0.0.1','localhost','::1') and not key:raise ValueError(f'局域网服务请先设置 {args.api_key_env}。')
    data=Path(args.data_dir).resolve();manager=ModelManager(data/'workers',args.models_root)
    # Bind before starting a model; a busy port must never leave an orphan worker.
    server=make_worker_server(manager,Conversations(data/'chats.sqlite3'),args.host,args.port,key)
    try:
        if not getattr(args,'no_agent',False):
            from mana.agent.service import AgentService
            server.agent_service=AgentService(manager,data/'agents',getattr(args,'agent_workspace',None) or [PROJECT_ROOT],getattr(args,'agent_profile',None))
        if getattr(args,'profile',None):load_profile(manager,args.profile)
        url='http://'+('127.0.0.1' if args.host=='0.0.0.0' else args.host)+':'+str(server.server_port)
        print('Mana model worker: '+url,flush=True)
        server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        if getattr(server,'agent_service',None):server.agent_service.close()
        manager.stop();server.server_close()
