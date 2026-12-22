"""Product tools and permission requests, independent of CLI or browser UI."""
import difflib
import json
import re
from pathlib import Path
from .processes import user_executable
import time
import uuid
from .tools import WorkspaceTools,sha,MAX_FILE
from .protocol import tool_definitions,validate_call
from .storage import write_json


from .extension_tools import ExtensionTools
from .desktop_tools import DesktopTools
from .observations import displayed_title
from .extensions_config import extensions_config


from .svg import SVGTools


from .artifacts import ArtifactTools
from .product_tools import ProductTools


from .subagents import SubagentTools,definitions as subagent_definitions


from .context_history import HistoryTools, HistoryStore, definitions as history_definitions


class AgentTools(HistoryTools,SubagentTools,ProductTools,ArtifactTools,SVGTools,DesktopTools,ExtensionTools,WorkspaceTools):
    def __init__(self,config,directory,interact=None):
        super().__init__(config['workspace'],directory,config.get('commands',{}),
                         config.get('permission_mode')=='read-only' or config.get('read_only',False),
                         config.get('command_timeout',60),config.get('protected',[]))
        self.mode=config.get('permission_mode','workspace')
        self.delivery_task=config.get('task','')
        self.device_policy = lambda: (self.mode, 0)
        self.device_grants = set()
        self._declined_windows = set()
        # A supplied window title names a particular document. It need not
        # match the executable name (portable builds and localized programs).
        titles = re.findall(r'(?im)^[ \t]*(?:window(?: title)?|窗口(?:标题)?)[ \t]*[:：][ \t]*([^\r\n|]{1,256})$',
                            config.get('task','').replace('\r\n','\n'))
        self._requested_window_title = titles[0].strip() if len(titles)==1 else ''
        from .visible_web import requested_url
        self.requested_website = requested_url(config.get('task',''))
        from .desktop_tools import count_terms
        self.desktop_count_terms=count_terms(config.get('task',''))
        self.desktop_text_chinese = any('\u4e00'<=c<='\u9fff' for c in config.get('task',''))
        self.desktop_dimensions = bool(re.search(r'\d{2,6}\s*[xX×*]\s*\d{2,6}', config.get('task','')))
        self.desktop_exact_code = bool(re.search(r'confirmation code|receipt code|confirmation id|验证码|确认码',
                                                config.get('task',''),re.I))
        self.allow_exec=config.get('allow_exec',False)
        self.image_inputs=bool(config.get('model',{}).get('capabilities',{}).get('image_input'))
        self.image_provider=config.get('model',{}).get('image_provider','')
        self.domains=config.get('network_domains',[])
        self.interact=interact
        self.plan=config.get('initial_plan',[])
        self.memory=config.get('initial_memory','')
        self.context_pins=dict(config.get('initial_context_pins',{}))
        self.history_store=HistoryStore(directory,config.get('resume_from'))
        self.extensions=extensions_config(config.get('extensions'))
        if config.get('_is_subagent'):
            self.extensions['desktop'] = False
        self._mcp_clients={};self._browser=None
        self.artifact_roots=[Path(r) for r in config.get('artifact_roots',[])]
        from .extension_tools import definitions
        from .product_tools import definitions as product_definitions
        self.definitions=product_definitions(self.extensions,self.read_only,self.allow_exec)+tool_definitions(self.read_only,self.commands,True,self.allow_exec,self.domains)+definitions(self.extensions,self.read_only)
        if self.image_inputs:
            from .protocol import function,STRING
            self.definitions.append(function('view_image','View the pixels of a PNG, JPEG or WebP session attachment '
                'using the configured API vision model. Requires one explicit approval to send the image.',
                dict(path=STRING),['path']))
        self.definitions+=history_definitions()
        if config.get('subagents_enabled',True) and not config.get('_is_subagent'):
            self.definitions+=subagent_definitions()
        from .tool_catalog import ToolCatalog,definition
        disabled=set(config.get('disabled_tools',[]))
        self.disabled_tools=disabled
        self.definitions=[d for d in self.definitions if d['function']['name'] not in disabled]
        discovery='full' if 'search_tools' in disabled else config.get('tool_discovery','auto')
        self.catalog=ToolCatalog(self.definitions,discovery,config.get('initial_selected_tools',[]),config.get('task',''))
        from .mcp_routing import matching_tools
        self.mcp_matches = matching_tools(config.get('task',''), self.extensions['mcp_servers'], self.read_only)
        if 'mcp_call' not in self.catalog.all or 'mcp_list_tools' not in self.catalog.all:
            self.mcp_matches = ()
        if 'search_tools' not in disabled:self.definitions+=[definition()]

    def context_definitions(self,messages):
        return self.catalog.visible(messages)

    def search_tools(self,query,limit=5):
        result=self.catalog.search(query,limit)
        reason=self.unavailable_reason(query)
        if reason:
            result.update(unavailable_reason=reason,next_action='Use a permitted alternative or explain this limit to the user.')
        return result

    def unavailable_reason(self,query):
        from .tool_catalog import TERMINAL, TOOL_GROUPS
        query=query.casefold().strip()
        names=self.catalog.all
        if query in names:
            return ''
        if query in self.disabled_tools:
            return f'The workspace tool policy disables {query}.'
        shell_query=query in TERMINAL or re.search(r'\b(?:shell|terminal|powershell|command.line|run (?:a |the )?(?:script|command)|execute (?:a |the )?script)\b|终端|命令行|运行脚本',query)
        if shell_query and (query in TERMINAL or not {'exec_command','terminal_start'} & names.keys()):
            if self.read_only:return 'This task has read-only permission. Shell execution is unavailable.'
            if not self.allow_exec:return 'Shell execution was not enabled for this task.'
            return 'The workspace tool policy disables the requested Shell operation.'
        if query in TOOL_GROUPS:
            return f'{query} is unavailable in the current workspace tool profile.'
        return ''

    def preview(self,call):
        name=call['function']['name'];args=call['function']['arguments']
        value=dict(call_id=call['id'],tool=name,arguments=args)
        if name.startswith('desktop_'):
            ref = args.get('observation') or args.get('window')
            value['target_window'] = getattr(self, '_desktop_labels', {}).get(ref, '')
            target_ref=ref
            state=getattr(self,'_desktop_state',None)
            if ref and state and ref==state.get('observation'):
                target_ref=state.get('options',{}).get('window')
            binding=getattr(self,'_desktop_bindings',{}).get(target_ref)
            if binding and target_ref in getattr(self,'_desktop_windows',set()):
                # Only the approval handler gets this tag. It never creates a grant.
                value.update(target_window_ref=target_ref,target_window_binding=binding)
        if name in ('replace_text','create_file','delete_file'):
            target=self.path(args['path'])
            before=self._read(target)[1] if target.exists() else ''
            if name=='replace_text':
                if not args['old_text'] or before.count(args['old_text'])!=1:raise ValueError('old_text must occur exactly once')
                after=before.replace(args['old_text'],args['new_text'],1)
            else:after=args.get('content','')
            value['diff']=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
                               fromfile=args['path'],tofile=args['path']))[:20000]
        if name=='run_command':
            if args['name'] not in self.commands:raise ValueError('unknown command')
            value['command']=self.commands[args['name']]
        if name=='view_image':
            value['image_provider']=self.image_provider
        return value

    def request(self,kind,payload):
        if not self.interact:return dict(approved=False,answer='',reason='interactive response required')
        return self.interact(kind,payload)

    def device_scope(self,name,args):
        if name.startswith('desktop_') and name != 'desktop_open_url':
            state = getattr(self, '_desktop_state', None)
            window = args.get('window')
            if state and args.get('observation') == state['observation']:
                window = state['options']['window']
            if window in getattr(self, '_desktop_windows', ()):
                anchor = getattr(self, '_desktop_parents', {}).get(window, window)
                return ('window',anchor), getattr(self,'_desktop_labels',{}).get(anchor,'')
            return None,''
        from .extensions_config import origin
        state = getattr(self, '_browser_state', None) or {}
        target = args.get('url')
        current = state.get('url')
        if not target and args.get('ref') and name=='browser_click':
            element = next((e for e in state.get('elements', ()) if e['ref'] == args['ref']),{})
            target = element.get('href')
        try:
            site = origin(target or current)
            if target and current and name=='browser_click' and origin(current)!=site:
                return ('transition',origin(current),site),site
            return ('site',site),site
        except (ValueError,TypeError,AttributeError):
            return None,''

    def _file_confirmation(self, name, args):
        """A grant for an editor must not authorize arbitrary Save As destinations."""
        state = getattr(self, '_desktop_state', None) or {}
        if not state.get('observation') or args.get('observation') != state['observation']:
            return False
        if name not in ('desktop_click','desktop_control','desktop_press','desktop_type'):
            return False
        if not (state.get('save_picker') or any(
                r.get('role') == 'Button' and re.fullmatch(
                    r'(overwrite|replace|覆盖|替换)(?:\s*[(（]\w[)）])?',
                    r.get('label','').replace('&','').strip(), re.I)
                for r in state.get('controls', ()))):
            return False
        if name == 'desktop_type':
            return bool(args.get('submit') or '\n' in args.get('text','') or '\r' in args.get('text',''))
        if name == 'desktop_control':
            return args.get('action') == 'invoke'
        if name == 'desktop_press':
            return args.get('key','').lower() not in ('tab','shift+tab','escape','esc','ctrl+a','backspace')
        return True

    def device_approval(self,name,args=None):
        mode, revision = self.device_policy()
        family = name.split('_',1)[0]
        if name == 'browser_upload':
            return True
        if mode == 'full':
            return False
        if self._file_confirmation(name,args or {}):
            return True
        scope,_ = self.device_scope(name,args or {})
        if scope and (family, revision, scope) in self.device_grants:
            return False
        if family == 'desktop':
            if name == 'desktop_open_url':
                from .visible_web import matches_requested_url
                return mode != 'auto' or not matches_requested_url(self.requested_website,(args or {}).get('url'))
            return mode != 'auto' or name not in ('desktop_windows','desktop_observe')
        if name in ('browser_click','browser_fill','browser_press'):
            return True
        return mode == 'ask' and name in ('browser_navigate','browser_new_tab')

    def _desktop_model_image(self, call, result):
        if not self.image_inputs:
            return
        observation = result.get('after', result)
        if not observation.get('observation'):
            return
        path = observation.get('path')
        if not path:
            result['model_image_status'] = 'not_captured'
            return
        approval = self.request('approval', dict(call_id=call['id'], tool='view_image',
            arguments={'path':path}, target_window=observation['title'], image_provider=self.image_provider))
        if not approval.get('approved'):
            result['model_image_status'] = 'denied'
            return
        self._check()
        try:
            result['mana_image'] = self.view_image(path)['mana_image']
            result['model_image_status'] = 'attached'
        except (ValueError, OSError) as exc:
            result['model_image_status'] = 'unavailable'
            result['model_image_error'] = str(exc)

    def execute(self,call):
        f=call['function'];name=f['name']
        validate_call(name,f['arguments'],self.definitions)
        try:
            # A caller may know a document's exact title before it has a window
            # token. Discovery and capture keep their individual permissions.
            if name in ('desktop_observe','desktop_focus') and 'window' in f['arguments']:
                title=f['arguments']['window']
                state=getattr(self,'_desktop_state',None) or {}
                window=state.get('options',{}).get('window')
                parents=getattr(self,'_desktop_parents',{})
                anchor=parents.get(window,window)
                labels=getattr(self,'_desktop_labels',{})
                live=getattr(self,'_desktop_windows',())
                if (name=='desktop_observe' and window in live and title not in live and
                        title == state.get('observation') == getattr(self,'_desktop_observation',None)):
                    # Refreshing the last frame is a read of the same window.
                    # Authorize the new capture against the actual window token.
                    title=window
                    f=dict(f,arguments=dict(f['arguments'],window=window))
                    call=dict(call,function=f)
                # A just-observed owned popup may not be enumerated among top-level
                # windows. Its opaque token still undergoes worker-side validation.
                known=[token for token in live if token in labels and displayed_title(labels[token])==displayed_title(title)]
                if len(known)==1 and anchor and parents.get(known[0])==anchor:
                    title=known[0]
                    f=dict(f,arguments=dict(f['arguments'],window=title))
                    call=dict(call,function=f)
                if (title not in getattr(self,'_desktop_windows',()) and 0 < len(title) <= 256
                        and any(c.isalpha() for c in title) and not re.fullmatch(r'[0-9a-fA-F]{12,}',title)
                        and 'desktop_windows' not in self.disabled_tools):
                    lookup=self.execute(dict(id=call['id']+'-find-window',
                        function=dict(name='desktop_windows',arguments=dict(query=title))))
                    if not lookup['ok']:
                        return lookup
                    matches=[row for row in lookup['windows'] if displayed_title(row['title'])==displayed_title(title)]
                    if len(matches)!=1:
                        return dict(ok=False,error='Use a window ID from desktop_windows. An exact, unique title is required.',
                                    windows=lookup['windows'])
                    f=dict(f,arguments=dict(f['arguments'],window=matches[0]['window']))
                    call=dict(call,function=f)
            if name.startswith('desktop_'):
                try:
                    self.validate_desktop_target(name, f['arguments'])
                except ValueError as exc:
                    # No window was resolved, no approval requested and no
                    # operation sent. Distinguish this from a worker failure.
                    return dict(ok=False,error=str(exc),invalid_desktop_target=True)
            if name=='create_file' and f['arguments']['path'].casefold().endswith('.json'):
                from .deliverables import version_conflict, workspace_outputs
                if f['arguments']['path'] in workspace_outputs(self.delivery_task)[1]:
                    try:
                        payload = json.loads(f['arguments']['content'])
                    except (ValueError, RecursionError):
                        return dict(ok=False,error='No file written. Supply valid JSON for the requested output.')
                    conflict=version_conflict(self.delivery_task,payload)
                    if conflict:
                        return dict(ok=False,error='No file written. '+conflict)
            if name=='create_file' and f['arguments']['path'].casefold().endswith(('.xlsx','.docx','.pptx')):
                return dict(ok=False, unsupported_document_format=True,
                            error='create_file writes plain text. Use create_document to build an Office attachment directly, without a placeholder.')
            if name.startswith('browser_') and 'ref' in f['arguments']:
                state = getattr(self, '_browser_state', None) or {}
                refs = {row['ref'] for row in state.get('elements', ())}
                if any(f['arguments'][key] not in refs for key in ('ref','submit_ref') if key in f['arguments']):
                    raise ValueError('Stale browser element. Take a fresh snapshot before acting.')
            if name=='ask_user':
                answer=self.request('question',dict(question=f['arguments']['question']))
                return dict(ok=True,answer=answer.get('answer',''))
            requires=self.extension_requires_approval(name,f['arguments']) or name in ('exec_command','terminal_start','terminal_write','browser_upload') or self.mode=='ask' and name in (
                'browser_navigate','replace_text','create_file','create_sqlite_database','delete_file','run_command')
            if self.mode=='auto' and name=='delete_file':requires=True
            device = name.startswith(('desktop_','browser_'))
            if name in ('desktop_focus','desktop_observe'):
                ref=f['arguments'].get('window')
                if ref and (self.device_policy()[1], ref) in self._declined_windows:
                    return dict(ok=False,approval_denied=True,repeat_denial=True,target_window_id=ref,
                                error='Window access was already declined. No new approval or interaction was attempted.')
            needs_approval = self.device_approval(name,f['arguments']) if device else (
                name=='view_image' or (requires and self.mode!='full'))
            if needs_approval:
                preview = self.preview(call)
                revision = self.device_policy()[1]
                scope,target = self.device_scope(name,f['arguments']) if device else (None,'')
                if device and self._file_confirmation(name, f['arguments']):
                    picker = self._desktop_state.get('save_picker') or {}
                    field = picker.get('filename_control')
                    current_name = next((r.get('value') for r in self._desktop_state.get('controls', ())
                                         if field and r.get('control') == field), None)
                    preview['file_dialog'] = dict(filename=current_name, confirm_once=True)
                elif scope and name != 'browser_upload':
                    preview['grant_family'] = name.split('_',1)[0]
                    preview['grant_target'] = target
                if device:
                    preview['approval_mode']=self.device_policy()[0]
                approval=self.request('approval',preview)
                if not approval.get('approved'):
                    if name in ('desktop_focus','desktop_observe') and f['arguments'].get('window'):
                        ref=f['arguments']['window']
                        self._declined_windows.add((revision,ref))
                        return dict(ok=False,approval_denied=True,target_window_id=ref,
                                    error='Window access was declined. Do not retry this window. If you chose the '
                                          'wrong target, look up the requested document by title without the '
                                          'application filter. Otherwise report the access limitation.')
                    return dict(ok=False,error='User denied this operation.',approval_denied=True)
                if preview.get('grant_family') and approval.get('grant_family') == preview['grant_family']:
                    self.device_grants.add((preview['grant_family'],revision,scope))
            if getattr(self,'check_cancel',None):self.check_cancel()
            lock=getattr(self,'mutation_lock',None)
            if lock and name in ('replace_text','create_file','create_sqlite_database','delete_file','run_command','exec_command','terminal_start','terminal_write'):
                while not lock.acquire(timeout=.1):self._check()
                try:
                    self._check()
                    result={'ok':True,**getattr(self,name)(**f['arguments'])}
                finally:lock.release()
            elif name.startswith(('desktop_','browser_')):
                device='desktop' if name.startswith('desktop_') else 'browser'
                activity=self.directory/'device-activity.json'
                write_json(activity,dict(device=device,tool=name,active=True,time=time.time()))
                try:result={'ok':True,**getattr(self,name)(**f['arguments'])}
                finally:write_json(activity,dict(device=device,tool=name,active=False,time=time.time()))
                if device == 'desktop':
                    self._desktop_model_image(call, result)
            else:result={'ok':True,**getattr(self,name)(**f['arguments'])}
            if not hasattr(self,'artifacts'):self.artifacts=[]
            incoming=([result['artifact']] if result.get('artifact') else [])+[d['artifact'] for d in result.get('downloads',[]) if d.get('artifact')]
            for item in incoming:
                if not any(a['name']==item['name'] for a in self.artifacts):self.artifacts.append(item)
            return result
        except (ValueError,OSError,UnicodeError) as exc:
            if isinstance(exc, (TimeoutError, BrokenPipeError)) or isinstance(exc.__cause__, (TimeoutError, BrokenPipeError)):
                return dict(ok=False,error=str(exc),outcome_unknown=True)
            return dict(ok=False,error=str(exc))

    def update_plan(self,steps):
        if not steps or len(steps)>30:raise ValueError('plan must contain 1..30 steps')
        if sum(s['status']=='in_progress' for s in steps)>1:raise ValueError('at most one step may be in_progress')
        self.plan=steps
        write_json(self.directory/'plan.json',steps)
        return dict(steps=steps)

    def remember(self,text):
        if len(text)>8000:raise ValueError('memory must be at most 8000 characters')
        self.memory=text
        write_json(self.directory/'memory.json',dict(text=text))
        return dict(saved=True)

    def create_sqlite_database(self,path,files,views=(),decimal_places=None):
        from .sqlite_database import create_database
        return create_database(self,path,files,views,decimal_places)

    def exec_command(self,argv,cwd='.',retry_of=None):
        if self.read_only or not self.allow_exec:raise ValueError('ad hoc commands are disabled')
        if not argv or any(not isinstance(s,str) or not s or '\0' in s for s in argv):raise ValueError('invalid argv')
        argv=list(argv)
        def script_digest():
            from .completion import python_body_digest
            if not re.fullmatch(r'(?i)python(?:3)?(?:\.exe)?',Path(argv[0]).name):
                return None
            if len(argv)==3 and argv[1]=='-c':
                return python_body_digest(argv[2])
            if len(argv)==2 and argv[1].lower().endswith('.py'):
                try:
                    target=self.path(str(Path(cwd)/argv[1]))
                    return python_body_digest(self._read(target)[1])
                except (OSError,ValueError):
                    pass
            return None
        before=script_digest()
        argv[0]=user_executable(argv[0])
        if Path(argv[0]).suffix.lower() in ('.bat','.cmd'):raise ValueError('use an executable')
        key='approved-'+uuid.uuid4().hex
        self.commands[key]=dict(argv=argv,cwd=cwd,timeout_seconds=self.command_timeout)
        try:
            result=self.run_command(key)
            if before and result.get('exit_code')==0 and script_digest()==before:
                result['executed_python_body_sha256']=before
            return result
        finally:del self.commands[key]

    def delete_file(self,path):
        if self.read_only:raise ValueError('file modifications are disabled')
        target=self.path(path)
        before,_=self._read(target)
        if self.read_hashes.get(str(target))!=sha(before):raise ValueError('read this file before deleting')
        folder=self.directory/'changes'/('delete-'+uuid.uuid4().hex)
        folder.mkdir(parents=True)
        (folder/'before').write_bytes(before)
        (folder/'after').write_bytes(b'')
        (folder/'change.diff').write_text(''.join(difflib.unified_diff(before.decode().splitlines(True),[],
            fromfile=path,tofile=path)),encoding='utf-8')
        record=dict(id=folder.name,path=path,before_sha256=sha(before),after_sha256=None,
                    backup=str(folder),operation='delete',status='prepared')
        write_json(folder/'receipt.json',record)
        if target.read_bytes()!=before:raise ValueError('file changed during delete')
        target.unlink()
        record['status']='applied';write_json(folder/'receipt.json',record)
        self.changes.append(record)
        return dict(deleted=path,backup=str(folder))

    def fetch_url(self,url):
        from .network import fetch
        return fetch(url,self.domains)
