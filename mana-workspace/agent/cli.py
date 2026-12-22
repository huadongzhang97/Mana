"""Single-command local agent. Model and child tools are owned by one timed supervisor."""
from mana.layout import project_path
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import uuid
import threading
import queue
from mana_engine.api import resolve_spec
from .storage import write_json
from .processes import ProcessTree, user_executable


def add_commands(commands):
    p = commands.add_parser('run', help='run a local tool-using task with durable traces')
    p.add_argument('--profile', default=str(project_path('configs/agents/qwen-q2.json')))
    p.add_argument('--workspace', required=True, help='existing local project; edits are confined by file tools')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--task')
    group.add_argument('--task-file')
    p.add_argument('--output', help='new run directory; default runs/agent/<timestamp-id>')
    p.add_argument('--max-steps', type=int, default=16)
    p.add_argument('--max-tokens', type=int, default=2048, help='initial output budget; truncated turns may retry up to model/context limits')
    p.add_argument('--timeout', type=int, help='optional active-time limit in seconds; by default only stalled execution times out')
    p.add_argument('--command-timeout', type=int, default=60)
    p.add_argument('--read-only', action='store_true', help='disable file edits and all command tools')
    p.add_argument('--verify', help='rerun this registered command after the final answer')
    p.add_argument('--plan', action='store_true', help='validate configuration and print tools without loading a model')
    p.add_argument('--permission', choices=('workspace','ask','read-only'), default='workspace')
    p.add_argument('--allow-exec', action='store_true', help='allow proposed argv commands after explicit approval')
    p.add_argument('--protocol', choices=('auto','native','json'), default='auto')
    p.add_argument('--max-total-tokens', type=int, default=32768)
    p.add_argument('--tool-discovery',choices=('auto','full'))
    p.add_argument('--context-mode',choices=('auto','rules','off'),help='auto: clear old tool payloads, then use the resident model to summarize')
    p.add_argument('--summary-tokens',type=int,help='maximum output tokens per context summary')
    p.add_argument('--no-auto-output-tokens',dest='auto_output_tokens',action='store_false',default=True)
    p = commands.add_parser('resume', help='continue a saved task without replaying uncertain operations')
    p.add_argument('--run', required=True);p.add_argument('--task');p.add_argument('--output')
    p.add_argument('--context-mode',choices=('auto','rules','off'))
    p.add_argument('--timeout',type=int);p.add_argument('--max-steps',type=int)
    p.add_argument('--no-auto-output-tokens',dest='auto_output_tokens',action='store_false',default=None)
    p.add_argument('--max-tokens',type=int);p.add_argument('--permission',choices=('workspace','ask','read-only'))
    p = commands.add_parser('inspect', help='show saved task result')
    p.add_argument('--run',required=True)
    p = commands.add_parser('rollback', help='restore recorded file changes if no later edits conflict')
    p.add_argument('--run',required=True)
    p = commands.add_parser('answer', help='answer a pending question from a noninteractive agent run')
    p.add_argument('--run',required=True);p.add_argument('--id',required=True)
    p.add_argument('--approve',choices=('yes','no'));p.add_argument('--text',default='')



def prepare(args):
    profile = Path(args.profile).resolve(strict=True)
    raw = json.loads(profile.read_text(encoding='utf-8-sig'))
    if raw.get('schema_version') != 1:
        raise ValueError('profile schema_version must be 1')
    spec = resolve_spec(dict(raw['model'], settings=raw.get('execution', {})), profile.parent)
    if not spec['capabilities'].get('agent_tools'):
        raise ValueError('this execution path has no agent adapter')
    workspace = Path(args.workspace).resolve(strict=True)
    if not workspace.is_dir(): raise ValueError('workspace must be a directory')
    task_path = Path(args.task_file).resolve(strict=True) if args.task_file else None
    task = task_path.read_text(encoding='utf-8-sig') if task_path else args.task
    if not isinstance(task, str) or not task.strip() or len(task) > 100000:
        raise ValueError('task must contain 1..100000 characters')
    from .limits import validate_limits
    timeout_mode='idle' if args.timeout is None else 'total'
    if args.timeout is None:args.timeout=spec['capabilities'].get('agent_timeout_seconds',900)
    validate_limits(vars(args),spec)
    commands = raw.get('commands', {})
    if not isinstance(commands, dict): raise ValueError('commands must be an object')
    resolved = {}
    for name, command in commands.items():
        if not isinstance(name, str) or not name or len(name) > 80:
            raise ValueError('invalid command name')
        if not isinstance(command, dict) or set(command)-{'argv','cwd','timeout_seconds'}:
            raise ValueError('command allows only argv, cwd, timeout_seconds')
        argv = command.get('argv')
        if not isinstance(argv, list) or not argv or not all(isinstance(v,str) and v and '\x00' not in v for v in argv):
            raise ValueError('command argv must be a nonempty string array')
        argv = list(argv)
        argv[0] = user_executable(argv[0])
        if Path(argv[0]).suffix.lower() in ('.bat', '.cmd'):
            raise ValueError('use an executable, not a batch file')
        timeout = command.get('timeout_seconds', args.command_timeout)
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 3600:
            raise ValueError('invalid command timeout')
        resolved[name] = dict(argv=argv, cwd=command.get('cwd','.'), timeout_seconds=timeout)
    if args.verify and args.verify not in resolved:
        raise ValueError('--verify must name a registered command')
    output = Path(args.output).resolve() if args.output else project_path('runs/agent')/(
        datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
    if output == workspace or output in workspace.parents:
        raise ValueError('output cannot be the workspace or its ancestor')
    protected = [str(project_path('runs/agent')),str(project_path('runs/studio'))] + [str(profile)] + ([str(task_path)] if task_path else [])
    from .tools import WorkspaceTools
    tools = WorkspaceTools(workspace, output, resolved, protected=protected)
    for command in resolved.values():
        if not tools.path(command['cwd'], directory=True).is_dir():
            raise ValueError('command cwd must be an existing workspace directory')
    permission='read-only' if args.read_only else args.permission
    if permission=='read-only' and args.verify:raise ValueError('read-only mode cannot run verification commands')
    if not 1<=args.max_total_tokens<=1000000:raise ValueError('invalid total token budget')
    domains=raw.get('network_domains',[])
    if not isinstance(domains,list) or any(not isinstance(d,str) or not d or '/' in d or ':' in d for d in domains):
        raise ValueError('network_domains must be exact HTTPS host names')
    instructions=''
    project_file=workspace/'AGENTS.md'
    if project_file.is_file():
        project_file=tools.path('AGENTS.md')
        instructions=project_file.read_text(encoding='utf-8-sig')[:16000]
    from .extensions_config import extensions_config
    extensions=extensions_config(raw.get('extensions'),profile.parent)
    from .context_config import context_options
    context=context_options(raw.get('context_management'))
    if getattr(args,'context_mode',None) is not None:context['mode']=args.context_mode
    if getattr(args,'summary_tokens',None) is not None:context['summary_tokens']=args.summary_tokens
    context=context_options(context)
    discovery=getattr(args,'tool_discovery',None) or raw.get('tool_discovery','auto')
    if discovery not in ('auto','full'):raise ValueError('invalid tool discovery mode')
    return dict(schema_version=2, tool_discovery=discovery, context_management=context, extensions=extensions, permission_mode=permission,allow_exec=args.allow_exec,protocol=args.protocol,
                max_total_tokens=args.max_total_tokens,auto_output_tokens=getattr(args,'auto_output_tokens',True),network_domains=[d.encode('idna').decode().lower() for d in domains],
                project_instructions=instructions,model=spec, workspace=str(workspace), task=task.strip(), output=str(output),
                commands=resolved, read_only=args.read_only, max_steps=args.max_steps, max_tokens=args.max_tokens,
                timeout=args.timeout, timeout_mode=timeout_mode, command_timeout=args.command_timeout, verify=args.verify,
                protected=protected, profile=str(profile))


def render_report(config, result, directory):
    lines = ['# Mana agent run', '', 'Status: **'+result['status']+'**',
             '', 'Workspace: '+config['workspace'], '', result.get('final_answer',''),
             '', '## Execution', '',
             '- Model turns: '+str(result.get('steps',0)),
             '- Tool calls: '+str(result.get('tool_calls',0)),
             '- Context compactions / fallback: %s / %s' % (result.get('compactions',0),result.get('context_fallbacks',0)),
             '- Summary output tokens / seconds (included in model totals): %s / %.2f' % (result.get('summary_output_tokens',0),result.get('summary_seconds',0)),
             '- Model time: %.2f s' % result.get('model_seconds',0),
             '- Tool time: %.2f s' % result.get('tool_seconds',0),
             '- Reused prompt tokens (sum over turns): '+str(result.get('reused_prompt_tokens',0)),
             '- Expert reads, prefill / decode: %s / %s bytes' % (
                 result.get('prefill_expert_read_bytes',0), result.get('decode_expert_read_bytes',0)),
             '', 'Completed means the model returned a final answer. Verified means only that the configured',
             'final command exited successfully; it is not an independent guarantee of task correctness.',
             'Each turn, tool result and file change is saved alongside this report.']
    if result.get('error'): lines += ['', 'Error: '+result['error']]
    for change in result.get('changes', []):
        lines += ['', '- Modified: '+change['path']+' — backup: '+change['backup']]
    if result.get('verification'):
        lines += ['', '## Final command', '', '~~~text', result['verification']['output'], '~~~']
    (directory/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def resume_config(directory,task=None,output=None):
    from .state import recover_history
    directory=Path(directory).resolve(strict=True)
    previous=json.loads((directory/'resolved.json').read_text(encoding='utf-8'))
    _,checkpoint=recover_history(directory)
    config=dict(previous,resume_from=str(directory),followup=task,
        initial_memory=checkpoint.get('memory',''),initial_plan=checkpoint.get('plan',[]),
        initial_context_pins=checkpoint.get('context_pins',{}),initial_selected_tools=checkpoint.get('selected_tools',[]))
    config['output']=str(Path(output).resolve()) if output else str(project_path('runs/agent')/(
        datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]))
    if task:config['task']=task
    return config


def run_command(args):
    if getattr(args,'command','run')=='inspect':
        print((Path(args.run)/'result.json').read_text(encoding='utf-8'));return 0
    if getattr(args,'command','run')=='rollback':
        from .history import rollback
        print(json.dumps(rollback(args.run),ensure_ascii=False,indent=2));return 0
    if getattr(args,'command','run')=='answer':
        from .control import answer
        answer(args.run,args.id,None if args.approve is None else args.approve=='yes',args.text);return 0
    if getattr(args,'command','run')=='resume':
        config=resume_config(args.run,args.task,args.output)
        default_timeout=config['model'].get('capabilities',{}).get('agent_timeout_seconds',900)
        config.setdefault('timeout_mode','idle' if config.get('timeout')==default_timeout else 'total')
        if args.timeout is not None:config['timeout_mode']='total'
        for key,value in [('timeout',args.timeout),('max_steps',args.max_steps),('max_tokens',args.max_tokens)]:
            if value is not None:
                if not 1<=value<=dict(timeout=86400,max_steps=100,max_tokens=8192)[key]:raise ValueError('invalid '+key)
                config[key]=value
        if getattr(args,'auto_output_tokens',None) is not None:config['auto_output_tokens']=args.auto_output_tokens
        if getattr(args,'context_mode',None) is not None:
            from .context_config import context_options
            config['context_management']=context_options(dict(config.get('context_management',{}),mode=args.context_mode))
        if args.permission:config['permission_mode']=args.permission
        config['read_only']=config.get('permission_mode')=='read-only'
        if config['read_only']:config['verify']=None
        config['model']=resolve_spec(config['model'])
        from .limits import validate_limits
        config.update(validate_limits(config,config['model']))
    else:
        config=prepare(args)
        if args.plan:
            from .extended_tools import AgentTools
            print(json.dumps(dict(config=config,tools=AgentTools(config,config['output']).definitions),ensure_ascii=False,indent=2))
            return 0
    return supervise(config)


def supervise(config):
    directory = Path(config['output'])
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory/'resolved.json', config)
    from mana.evaluation.provenance import source_manifest
    write_json(directory/'source.json', source_manifest())
    state = dict(status='running', started_at=time.time(), timeout_seconds=config['timeout'])
    tree = None
    print('Loading agent; workspace: '+config['workspace'], flush=True)
    print('Run records: '+str(directory), flush=True)
    from .control import ExecutionClock,timeout_message
    clock=ExecutionClock()
    cursors={}
    questions=set();responses=queue.Queue()

    def read_pending(path):
        if not path.is_file():return False
        row=json.loads(path.read_text(encoding='utf-8'))
        return row.get('status')=='pending' and not (path.parent/'answers'/(row['id']+'.json')).is_file()

    def progress():
        pending=directory/'interaction.json'
        for child_pending in (directory/'subagents').glob('*/interaction.json'):
            if read_pending(child_pending):
                pending=child_pending;break
        clock.waiting(read_pending(pending))
        if pending.exists():
            question=json.loads(pending.read_text(encoding='utf-8'))
            if question['status']=='pending' and question['id'] not in questions:
                questions.add(question['id'])
                print('\n'+json.dumps(question['payload'],ensure_ascii=False,indent=2),flush=True)
                if sys.stdin.isatty():
                    def prompt(q,question_directory):
                        try:
                            value=input('允许执行？[yes/no] ' if q['kind']=='approval' else '你的回答: ')
                            responses.put((q['id'],q['kind'],value,question_directory))
                        except (EOFError,KeyboardInterrupt):pass
                    threading.Thread(target=prompt,args=(question,str(pending.parent)),daemon=True).start()
                else:print('Waiting for mana agent answer --run '+str(pending.parent)+' --id '+question['id'],flush=True)
        while not responses.empty():
            ident,kind,value,question_directory=responses.get()
            from .control import answer
            answer(question_directory,ident,value.strip().lower() in ('yes','y','是','允许') if kind=='approval' else None,value)

        for path in [directory/'events.jsonl',*(directory/'subagents').glob('*/events.jsonl')]:
            if path.is_file():read_events(path)

    def read_events(path):
        with path.open('rb') as source:
            source.seek(cursors.get(path,0))
            while True:
                line = source.readline()
                if not line.endswith(b'\n'): break
                cursors[path] = source.tell()
                row = json.loads(line)
                clock.observe(row,path)
                if path.parent!=directory:continue
                if row['event']=='model_start': print('[turn %d] generating' % row['step'], flush=True)
                elif row['event']=='tool_start':
                    print('  tool: '+row['call']['function']['name'], flush=True)
                elif row['event']=='tool_result':
                    r = row['result']
                    print('  result: '+('ok' if r.get('ok') else r.get('error','failed'))
                          + (' (exit %s)' % r['exit_code'] if 'exit_code' in r else ''), flush=True)
                elif row['event']=='protocol_error': print('  protocol retry: '+row['error'], flush=True)

    try:
        with (directory/'engine.log').open('wb') as log:
            tree = ProcessTree('mana.agent.worker', config, log, log)
            state['pid'] = tree.proc.pid
            while tree.proc.poll() is None:
                progress()
                remaining=clock.remaining(config)
                if remaining<=0:
                    state['status'] = 'timeout'
                    state['error']=timeout_message(config['timeout'],{},config['task'],config.get('timeout_mode','total'))
                    break
                try: tree.proc.wait(timeout=min(.5, max(.01, remaining)))
                except subprocess.TimeoutExpired: pass
            if state['status']=='running':
                state['status'] = 'completed' if tree.proc.returncode == 0 else 'failed'
    except KeyboardInterrupt:
        state['status'] = 'cancelled'
    except Exception as exc:
        state.update(status='failed', error=repr(exc))
    finally:
        if tree:
            tree.close()
            from mana.evaluation.runner import cleanup
            cleanup(tree.proc,directory/'ownership.json')
            state['exit_code'] = tree.proc.returncode
        progress()
        state['finished_at'] = time.time()
        write_json(directory/'supervisor.json', state)
    path = directory/'result.json'
    result = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(status='failed')
    if state['status'] in ('timeout','cancelled') or result['status'] in ('loading','running'):
        result.update(status=state['status'], error=state.get('error', 'Worker stopped before task completion.'))
    elif state['status']=='failed' and result['status'] in ('completed','verified'):
        result.update(status='failed', error='Worker failed after producing a result; see engine.log.')
    result['changes'] = []
    from .history import change_receipts
    for receipt in sorted(change_receipts(directory)):
        change = json.loads(receipt.read_text(encoding='utf-8'))
        if change.get('status')=='applied': result['changes'].append(change)
    write_json(path, result)
    render_report(config, result, directory)
    print(result.get('final_answer',''), flush=True)
    print('Status: '+result['status']+'\nReport: '+str(directory/'report.md'), flush=True)
    return 0 if state['status']=='completed' and result['status'] in ('completed','verified') else 2
