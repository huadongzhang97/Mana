"""Small, displayable facts about a model turn or a tool operation."""
import re
from pathlib import PurePosixPath
from urllib.parse import urlsplit


def generation_phase(raw, protocol, names):
    """Inspect protocol framing only. Proposed calls have not been executed."""
    if protocol == 'harmony':
        before, marker, tail = raw.rpartition('<|channel|>')
        header, separator, _ = tail.partition('<|message|>')
        if marker and header.startswith('analysis'):
            return {'phase':'reasoning'}
        if marker and separator and header.startswith(('commentary','final')):
            recipient = re.search(r'\bto=(?:functions\.)?([\w.-]+)', header)
            if not recipient:
                prefix = before.rsplit('<|start|>',1)[-1]
                if '<|message|>' not in prefix:
                    recipient = re.search(r'\bto=(?:functions\.)?([\w.-]+)', prefix)
            if recipient and recipient[1] in names:
                return {'phase':'tool_request','tool':recipient[1]}
            return {'phase':'composing'}
        return {'phase':'generating'}
    value = raw.lstrip()
    if value.startswith('<think>'):
        _, end, value = value.partition('</think>')
        if not end:
            return {'phase':'reasoning'}
    head = value.lstrip()[:512]
    if not head or head.startswith('<') and '>' not in head:
        return {'phase':'generating'}
    if head.startswith(('<tool_call>', '<minimax:tool_call>', '<｜DSML｜')):
        name = re.search(r'<function=([\w.-]+)>|<[^<>]*invoke name="([\w.-]+)">|'
                         r'<tool_call>\s*(?:\{\s*"name"\s*:\s*"([\w.-]+)"|([\w.-]+)\s*<)',head)
    elif protocol=='json' and re.search(r'"tool_calls"\s*:\s*\[\s*\{',head):
        name = re.search(r'"tool_calls"\s*:\s*\[\s*\{\s*"name"\s*:\s*"([\w.-]+)"',head)
    else:
        return {'phase':'composing'}
    tool = next((s for s in name.groups() if s in names),None) if name else None
    return {'phase':'tool_request', **({'tool':tool} if tool else {})}


def short(value):
    return ' '.join(value.split())[:100] if isinstance(value,str) else ''


def tool_action(call, window_targets):
    name = call['function']['name']
    args = call['function']['arguments']
    action = {'tool':name}
    target = ''
    if name == 'desktop_windows':
        target = args.get('application') or args.get('query')
    elif name.startswith('desktop_') and name!='desktop_open_url':
        target = window_targets.get(args.get('window') or args.get('observation'),'')
        if name=='desktop_observe' and args.get('read_text'):
            action['read_text']=True
    elif 'url' in args:
        try:
            target=urlsplit(args['url']).hostname
        except (TypeError,ValueError):
            pass
    elif 'path' in args:
        target=PurePosixPath(str(args['path']).replace('\\','/')).name
    elif name in ('run_command','spawn_agent','create_document','create_svg','generate_image'):
        target=args.get('name')
    elif name=='mcp_call':
        target=args.get('tool')
    if short(target):
        action['target']=short(target)
    return action


def window_text_outcome(view):
    if view.get('minimized'):
        return {'text_status':'minimized'}
    text = (view.get('visible_text') or {}).get('text', '')
    count = sum(bool(line.strip()) for line in text.splitlines())
    return {'lines':count} if count else {'text_status':'unreadable'}


def tool_outcome(action, result, window_targets):
    outcome=dict(action,ok=result.get('ok') is not False and result.get('exit_code') in (None,0)
                 and result.get('status') not in ('failed','timeout','cancelled','interrupted'))
    if not outcome['ok']:
        return outcome
    if action['tool']=='desktop_windows':
        windows=result.get('windows',[])
        window_targets.clear()
        for w in windows:
            window_targets[w['window']]=action.get('target') or short(w.get('title'))
        outcome['windows']=len(windows)
    elif action['tool']=='desktop_observe':
        if result.get('observation'):
            window_targets[result['observation']]=action.get('target') or short(result.get('title'))
        if action.get('read_text'):
            outcome.update(window_text_outcome(result))
    elif action['tool'].startswith('desktop_') and result.get('after'):
        after=result['after']
        window_targets[after['observation']]=action.get('target') or short(after.get('title'))
        outcome['refreshed']=True
        outcome['changed']=bool(result.get('changed_fields'))
        if 'visible_text' in after:
            outcome.update(window_text_outcome(after))
    elif action['tool'].startswith('desktop_') and result.get('refresh_error'):
        outcome['needs_observation']=True
    elif action['tool'].startswith('terminal_') and result.get('running') is True:
        outcome['running']=True
    elif action['tool']=='read_file' and isinstance(result.get('returned_lines'),int):
        outcome['lines']=result['returned_lines']
    return outcome
