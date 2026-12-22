"""Best-effort labels and hit boxes from the operating system accessibility tree."""
import json
import os
from pathlib import Path
import subprocess
import sys


def focused_control(rows):
    """Some native trees mark both the input and its enclosing panes focused."""
    marked = [row for row in rows if row.get('focused')]
    if len(marked) <= 1:
        return next(iter(marked), None)
    fields = [row for row in marked if row.get('control') and (row.get('actions') or row.get('keyboard_edit'))]
    if len(fields) != 1:
        return None
    field = fields[0]
    if not all(k in field for k in ('x','y','width','height')):
        return None
    for ancestor in marked:
        if ancestor is field:
            continue
        role = ancestor.get('role','').casefold()
        parent_id = ancestor.get('control','')
        # Two UIA subtrees can report local focus simultaneously. Accept only
        # an OS-confirmed edit and an inert, disjoint document in that case.
        if (role == 'document' and not ancestor.get('actions') and not ancestor.get('keyboard_only')
                and parent_id and parent_id != field['control'] and not ancestor.get('verified_keyboard_owner')
                and field.get('verified_keyboard_owner') is True and field.get('role') == 'Edit'
                and 'set_value' in field.get('actions', ()) and not field.get('disabled')
                and all(r.get('width', 0)>0 and r.get('height', 0)>0 and 'x' in r and 'y' in r
                        for r in (field, ancestor))
                and any(field[a]+field[s] <= ancestor[a] or ancestor[a]+ancestor[s] <= field[a]
                        for a,s in (('x','width'), ('y','height')))):
            continue
        # Some MSAA providers give the document frame only ROLE_SYSTEM_CLIENT.
        # Its child-index path, as well as its bounds, must enclose the field.
        legacy_container = (role == 'accessible' and parent_id.startswith('msaa:root') and
                            field['control'].startswith(parent_id + '.'))
        if (ancestor.get('actions') or not (legacy_container or role in ('pane','window','group','panel','frame'))
                or not all(k in ancestor for k in ('x','y','width','height'))):
            return None
        for axis, span in (('x','width'), ('y','height')):
            if ancestor[axis] > field[axis] or ancestor[axis] + ancestor[span] < field[axis] + field[span]:
                return None
    return field


def desktop_helper_environment():
    env = os.environ.copy()
    if sys.platform.startswith('linux') and getattr(sys, 'frozen', False):
        original = env.pop('LD_LIBRARY_PATH_ORIG', None)
        if original is None:
            env.pop('LD_LIBRARY_PATH', None)
        else:
            env['LD_LIBRARY_PATH'] = original
    return env


def _accessibility(handle, identity, title, action_args=None, query='', legacy=False):
    if os.name == 'nt':
        shell = Path(os.environ['SystemRoot']) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
        # Static source from this installation. Window data is passed as JSON on stdin.
        script = Path(__file__).with_name('desktop_legacy_accessibility.ps1' if legacy else 'desktop_controls.ps1').read_text(encoding='utf-8')
        argv = [str(shell), '-NoProfile', '-NonInteractive', '-Command', script]
        args = dict(hwnd=handle, pid=identity[0][1])
    else:
        if not identity[0]:
            return []
        argv = ['/usr/bin/python3', '-I', str(Path(__file__).with_name('desktop_atspi.py'))]
        args = dict(pid=identity[0], title=title)
    args.update(action_args or {})
    if query:
        args['query'] = query
    result = subprocess.run(argv, input=json.dumps(args).encode('ascii') + b'\n',
                            env=desktop_helper_environment(),
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=8 if action_args else 4,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), check=True)
    return json.loads(result.stdout)


def perform(handle, identity, title, control, action, text, query=''):
    args = dict(control=control['control'], label=control['label'], role=control['role'], action=action, text=text)
    try:
        if os.name=='nt' and control['control'].startswith('msaa:'):
            import win32gui
            left,top = win32gui.ClientToScreen(handle,(0,0))
            _,_,width,height = win32gui.GetClientRect(handle)
            args.update(client=[left,top,left+width,top+height],box=[left+control['x'],top+control['y'],
                        control['width'],control['height']])
            result = _accessibility(handle,identity,title,args,query=query,legacy=True)
        else:
            result = _accessibility(handle, identity, title, args, query=query)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ValueError('Control invocation could not be confirmed; observe the application before retrying') from exc
    if not isinstance(result, dict) or not result.get('performed'):
        raise ValueError('Control no longer supports this action')


def taskbar_button(handle, identity, title):
    try:
        result = _accessibility(handle, identity, title, {'taskbar_title': title})
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if isinstance(result, dict) and all(type(result.get(k)) is int for k in ('x', 'y', 'taskbar')):
        return result['taskbar'], (result['x'], result['y'])
    return None


class _ControlRows(list):
    """Only the iterable rows are input targets. Hints have no control IDs."""
    def __init__(self):
        super().__init__()
        self.scroll_hints = []


def read_controls(handle, identity, title, geometry, query=''):
    def collect(legacy):
        try:
            controls = _accessibility(handle, identity, title, query=query, legacy=legacy)
        except (OSError, ValueError, subprocess.SubprocessError):
            return []
        left, top, width, height = geometry
        rows = _ControlRows()
        for item in controls:
            if item.get('keyboard_only') and item.get('focused') and not item.get('actions'):
                rows.append(dict(item, x=0, y=0, width=0, height=0))
                continue
            x = max(0, item['x'] - left)
            y = max(0, item['y'] - top)
            right = min(width, item['x'] + item['width'] - left)
            bottom = min(height, item['y'] + item['height'] - top)
            if legacy and item.get('viewport'):
                item = dict(item)
                l,t,r,b = item.pop('viewport')
                l,t,r,b = max(0,l-left),max(0,t-top),min(width,r-left),min(height,b-top)
                if l>=r or t>=b:
                    continue
                if (len(rows.scroll_hints)<24 and item.get('label')
                        and not item.get('disabled') and max(x,l)<min(right,r) and
                        (y>=b or bottom<=t) and r-l>=32 and b-t>=32):
                    # Expose a scroll location only. An offscreen value is
                    # neither a reachable control nor evidence of an edit.
                    hint=dict(label=item['label'][:100],direction='down' if y>=b else 'up',
                              x=(l+r)//2,y=(t+b)//2)
                    if hint not in rows.scroll_hints:
                        rows.scroll_hints.append(hint)
                x,y,right,bottom=max(x,l),max(y,t),min(right,r),min(bottom,b)
            if x < right and y < bottom:
                rows.append(dict(item, x=x, y=y, width=right-x, height=bottom-y))
        return rows
    rows = collect(False)
    # Some UIA bridges expose just an anonymous pane while a menu is open.
    # The same window can still publish its actual controls through MSAA.
    if os.name == 'nt' and not any(r.get('actions') or r.get('value') or r.get('label') for r in rows):
        fallback=collect(True)
        return fallback if fallback or getattr(fallback,'scroll_hints',None) else rows
    return rows
