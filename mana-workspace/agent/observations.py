"""Detect unchanged local reads from actual receipts, including regrouped queries."""
import ast
import hashlib
import json
from pathlib import PurePath
import re
import time


def displayed_title(title):
    """Compare displayed text, preserving the original title and native window identity."""
    return title.translate({0x200b:None,0xfeff:None,0x200e:None,0x200f:None}).casefold()


def current_window(view, window):
    return (view.get('ok') is not False and view.get('window') == window
            and not view.get('minimized')
            and not any(row.get('focused') and row.get('window') != window
                        for row in view.get('related_windows', ())))


def settle_window(view, window, refresh, ready, check):
    """Wait for evidence using only bounded observations of the original window."""
    for delay in (.5, 1.0):
        if not current_window(view, window) or ready(view):
            break
        check()
        time.sleep(delay)
        check()
        view = refresh()
    return view


def _read_sql(text):
    statement = text.strip().rstrip(';').strip()
    if ';' in statement:
        return None
    if re.match(r'(?is)^select\s', statement) or re.fullmatch(
            r'(?is)pragma\s+(?:table_info|table_xinfo|index_list)\s*\([^()]+\)', statement):
        return statement
    return None


def _sqlite_reads(argv):
    """Recognize simple sqlite3 CLI or Python readbacks. Unknown code ends the comparison."""
    if len(argv) != 3:
        return None
    exe = PurePath(argv[0].replace('\\', '/')).name.lower().removesuffix('.exe')
    if exe == 'sqlite3':
        query = _read_sql(argv[2])
        return (argv[1], [query]) if query else None
    if exe not in ('python', 'python3') or argv[1] != '-c':
        return None
    try:
        tree = ast.parse(argv[2])
    except (SyntaxError, ValueError, RecursionError):
        return None
    databases, queries = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name != 'sqlite3' for alias in node.names):
                return None
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == 'print':
                continue
            if not isinstance(func, ast.Attribute):
                return None
            if func.attr in ('cursor', 'close', 'fetchall', 'fetchone') and not node.args and not node.keywords:
                continue
            if len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Constant):
                return None
            literal = node.args[0].value
            if not isinstance(literal, str):
                return None
            if func.attr == 'connect' and isinstance(func.value, ast.Name) and func.value.id == 'sqlite3':
                databases.append(literal)
            elif func.attr == 'execute' and _read_sql(literal):
                queries.append((node.lineno, node.col_offset, _read_sql(literal)))
            else:
                return None
        elif not isinstance(node, (ast.Module, ast.alias, ast.Assign, ast.Name, ast.Store,
                                   ast.Load, ast.Expr, ast.Attribute, ast.Constant)):
            return None
    return (databases[0], [q for _, _, q in sorted(queries)]) if len(databases) == 1 and queries else None


def _digest(value):
    return hashlib.sha256(value.encode('utf-8')).digest()


def _observations(name, args, receipt):
    if (name=='run_command' and args.get('name')=='test' and receipt.get('status')=='completed'
            and receipt.get('exit_code')==0 and not receipt.get('truncated')):
        # Timing metadata changes on every run. A repeated successful test
        # with identical output is not progress until another edit occurs.
        return {_digest(json.dumps([name,args,receipt.get('output')],sort_keys=True,ensure_ascii=False))}
    if name == 'browser_snapshot':
        # Element refs are ephemeral. Preserve semantic changes, including
        # a disabled button becoming enabled and changes to field values.
        rows = [{k:v for k,v in item.items() if k!='ref'} for item in receipt.get('elements', ())]
        state = {k:v for k,v in receipt.items() if k not in ('elements','observation','snapshot_id','timestamp')}
        if isinstance(state.get('focused_element'),dict):
            state['focused_element']={k:v for k,v in state['focused_element'].items() if k!='ref'}
        return {_digest(json.dumps([state,rows],sort_keys=True,ensure_ascii=False))}
    if name in ('desktop_windows','mcp_list_tools','browser_tabs'):
        return {_digest(json.dumps([name,args,receipt],sort_keys=True,ensure_ascii=False))}
    if name in ('desktop_click','desktop_drag','desktop_press','desktop_control','desktop_focus','desktop_scroll') and receipt.get('changed_fields') == []:
        view = receipt.get('after',{})
        if view.get('observation'):
            return _observations('desktop_observe', {'window':view.get('window')}, view)
    if name == 'desktop_observe':
        visible = receipt.get('visible_text') or {}
        evidence = [args.get('window'), receipt.get('screen_digest'), receipt.get('title'),
                    visible.get('text'), visible.get('accessibility_text'), receipt.get('visual'),
                    [(row.get('role'), row.get('label'), row.get('x'), row.get('y'), row.get('actions'), row.get('value'))
                     for row in receipt.get('controls', [])]]
        return {_digest(json.dumps(evidence, sort_keys=True, ensure_ascii=False))}
    if name in ('read_file', 'list_files', 'search_files'):
        key = json.dumps([name, args, receipt], sort_keys=True, ensure_ascii=False)
        return {_digest(key)}
    if name != 'exec_command' or receipt.get('truncated') or receipt.get('exit_code') != 0:
        return None
    reads = _sqlite_reads(args.get('argv', []))
    if not reads:
        return None
    db, queries = reads
    lines = (receipt.get('output') or '').strip().splitlines()
    # Keep each query paired with its own result. A combined/empty/multiline
    # display still detects exact repeats but cannot be split unambiguously.
    if len(queries) != len(lines):
        queries, lines = [json.dumps(queries)], ['\n'.join(lines)]
    return {_digest(json.dumps([args.get('cwd', '.'), db, query, line], ensure_ascii=False))
            for query, line in zip(queries, lines)}


class BrowserFailures:
    """Bound retries of a rejected action across snapshots with fresh refs."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = []

    def record(self, name, args, receipt, view):
        if name in ('pin_context','update_plan','remember'):
            return 0
        if (not name.startswith('browser_') or not view or receipt.get('form_submission')
                or receipt.get('downloads') or 'url' in receipt.get('changed_fields',())):
            self.reset()
            return 0
        self.history = self.history[-9:]
        self.history.append(None)
        if name not in ('browser_fill','browser_click','browser_press') or receipt.get('approval_denied') or receipt.get('skipped'):
            return 0
        controls = {e.get('ref'):{k:v for k,v in e.items() if k!='ref'}
                    for e in view.get('elements',())}
        if any(args[k] not in controls for k in ('ref','submit_ref') if k in args):
            return 0
        action = {k:controls[v] if k in ('ref','submit_ref') else v for k,v in args.items()}
        key = _digest(json.dumps([view.get('url'),view.get('text'),name,action],
                                 sort_keys=True,ensure_ascii=False))
        if receipt.get('ok'):
            self.history = [r for r in self.history if not r or r[0]!=key]
            return 0
        self.history[-1]=(key,_digest(str(receipt.get('error',''))))
        return self.history.count(self.history[-1])


class DesktopCycles:
    """Detect repeated navigation paths without keeping screenshots or typed text."""
    MAX_PERIOD = 12

    def __init__(self):
        self.reset()

    def reset(self):
        self.history = []
        self.window = self.observation = self.next_input = None
        self.denials = 0
        self.popup = self.failed_popup = self.avoid_focus = None

    @staticmethod
    def _gesture(name, args):
        if name == 'desktop_click':
            button=(str(args.get('modifier','')).casefold(),args.get('button','left'))
            if args.get('control') or args.get('label'):
                return (name, args.get('label') or args['control'], button)
            if all(type(args.get(k)) in (int,float) for k in ('x','y')):
                return (name, button, args['x'], args['y'])
        elif name == 'desktop_press':
            gesture = (name, str(args.get('key','')).casefold())
            return gesture if args.get('repeat',1)==1 else (*gesture, args['repeat'])
        elif name == 'desktop_drag':
            return (name, args.get('x'), args.get('y'), args.get('end_x'), args.get('end_y'))
        elif name == 'desktop_scroll':
            return (name, args.get('direction'), args.get('steps'))
        elif name == 'desktop_control' and not args.get('text'):
            return (name, args.get('action'), args.get('control'))
        return None

    @staticmethod
    def _matches(a, b):
        if not a or not b:
            return False
        if a[0] == b[0] == 'desktop_click' and len(a) == len(b) == 4:
            return a[1] == b[1] and abs(a[2]-b[2]) <= 6 and abs(a[3]-b[3]) <= 6
        return a == b

    def blocked(self, name, args):
        if (name == 'desktop_focus' and self.avoid_focus
                and (args.get('window') or args.get('observation')) == self.avoid_focus):
            self.denials += 1
            return True
        if (self.next_input and args.get('observation') == self.observation
                and self._matches(self.next_input, self._gesture(name, args))):
            self.denials += 1
            return True
        return False

    def record(self, name, args, receipt):
        """Warn at the end of the second traversal and suppress its next repeated input."""
        if name in ('update_plan','pin_context','remember','search_tools','desktop_windows'):
            return
        if not receipt.get('ok'):
            # Activating a transient popup can dismiss it. Its next instance gets a
            # new ID, so compare the opener, owner and resulting view, never reuse IDs.
            if name == 'desktop_focus' and self.popup and not receipt.get('skipped'):
                child, title, opener = self.popup
                view = receipt.get('after') or {}
                if (child == receipt.get('target_window_id') and view.get('focused')
                        and view.get('observation') and view.get('screen_digest')
                        and current_window(view,self.window) and not view.get('related_windows')):
                    closed = (self.window, view.get('title'), view['screen_digest'], title, opener)
                    previous = self.failed_popup
                    self.history.clear()
                    self.observation = view['observation']
                    self.popup = self.avoid_focus = self.next_input = None
                    repeated = previous and previous[0] == closed
                    self.failed_popup = (closed, 2 if repeated else 1)
                    if repeated:
                        return 2
            return
        gesture = self._gesture(name, args)
        if name == 'desktop_observe':
            view = receipt
        elif gesture:
            view = receipt.get('after') or {}
        else:
            self.reset()
            return
        window = view.get('window')
        digest = view.get('screen_digest')
        if not (window and digest and view.get('observation') and view.get('focused')
                and current_window(view, window)):
            self.reset()
            return
        screen = (view.get('title'),digest)
        # Some single-line editors toggle the same two values on Undo. A caret
        # blink or a changing copy outline must not hide this cycle. Never key a
        # general document undo on the visible portion of a long text document.
        field = view.get('focused_control') or {}
        text = field.get('value')
        if (gesture in (('desktop_press','ctrl+z'),('desktop_press','control+z'))
                and field.get('control') and field.get('role')=='Edit'
                and 'set_value' in field.get('actions',()) and isinstance(text,str)
                and len(text)<128 and '\n' not in text and not field.get('value_truncated')):
            screen = (view.get('title'),field['control'],_digest(text))
        if window != self.window:
            self.reset()
        if name == 'desktop_observe':
            if self.popup and not any(r.get('window') == self.popup[0] for r in view.get('related_windows',())):
                self.reset()
            if self.history and self.history[-1][1] != screen:
                self.reset()
            self.observation = view['observation']
            return
        if (self.history or self.failed_popup) and args.get('observation') != self.observation:
            self.reset()
        self.window, self.observation = window, view['observation']
        self.popup = self.avoid_focus = None
        children = view.get('related_windows', ())
        if (len(children) == 1 and children[0].get('window') and children[0].get('title')
                and not children[0].get('focused') and children[0]['window'] != window):
            self.popup = (children[0]['window'], children[0]['title'], gesture)
        if self.failed_popup:
            closed, times = self.failed_popup
            if not self.popup or (window, *screen, *self.popup[1:]) != closed:
                self.failed_popup = None
            elif times >= 2:
                self.avoid_focus = self.popup[0]
        self.next_input = None
        self.denials = 0
        self.history.append((gesture,screen))
        self.history = self.history[-2*self.MAX_PERIOD:]
        for period in range(2, len(self.history)//2+1):
            last = self.history[-period:]
            prev = self.history[-2*period:-period]
            if prev[-1][1] != screen or not all(self._matches(a[0],b[0]) for a,b in zip(last,prev)):
                continue
            # Require at least two distinct repeated views. Allow one transient
            # frame (e.g. a blinking caret), never an unmatched final view.
            matches = [a[1] for a,b in zip(last,prev) if a[1] == b[1]]
            if len(set(matches)) >= 2 and len(matches) >= period-1:
                self.next_input = last[0][0]
                return period


class ReadProgress:
    def __init__(self):
        self.reset()

    def reset(self):
        self.seen = {}
        self.repeats = 0

    def record(self, step, name, args, receipt):
        if name in ('update_plan', 'pin_context', 'remember'):
            return None
        keys = _observations(name, args, receipt) if receipt.get('ok') else None
        if not keys:
            # A write, an unknown command, new instructions, or an error can
            # make old evidence stale. Allow a fresh verification afterwards.
            self.reset()
            return 0
        if keys.issubset(self.seen):
            return max(self.seen[k] for k in keys)
        if len(self.seen) + len(keys) > 1024:
            self.reset()
        for key in keys:
            self.seen.setdefault(key, step)
        return 0

    def finish_round(self, observations):
        checked = [prior for prior in observations if prior is not None]
        if not checked:
            return 0
        self.repeats = self.repeats + 1 if all(checked) else 0
        return self.repeats
