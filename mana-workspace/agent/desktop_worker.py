"""Single-agent desktop session. Native handles never cross the tool boundary."""
import json
import hashlib
import os
import re
import secrets
import sys
import tempfile
import time
from itertools import islice
from pathlib import Path

from .desktop_keys import shortcut
from .desktop_accessibility import focused_control
from .observations import displayed_title


def native_backend():
    if os.name == 'nt':
        from .desktop_windows import WindowsDesktop
        return WindowsDesktop()
    if sys.platform.startswith('linux') and os.environ.get('DISPLAY'):
        from .desktop_x11 import X11Desktop
        return X11Desktop()
    raise ValueError('Desktop tools require an interactive Windows session or a Linux X11/XWayland display')


class DesktopSession:
    @staticmethod
    def _persistent_tree_selection(field, rows, *, before_click=False):
        """Legacy trees can keep their selected item marked after a focus click."""
        other = [r for r in rows if r.get('focused') and r is not field and
                 (not before_click or r.get('role')=='TreeItem')]
        if (len(other)!=1 or not field.get('control','').startswith('msaa:')
                or field.get('role') not in ('Edit','Spinner') or 'set_value' not in field.get('actions',())):
            return
        row = other[0]
        if (row.get('role')!='TreeItem' or row.get('value')!='selected'
                or not row.get('control','').startswith('msaa:') or row.get('disabled')):
            return
        if not any(field[pos]+field[size]<=row[pos] or row[pos]+row[size]<=field[pos]
                   for pos,size in (('x','width'),('y','height'))):
            return
        return tuple(row.get(k) for k in ('control','label','value','x','y','width','height','expanded','actions'))

    def _focus_visible_edit(self, target, title, geometry, observed):
        from .desktop_accessibility import read_controls
        handle=target[0]
        keys=('control','role','label','x','y','width','height','actions')
        rows=[]
        def matching():
            nonlocal rows
            rows=read_controls(*target,title,geometry,query=self.control_query)
            hits=[row for row in rows if all(row.get(k)==observed.get(k) for k in keys)]
            return hits[0] if len(hits)==1 else None
        field=matching()
        if not field or not self.backend.focused(handle) or self.backend.describe(*target)!=(title,geometry):
            raise ValueError('The editable field or window changed before focus. No text was sent.')
        prior=self._persistent_tree_selection(field,rows,before_click=True)
        if not field.get('focused') or prior:
            self.backend.pointer(handle,field['x']+field['width']//2,field['y']+field['height']//2,'left',0)
            field=matching()
            if prior and field and field.get('focused') and self._persistent_tree_selection(field,rows)==prior:
                field=dict(field,unchanged_selection=prior)
        if not field or not field.get('focused') or not self.backend.focused(handle):
            raise ValueError('The editable field did not receive keyboard focus. Inspect its current control or popup. No text was sent.')
        return field

    def _mark_keyboard_edit(self, target, rows):
        # UIA can expose the child HWND as a focused Pane and mark its
        # enclosing client focused too. Never fabricate a ValuePattern.
        probe = getattr(self.backend, 'native_edit_target', None)
        if not probe:
            return
        panes = [r for r in rows if r.get('focused') and r.get('role') == 'Pane'
                 and not r.get('actions') and r.get('control','').startswith('42.')]
        if not panes:
            return
        child = probe(*target)
        matches = [r for r in panes if child and r['control'] == '42.' + str(child)]
        if len(matches) == 1:
            matches[0]['keyboard_edit'] = True

    def _same_edit_field(self,target,title,geometry,observed):
        from .desktop_accessibility import read_controls
        if not observed or not (observed.get('keyboard_edit') or 'set_value' in observed.get('actions',())):
            return False
        if not observed.get('keyboard_edit') and observed.get('role','').casefold() not in (
                'edit', 'entry', 'combobox', 'combo box', 'spinner', 'spin button', 'spinbutton') and not observed.get('single_line'):
            return False
        fields=read_controls(*target,title,geometry,query=self.control_query)
        self._mark_keyboard_edit(target, fields)
        field = focused_control(fields)
        if field is None and observed.get('unchanged_selection'):
            # Only for a targeted set_value after a physical focus click.
            # Recheck both the edit and the selection on both reads.
            edits = [r for r in fields if r.get('focused') and r.get('control')==observed['control']]
            if len(edits)==1 and self._persistent_tree_selection(edits[0],fields)==observed['unchanged_selection']:
                field=edits[0]
        return field is not None and all(field.get(k)==observed.get(k) for k in
                                         ('control','role','label','value','x','y','width','height','actions','keyboard_edit'))

    def _select_field_text(self, target, title, geometry, field, focus):
        handle = target[0]
        if (not focus or not self._same_edit_field(target, title, geometry, field)
                or self.backend.keyboard_target(handle) != focus):
            raise ValueError('Replacement needs the same focused, editable control; no input was sent')
        self.backend.press(handle, 'Ctrl+A')
        if (not self._same_edit_field(target, title, geometry, field)
                or self.backend.keyboard_target(handle) != focus
                or self.backend.describe(*target) != (title, geometry)):
            raise ValueError('Selection was sent but the target changed. No text was typed.')

    def __init__(self, backend, read_only=False):
        self.backend = backend
        self.read_only = read_only
        self.windows = {}
        self.parents = {}
        self.latest = None
        self.frame_digest = None
        self.last_point = None
        self.indicator = backend.make_indicator() if hasattr(backend, 'make_indicator') else None

    def related_windows(self, anchor):
        existing = [token for token, parent in self.parents.items() if parent == anchor]
        found = getattr(self.backend, 'related', None)
        rows = []
        if found:
            for handle, identity, title in islice(found(*self.windows[anchor]), 6):
                target = (handle, identity)
                token = next((key for key in existing if self.windows[key] == target), None)
                if token:
                    existing.remove(token)
                else:
                    token = secrets.token_hex(12)
                self.windows[token] = target
                self.parents[token] = anchor
                row = dict(window=token, title=title[:256], focused=self.backend.focused(handle))
                if not row['focused'] and getattr(self.backend, 'pointer_active', self.backend.focused)(handle):
                    row['pointer_only'] = True
                rows.append(row)
        for token in existing:
            del self.windows[token]
            del self.parents[token]
        return rows

    def indicate(self,target,geometry,point=None):
        handle, identity = target
        if point is not None:
            point = (max(0,min(geometry[2]-1,point[0])), max(0,min(geometry[3]-1,point[1])))
            self.last_point=(handle,geometry,point)
        elif self.last_point and self.last_point[:2]==(handle,geometry):
            point=self.last_point[2]
        else:
            point=(min(16,geometry[2]-1),min(16,geometry[3]-1))
        if self.indicator:
            self.indicator.show(handle,identity,point)

    def dispatch(self, method, params):
        try:
            return self._dispatch(method, params)
        except Exception:
            if self.indicator:
                self.indicator.hide()
            raise
        finally:
            if self.indicator:
                self.indicator.finish()

    def _dispatch(self, method, params):
        if method == 'windows':
            query = params.get('query', '')
            if not isinstance(query, str) or len(query) > 256:
                raise ValueError('Title query must have at most 256 characters')
            application = params.get('application','')
            if not isinstance(application,str) or len(application)>128:
                raise ValueError('Invalid application name')
            if self.indicator:
                self.indicator.show()
            self.latest = None
            # A search filters the reply, not the lifetime of previously issued
            # window references. Observe/input receipts still belong to one frame.
            inventory = list(self.backend.windows())
            live = {handle: (identity, title[:256]) for handle, identity, title in inventory}
            # pywin32 can return a list for (thread ID, process ID). Match the
            # backend identity by equality; only the native handle is a map key.
            surviving = {key: (handle, identity) for key, (handle, identity) in self.windows.items()
                         if handle in live and live[handle][0] == identity}
            self.windows = {key: target for key, target in surviving.items()
                            if key not in self.parents or self.parents[key] in surviving}
            self.parents = {key: parent for key, parent in self.parents.items() if key in self.windows}
            top_level = {target[0]: key for key, target in self.windows.items() if key not in self.parents}
            rows = []
            for handle, identity, title in inventory:
                if application and self.backend.application(identity).casefold()!=application.casefold():
                    continue
                if displayed_title(query) in displayed_title(title):
                    target = (handle, identity)
                    token = top_level.get(handle)
                    if token is None:
                        token = top_level[handle] = secrets.token_hex(12)
                        self.windows[token] = target
                    row = dict(window=token, title=title[:256], focused=self.backend.focused(handle))
                    minimized = getattr(self.backend, 'minimized', None)
                    if minimized:
                        row['minimized'] = minimized(handle)
                    rows.append(row)
                    if len(rows) == 100:
                        break
            return dict(windows=rows, backend=self.backend.name,
                        _live_bindings={key:self.backend.binding(key,*target) for key,target in self.windows.items()}
                        if hasattr(self.backend,'binding') else {},
                        _live_labels={key: live[target[0]][1] for key, target in self.windows.items()})
        if method == 'observe':
            self.latest = None
            self.frame_digest = None
            window = params['window']
            parent = self.parents.get(window)
            if parent:
                self.related_windows(parent)
            target = self.windows.get(window)
            if not target:
                raise ValueError('List windows again to obtain a current reference')
            title, geometry = self.backend.describe(*target)
            if geometry is None:
                if self.indicator:
                    self.indicator.hide()
                token = secrets.token_hex(12)
                self.latest = (token, window, target, title, None, time.monotonic())
                self.controls = {}
                return dict(observation=token, title=title[:256], minimized=True, focused=False,
                            parent_window=parent, related_windows=[], controls=[])
            _, _, width, height = geometry
            output = params.get('output')
            if min(width, height) < 1 or (output and width * height > 12000000):
                raise ValueError('Window capture is limited to 12 megapixels')
            self.indicate(target,geometry)
            labels = []
            query = params.get('query', '')
            navigation_only = False
            inactive_matches = False
            scroll_hints = []
            # A role in a search such as "Transfer interval input textbox" is
            # often separate from the field's accessible name. Search once,
            # then prefer controls whose full name or group literally matches.
            qualified = re.fullmatch(r'(.+?)((?:\s+(?:input|textbox|field|button|checkbox|slider|spinner|combobox))+)', query, re.I)
            name_query = qualified[1] if qualified and not re.fullmatch(
                r'(?:input|text|field|button|check|combo)', qualified[1], re.I) else query
            if params.get('controls', True):
                from .desktop_accessibility import read_controls
                labels = read_controls(*target, title, geometry, query=name_query) if name_query else read_controls(*target, title, geometry)
                scroll_hints = getattr(labels, 'scroll_hints', [])
                if name_query != query:
                    literal = [row for row in labels if any(query.casefold() in str(row.get(key,'')).casefold()
                               for key in ('label','group_label'))]
                    labels = literal or labels
                if name_query and not scroll_hints and (not labels or all(r.get('disabled') for r in labels)):
                    # A filter does not search other tabs or views. Return live
                    # navigation affordances separately from a positive match.
                    exposed = read_controls(*target, title, geometry)
                    from .desktop_readback import navigation_filter
                    search = navigation_filter(exposed)
                    navigation = [row for row in exposed if row.get('label') and
                              (row.get('role') in ('RadioButton','TabItem','TreeItem','radio button','page tab','tree item') or
                               row.get('role') == 'Edit' and re.search(
                                   r'\b(search|filter|find)\b|搜索|查找|筛选', row['label'], re.I))]
                    if search:
                        navigation.insert(0,search)
                    if navigation:
                        # Action validation must use the same unfiltered provider.
                        inactive_matches = bool(labels)
                        navigation_only = not inactive_matches
                        labels = labels + [r for r in navigation if r not in labels]
                        name_query = ''
            # Reading the accessibility provider can take long enough for a
            # dismissed menu to disappear. Ground OCR clicks in the last frame,
            # after that read, rather than showing the former menu as clickable.
            if output:
                self.backend.capture(target[0], width, height, output)
                if not self.read_only and Path(output).is_file():
                    self.frame_digest=hashlib.sha256(Path(output).read_bytes()).digest()
            if self.backend.describe(*target) != (title, geometry):
                raise ValueError('Window changed during capture; observe again')
            token = secrets.token_hex(12)
            related = self.related_windows(parent or window)
            if window not in self.windows:
                raise ValueError('Related window closed; observe its parent window')
            self.latest = (token, window, target, title, geometry, time.monotonic())
            # Static labels and placeholders can be valid mouse targets. Native
            # action invocation still requires an explicitly advertised action.
            self.controls = {c['control']: c for c in labels if c.get('control') and not c.get('keyboard_only')}
            self.control_query = name_query
            self._mark_keyboard_edit(target, labels)
            self.observed_focus = focused_control(labels)
            pointer_only = any(row['window']==window and row.get('pointer_only') for row in related)
            return dict(observation=token, title=title[:256], width=width, height=height,
                        **({'pointer_only':True} if pointer_only else {}),
                        parent_window=parent, related_windows=related,
                        controls=labels, focused=self.backend.focused(target[0]), origin='top-left client pixel',
                        **({'search_miss':True} if navigation_only else {}),
                        **({'scroll_hints':scroll_hints} if scroll_hints else {}),
                        **({'matches_disabled':True} if inactive_matches else {}),
                        **({'control_name_query':name_query} if name_query != query else {}))
        if self.read_only or method not in ('control', 'focus', 'click', 'drag', 'scroll', 'type', 'press', 'insert_json'):
            raise ValueError('Desktop operation not permitted')
        if not self.latest or self.latest[0] != params.get('observation'):
            raise ValueError('Observe the target window before each action')
        _, window, target, title, geometry, observed = self.latest
        self.latest = None
        if self.backend.describe(*target) != (title, geometry):
            raise ValueError('Observation expired or window changed; observe again')
        revalidated=False
        if time.monotonic() - observed > 180:
            # A slow local model may return a click after the observation lease.
            # Recapture the entire same window before input; any changed pixel,
            # geometry or missing capture requires a new decision by the agent.
            if method in ('click','drag','scroll','press','type') and geometry and self.frame_digest:
                with tempfile.TemporaryDirectory() as folder:
                    fresh=Path(folder)/'window.png'
                    self.backend.capture(target[0],geometry[2],geometry[3],str(fresh))
                    revalidated=(hashlib.sha256(fresh.read_bytes()).digest()==self.frame_digest
                                 and self.backend.describe(*target)==(title,geometry))
            if geometry and (method=='control' or revalidated and method in ('type','press')):
                from .desktop_accessibility import read_controls
                old = (self.controls.get(params.get('control')) if method=='control' else
                       getattr(self,'observed_focus',None))
                live = read_controls(*target,title,geometry,query=self.control_query) if old else []
                same = [c for c in live if c.get('control')==old['control']]
                keys = ('control','label','role','value','x','y','width','height','actions','focused')
                revalidated = (len(same)==1 and all(same[0].get(k)==old.get(k) for k in keys)
                               and (method=='control' or self.backend.focused(target[0]))
                               and self.backend.describe(*target)==(title,geometry))
            if not revalidated:
                raise ValueError('Observation expired or window changed; observe again')
        handle = target[0]
        if geometry is None and method != 'focus':
            raise ValueError('Window is minimized; focus it and inspect its restored contents before applying input')
        related = self.related_windows(self.parents.get(window, window))
        if window not in self.windows:
            raise ValueError('Related window closed; observe its parent window')
        if method in ('press','type','insert_json','drag') and any(
                r['window'] == window and r.get('pointer_only') for r in related):
            raise ValueError('This popup has no keyboard focus. Click a visible option on the popup, '
                             'or observe its focused owner before sending keyboard input.')
        if not self.backend.focused(handle) and any(row['focused'] and row['window'] != window for row in related):
            raise ValueError('A related window has focus; observe it before applying input')
        def mark(point=None):
            self.indicate(target,geometry,point)
            if self.backend.describe(*target) != (title,geometry):
                raise ValueError('Target moved during indication; observe again')

        document_edit = None
        if method == 'insert_json':
            from .desktop_json import edit_document
            mark()
            document_edit = edit_document(self.backend,target,title,geometry,self.observed_focus,
                                          params['document'],params['assignments'],params.get('save',False))
        elif method == 'control':
            from .desktop_accessibility import perform
            control = self.controls.get(params['control'])
            action, text = params['action'], params.get('text', '')
            if not control or action not in control['actions']:
                raise ValueError('Use an action advertised on the latest observed control')
            if not isinstance(text, str) or len(text) > 2048 or (action != 'set_value' and text):
                raise ValueError('Invalid control text')
            point = (control['x']+control['width']//2,control['y']+control['height']//2)
            mark(point)
            native_choice = ((action == 'invoke' and control.get('role') in ('CheckBox','RadioButton'))
                             or (action == 'select' and control.get('role') in ('TreeItem','TabItem')))
            if (native_choice and control['control'].startswith('msaa:') and self.backend.focused(handle)):
                # Some legacy default actions change only the check state,
                # bypassing the click signal which updates the dependent view.
                # Choose one route before dispatch. Never toggle a second time.
                from .desktop_accessibility import read_controls
                rows = read_controls(*target, title, geometry, query=self.control_query)
                keys = ('control','label','role','value','x','y','width','height','actions','expanded','disabled')
                matches = [r for r in rows if all(r.get(k)==control.get(k) for k in keys)]
                if (len(matches) != 1 or not self.backend.focused(handle)
                        or self.backend.describe(*target) != (title, geometry)
                        or not (0 <= point[0] < geometry[2] and 0 <= point[1] < geometry[3])):
                    raise ValueError('The option or its window changed. Observe again before activating it.')
                self.backend.pointer(handle, *point, 'left', 0)
            elif (action == 'set_value' and control['control'].startswith('msaa:')
                    and control.get('role') in ('Edit','Spinner') and (control.get('focused') or self.backend.focused(handle))
                    and text and all(ch.isprintable() for ch in text)):
                # A legacy accessibility setter can echo text without delivering the
                # edit notification used by a surrounding picker to apply the value.
                if (not control.get('focused') or
                        self._persistent_tree_selection(control,self.controls.values(),before_click=True)):
                    control=self._focus_visible_edit(target,title,geometry,control)
                focus = self.backend.keyboard_target(handle)
                self._select_field_text(target, title, geometry, control, focus)
                self.backend.type_text(handle, text)
            else:
                perform(*target, title, control, action, text, query=self.control_query)
        elif method == 'focus':
            if any(r['window']==window and r.get('pointer_only') for r in related):
                raise ValueError('This popup takes pointer input without keyboard focus. Use its current controls or click a visible option directly.')
            self.backend.activate(handle)
            _, restored = self.backend.describe(*target)
            if restored:
                self.indicate(target,restored)
        else:
            ready_for_input=(getattr(self.backend,'pointer_active',self.backend.focused)
                             if method in ('click','scroll') else self.backend.focused)
            if not ready_for_input(handle):
                if params.get('activate', True) is not True:
                    raise ValueError('Target is not foreground; observe and focus it first')
                self.backend.activate(handle)
                if not self.backend.focused(handle) or self.backend.describe(*target) != (title, geometry):
                    raise ValueError('Window changed on activation; observe again')
            if method == 'drag':
                from .desktop_drag import drag_path
                path = drag_path(geometry, *(params.get(k) for k in ('x','y','end_x','end_y')))
                mark(path[0])

                def track(point):
                    # An edit can add a dirty marker to the title during the drag.
                    if self.backend.describe(*target)[1] != geometry or not self.backend.focused(handle):
                        raise ValueError('Window moved or lost focus during drag. Inspect before retrying.')
                    self.indicate(target, geometry, point)

                self.backend.drag(handle, path, track)
            elif method in ('click', 'scroll'):
                x, y = params['x'], params['y']
                if not (type(x) is int and 0 <= x < geometry[2] and type(y) is int and 0 <= y < geometry[3]):
                    raise ValueError('Point outside the observed window')
                button, steps = params.get('button', 'left'), params.get('steps', 0)
                if button not in ('left', 'right', 'double'):
                    raise ValueError('Unknown mouse button')
                if method == 'scroll' and (type(steps) is not int or not 1 <= abs(steps) <= 10):
                    raise ValueError('Scroll requires 1..10 steps')
                if method == 'click' and params.get('expected_control'):
                    from .desktop_accessibility import read_controls
                    field = self.controls.get(params['expected_control'])
                    fields = read_controls(*target,title,geometry,query=self.control_query) if field else ()
                    keys = ('control','label','role','x','y','width','height','actions')
                    same = [row for row in fields if all(row.get(k)==field.get(k) for k in keys)]
                    if (len(same)!=1 or (x,y)!=(field['x']+field['width']//2,field['y']+field['height']//2)):
                        raise ValueError('The control moved or changed. Observe again before clicking.')
                modifier = params.get('modifier', '')
                if modifier and (modifier not in ('Ctrl', 'Shift') or method != 'click' or button != 'left' or steps):
                    raise ValueError('Only Ctrl or Shift with one left click is supported')
                mark((x,y))
                if modifier:
                    self.backend.pointer(handle, x, y, button, steps, modifier=modifier)
                else:
                    self.backend.pointer(handle, x, y, button, steps)
            elif method == 'press':
                key = shortcut(params.get('key'))
                from .desktop_keys import arrow_repeat
                repeat = arrow_repeat(key, params.get('repeat',1))
                mark()
                if key in ('Enter','Ctrl+A') and params.get('expected_edit'):
                    expected=self.controls.get(params['expected_edit'])
                    if not self._same_edit_field(target,title,geometry,expected):
                        raise ValueError(f'The edited field does not have confirmed keyboard focus. Click that field first or invoke its submit button. {key} was not sent.')
                focus = self.backend.keyboard_target(handle) if repeat>1 else None
                for index in range(repeat):
                    if repeat>1 and (not focus or self.backend.keyboard_target(handle)!=focus
                                     or self.backend.describe(*target)!=(title,geometry)):
                        raise ValueError(f'Focus or window changed after {index} of {repeat} key presses. Inspect again.')
                    self.backend.press(handle, key)
                    if index+1 < repeat:
                        time.sleep(.025)
            else:
                text = params['text']
                if params.get('expected_edit') and not self._same_edit_field(target,title,geometry,self.controls.get(params['expected_edit'])):
                    raise ValueError('The edited field does not have confirmed keyboard focus. Click that field before typing. No text was sent.')
                if not isinstance(text, str) or not 1 <= len(text) <= 2048 or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
                    raise ValueError('Type 1..2048 printable characters; use desktop_press for control keys')
                submit = params.get('submit',False)
                replace = params.get('replace',False)
                if type(submit) is not bool or type(replace) is not bool:
                    raise ValueError('submit and replace must be true or false')
                if submit or replace:
                    focus = self.backend.keyboard_target(handle)
                    if not focus:
                        raise ValueError('No stable keyboard target; observe the field before typing')
                mark()
                if replace:
                    field=getattr(self,'observed_focus',None)
                    self._select_field_text(target, title, geometry, field, focus)
                self.backend.type_text(handle, text)
                if submit:
                    if (self.backend.describe(*target)!=(title,geometry) or
                            self.backend.keyboard_target(handle)!=focus):
                        raise ValueError('Text was sent; keyboard target changed before Enter. Inspect before retrying.')
                    self.backend.press(handle,'Enter')
        result=dict(action=method, window_title=title[:256], observe_again=True)
        if method=='press' and repeat>1:
            result['presses']=repeat
        if document_edit is not None:
            result['document_edit']=document_edit
        if method=='type' and params.get('submit'):
            result['submitted']=True
        if revalidated:
            result['revalidated']=True
        return result


def main():
    config = json.loads(sys.stdin.buffer.readline())
    session = None
    for line in sys.stdin.buffer:
        request = json.loads(line)
        try:
            if session is None:
                session = DesktopSession(native_backend(), config.get('read_only', True))
            result = session.dispatch(request['method'], request['params'])
            reply = dict(result=result)
        except Exception as exc:
            reply = dict(error=dict(code=-32000, message=str(exc)[:700]))
        print(json.dumps(dict(jsonrpc='2.0', id=request['id'], **reply)), flush=True)
    if session and session.indicator:
        session.indicator.close()


if __name__ == '__main__':
    main()
