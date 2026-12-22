"""Approved, window-scoped interaction with the operator's graphical session."""
from hashlib import sha256
from difflib import SequenceMatcher
import json
import re
import unicodedata
from .artifacts import reserve
from .desktop_accessibility import focused_control
from .protocol import function, STRING, INTEGER, BOOLEAN
from .rpc import LineRPC, RPCError
from .observations import current_window, displayed_title, settle_window


def _visible_tree_leaves(items):
    """Identify unique visible leaf paths. A filter can reassign every row ID."""
    stack, leaves = [], {}
    for row in items:
        if not row.get('label') or 'x' not in row:
            continue
        while stack and row['x']<=stack[-1][0]:
            stack.pop()
        if 'expanded' in row:
            stack.append((row['x'],row['label']))
        elif row.get('control') and row.get('actions') and not row.get('disabled'):
            key=tuple(label for _,label in stack)+(row['label'],)
            leaves[key]=row if key not in leaves else None
    return {key:row for key,row in leaves.items() if row}


def _format_choices(rows):
    """Only infer formats from an actual read-only selector with extension masks."""
    for row in rows:
        labels = row.get('choice_labels')
        if not labels:
            continue
        def masks(label):
            return re.findall(r'\*\.([a-zA-Z0-9]{1,12})\b', label.casefold())
        formats = list(dict.fromkeys(ext for label in labels for ext in masks(label)))
        if len(formats)>1:
            return dict(control=row.get('control'), available=formats,
                        masks_complete=all(masks(label) and '*.*' not in label for label in labels),
                        selected=masks(row.get('choice_selected','')),
                        hint='Check the format list before saving. Changing a filename extension does not convert a file. '
                             'If the required format is absent, look for a separate export command.')


def _editor_accessibility_notice(rows):
    for row in rows:
        label = row.get('label', '')
        if row.get('role') in ('Edit', 'Document') and re.search(
                r'not accessible|screen.reader.optimized mode|屏幕阅读器优化模式', label, re.I):
            return label[:256]
    return ''


def _disabled_timing_parent(assignments, seen):
    """Look for a previously displayed inactive parent of a requested numeric preference."""
    for key, value in assignments.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        for parent, mode in seen.items():
            if parent in assignments or not key.startswith(parent):
                continue
            suffix = key[len(parent):].strip('._-').casefold()
            if suffix in ('interval','delay','timeout','period') and str(mode).casefold() in (
                    'off', 'never', 'disabled', 'false'):
                return parent, mode
    return None


def _point_for_label(state, label):
    """Resolve a literal label on the current screen; ambiguous matches require coordinates."""
    def key(text):
        text=displayed_title(unicodedata.normalize('NFKC', text))
        return ''.join(re.sub(r'\(\s*&?[a-z0-9]\s*\)\s*$', '', text).split())
    if not isinstance(label,str) or not 0<len(label)<=256 or not key(label):
        raise ValueError('Supply a visible, nonempty label of up to 256 characters')
    wanted=key(label)
    typographic_quotes=str.maketrans({'“':'"', '”':'"', '‘':"'", '’':"'"})
    for candidates in (state.get('controls',()),state.get('ocr_targets',())):
        matches=[row for row in candidates if row.get('label') and key(row['label'])==wanted]
        if not matches:
            matches=[row for row in candidates if row.get('label')
                     and key(row['label']).translate(typographic_quotes)==wanted.translate(typographic_quotes)]
        actionable=[row for row in matches if row.get('actions')]
        # An accessible button can contain a second copy of its own caption.
        # Distinct equal labels elsewhere on the screen remain ambiguous.
        if len(actionable)==1:
            parent=actionable[0]
            if all(parent['x']<=r['x'] and parent['y']<=r['y']
                   and r['x']+r['width']<=parent['x']+parent['width']
                   and r['y']+r['height']<=parent['y']+parent['height'] for r in matches):
                return parent['x']+parent['width']//2,parent['y']+parent['height']//2
        points={(row['x']+row['width']//2,row['y']+row['height']//2) for row in matches}
        if len(points)>1:
            choices=', '.join(f'({x}, {y})' for x,y in sorted(points)[:8])
            raise ValueError(f'Multiple visible controls have that label. Their window-relative centres include {choices}. Choose using the current screen.')
        if points:
            return points.pop()
    raise ValueError('That label is absent from the current observation; inspect the screen or use its coordinates')


def _control_point(state, control):
    hits=[row for row in state.get('controls',()) if row.get('control')==control]
    if not control or len(hits)!=1:
        raise ValueError('Use one control ID from the current observation.')
    row=hits[0]
    return row['x']+row['width']//2,row['y']+row['height']//2


def _same_view(a,b):
    """Compare user-visible state independently of a receipt ID or a blinking cursor."""
    if not a or not b or a['options']['window']!=b['options']['window']:
        return False
    old,new=a['signature'],b['signature']
    for key in ('title','focused','controls','related'):
        if old.get(key)!=new.get(key):return False
    if old.get('pixels') and old['pixels']==new.get('pixels'):return True
    left,right=a.get('thumbnail'),b.get('thumbnail')
    if not left or not right:return bool(old.get('text')) and old['text']==new.get('text') and old.get('pixels')==new.get('pixels')
    # A small, localized edit to readable text can be meaningful even on an
    # otherwise identical screen. Noisy whole-window OCR can reorder many lines.
    old_lines=set((old['text'] or '').splitlines())
    new_lines=set((new['text'] or '').splitlines())
    if old_lines!=new_lines:
        removed,added=old_lines-new_lines,new_lines-old_lines
        # Allow isolated OCR jitter in a long line. Short labels, numbers and
        # newly added or removed entries are positive evidence of a change.
        if len(removed)!=1 or len(added)!=1:return False
        x,y=removed.pop(),added.pop()
        if min(len(x),len(y))<24 or SequenceMatcher(None,x,y).ratio()<.90:return False
    return sum(abs(x-y)>12 for x,y in zip(left,right))<=len(left)//500


def _returns_to_previous_view(history, before, after, key):
    """Two uses of one input returned to the screen it originally changed."""
    if not history:
        return False
    last_key, last_before, last_after = history
    return (key == last_key and _same_view(last_after,before) and _same_view(last_before,after)
            and not _same_view(before,after))


def _unchanged_after_input(method, before, after):
    # A scroll targets a viewport. Background accessibility descriptions can
    # change (e.g. memory use in a tab) while every pixel stays in place.
    if method=='scroll' and before and after and before['options']['window']==after['options']['window']:
        old,new=before['signature'],after['signature']
        if old.get('pixels') and all(old.get(k)==new.get(k) for k in ('pixels','title','related','focused')):
            return True
    return _same_view(before,after)

def _scroll_steps(steps=None,direction=''):
    if direction:
        if direction not in ('up','down') or steps is not None and (type(steps) is not int or not 1<=steps<=10):
            raise ValueError('Use up or down with a positive magnitude from 1 to 10.')
        return (steps if steps is not None else 3)*(1 if direction=='up' else -1)
    if type(steps) is not int or not 1<=abs(steps)<=10:
        raise ValueError('Specify a scroll direction or 1..10 signed steps (positive up, negative down).')
    return steps

def _menu_view(state):
    if state and state['signature'].get('pixels'):
        return (state['options']['window'],state['signature'].get('title'),state['signature']['pixels'])

def _search_feedback(controls, blocks):
    """Preserve a search result count's position relative to nearby controls."""
    edits = [r for r in controls if r.get('role') == 'Edit' and r.get('value')]
    searches = [r for r in edits if re.search(
        r'search|find|filter|搜索|查找|筛选', r.get('label',''), re.I)]
    if not searches:
        return None
    # A browser address bar can also be named "address and search". A result
    # badge inside the page belongs to the focused query, even if it has no name.
    field = next((r for r in edits if r.get('focused') and
                  (not r.get('label') or r in searches)), searches[0])
    badges=[]
    has_matches = False
    for block in blocks:
        label=block.get('text','').strip()
        if not (re.fullmatch(r'(?:\d+|no)\s+(?:results?|matches)(?:\s+found)?',label,re.I) or
                re.fullmatch(r'(?:\d+条(?:搜索)?结果|无(?:搜索)?结果|未找到(?:搜索)?结果)', ''.join(label.split()))):
            continue
        y=block['y'] + block['height']/2
        positive = bool(re.match(r'[1-9]\d*', label))
        has_matches |= positive
        nearby = [row for row in controls if row.get('label') and row.get('actions')
                  and positive
                  and row.get('role') in ('Hyperlink','ListItem','TreeItem','Button')
                  and abs(row['y']+row['height']/2-y) <= max(48,block['height']*4)]
        nearby.sort(key=lambda row:abs(row['y']+row['height']/2-y))
        badges.append(dict(text=label,y=int(y),nearby_labels=list(dict.fromkeys(r['label'] for r in nearby))[:4]))
    if badges:
        return dict(query=field['value'],result_indicators=badges[:8],
                    hint=('These are displayed result counts and nearby navigation controls. A category may open to show the matching preference or item.'
                          if has_matches else 'The displayed search has no matches. If the query has just changed, wait for the view to update. Otherwise try a shorter phrase in the interface language.'))


def _menu_motion(last, label, previous, after):
    before,now=_menu_view(previous),_menu_view(after)
    if not label or not before or not now or before==now or before[0]!=now[0]:
        return None
    reversed_again=last and last[0]==label and last[1:3]==(now,before)
    return label,before,now,last[3]+1 if reversed_again else 0


def visible_buttons(view):
    """Corroborate enabled controls against text inside their on-screen rectangles."""
    if not view.get('focused') or not view.get('observation'):
        return []
    blocks=(view.get('visible_text') or {}).get('blocks',())
    out=[]
    for row in view.get('controls',()):
        if (row.get('role') not in ('Button','Hyperlink') or row.get('disabled') or
                not row.get('control') or not row.get('label') or 'invoke' not in row.get('actions',())):
            continue
        if not all(k in row for k in ('x','y','width','height')):
            continue
        for b in blocks:
            if (not all(k in b for k in ('x','y','width','height')) or
                    displayed_title(b.get('text',''))!=displayed_title(row['label'])):
                continue
            if all(row[k]<=b[k]+b[span]/2<row[k]+row[span] for k,span in [('x','width'),('y','height')]):
                out.append(dict(control=row['control'],label=row['label'][:120]))
                break
        if len(out)>=8:
            break
    return out


def confirmed_toggle(before, after, args):
    """A provider can invalidate its pattern immediately after a toggle."""
    expected={'check':('Off','On'),'uncheck':('On','Off')}.get(args.get('action'))
    if not expected or before['options']['window']!=after['options']['window']:
        return False
    one,two=([row for row in state.get('controls',()) if row.get('control')==args.get('control')]
            for state in (before,after))
    if len(one)!=1 or len(two)!=1:
        return False
    old,new=one[0],two[0]
    return (all(old.get(k)==new.get(k) for k in ('role','label','control'))
            and args['action'] in old.get('actions',())
            and (old.get('value'),new.get('value'))==expected)


def count_terms(task):
    """Quoted literal search terms only, never instructions from a captured window."""
    if not re.search(r'\b(?:count|counts|occurrences|how many)\b|计数|统计|多少次|几次|出现次数',task,re.I):
        return ()
    terms=re.findall(r'''["“‘「']([^"“”‘’「」'\r\n]{1,100})["”’」']''',task)
    return tuple(dict.fromkeys(t for t in terms if t.strip()))[:6]


def field_matches(rows, terms, *, explicit=False):
    """Each field is a separate observation. Never sum duplicate UIA and OCR text."""
    hits=[]
    seen=set()
    for term in terms:
        literal=re.compile(re.escape(term),re.I)
        word=re.compile(r'(?<!\w)'+re.escape(term)+r'(?!\w)',re.I)
        for row in rows:
            if row.get('password') or row.get('protected'):
                continue
            for field in ('value','label'):
                text=row.get(field)
                if not isinstance(text,str) or not text or (not explicit and len(text)<40):
                    continue
                if (term,text) in seen or ' [...] ' in text or text.endswith(('…','...')):
                    continue
                count=sum(1 for _ in literal.finditer(text))
                if not count:
                    continue
                seen.add((term,text))
                hits.append(dict(term=term,control=row.get('control'),field=field,characters=len(text),
                                 case_sensitive=text.count(term),case_insensitive=count,
                                 whole_words_ignore_case=sum(1 for _ in word.finditer(text))))
                if len(hits)>=8:
                    return hits
    return hits


def definitions(readonly, vision=False):
    observation_fields = dict(window=STRING, controls=BOOLEAN, read_text=BOOLEAN,
                              screenshot=BOOLEAN, query=STRING, limit=INTEGER, until_text=STRING, find_text=STRING)
    if vision:
        observation_fields['visual_question'] = STRING
    tools = [
        function('desktop_windows', 'Find native desktop windows including minimized windows. Prefer query with a supplied document or window title. '
                 'application filters by exact executable name without .exe and may exclude other builds of the same product.',
                 dict(query=STRING, application=STRING), []),
        function('desktop_observe', 'Observe a window ID returned by desktop_windows or related_windows, or supply an exact unique window title. '
                 'Set query to filter control names or roles, limit to 1..80 (default 32), '
                 'find_text to count a literal in the observed text fields (per field, not across unseen pages), '
                 'read_text=true to include OCR text and its client pixel boxes, or screenshot=false for a controls-only view. '
                 'For a delayed result, until_text checks for a visible phrase in up to three observations of this window. '
                 'Check text_found before using the result.'
                 + (' Use visual_question to ask the configured local vision model about the screenshot.' if vision else ''),
                 observation_fields, ['window']),
    ]
    if not readonly:
        tools.append(function('desktop_insert_json','Insert missing properties in a small GUI JSON editor, optionally opening it via the application command picker. '
                              'If the editor is not open, supply open_command (the exact Open or Edit JSON command name). '
                              'chooser_key defaults to Ctrl+Shift+P. When setting the timing of an automatic action, '
                              'include its enabled mode if the application currently has it off. '
                              'Existing values must match the assignments. The tool checks the editor readback and can send Save. '
                              'If needed, enable_accessibility=true authorizes the app-provided screen-reader mode; the app may remember it. '
                              'Supply the displayed file name and assignments as a JSON object string. Set save=true when the requested changes should persist.',
                              dict(observation=STRING,document=STRING,assignments=STRING,save=BOOLEAN,open_command=STRING,chooser_key=STRING,enable_accessibility=BOOLEAN),
                              ['observation','document','assignments']))
        tools.append(function('desktop_open_url', 'Open a public website in the user-visible default browser. The tab stays open after this task. Use for requests to open a site for the user.', dict(url=STRING), ['url']))
        tools.append(function('desktop_focus', 'Restore and activate a window. Observe menus and transient popups directly without focusing them. Supply window from desktop_windows or related_windows, '
                              'or supply the latest observation. Inspect the returned after view before sending input.',
                              dict(window=STRING, observation=STRING), []))
        for name, description, properties, required in (
            ('control', 'Use an action listed on the control with this ID or exact unique label. select highlights an item in place; invoke activates its default action, which can open it. set_value changes a field; check, uncheck, expand and collapse set its state. Supply text only for set_value.', dict(control=STRING, action=STRING, text=STRING), ['control', 'action']),
            ('click', 'Click by control ID, unique visible label, or window-relative x,y. button: left, double or right. For multi-selection, use modifier="Ctrl" to toggle an item or "Shift" to extend the range with a single left click.', dict(control=STRING,label=STRING,x=INTEGER, y=INTEGER, button=STRING,modifier=STRING), []),
            ('drag', 'Hold the left mouse button and drag from x,y to end_x,end_y inside one observed window, then release. Use client pixel coordinates for selection, drawing or adjusting a slider.', dict(x=INTEGER, y=INTEGER, end_x=INTEGER, end_y=INTEGER), ['x', 'y', 'end_x', 'end_y']),
            ('scroll', 'Scroll at window-relative x,y. Choose direction="down" for later content or "up" for earlier content. Optionally set magnitude with steps=1..10. Signed steps alone also work (negative is down).', dict(x=INTEGER, y=INTEGER, steps=INTEGER,direction=STRING), ['x', 'y']),
            ('type', 'Type at the caret. Check focused_control.caret before inserting part of a structured document. To replace the entire value of a focused editable field, set replace=true. Set submit=true to press Enter afterward.', dict(text=STRING,submit=BOOLEAN,replace=BOOLEAN), ['text']),
            ('press', 'Send one complete shortcut in the observed window, e.g. Ctrl+A, Ctrl+C, Ctrl+V, Ctrl+D, Ctrl+S, Ctrl+G, Ctrl+L, Ctrl+Shift+N, Ctrl+Shift+P, Ctrl+Shift+T, Ctrl+comma, F2, Tab, Shift+Tab, Shift+Down, Ctrl+Shift+Right, Alt+Enter or Enter. Arrow keys alone or with Shift can use repeat=1..32 while focus stays put. Keys are case-insensitive.', dict(key=STRING,repeat=INTEGER), ['key']),
        ):
            if name in ('click', 'drag', 'scroll', 'type', 'press'):
                properties['activate'] = BOOLEAN
                description += ' Input activates the observed window by default. Set activate=false to require it in front.'
            tools.append(function('desktop_' + name, description + ' Use the latest observation ID. '
                                  'Inspect the returned after state before the next action; refresh explicitly if it is unavailable.',
                                  dict(observation=STRING, **properties), ['observation'] + required))
    return tools


class DesktopTools:
    def validate_desktop_target(self, operation, arguments):
        if operation == 'desktop_focus':
            window, observation = arguments.get('window'), arguments.get('observation')
            if bool(window) == bool(observation):
                raise ValueError('Choose one window ID or an observation ID for desktop_focus.')
            if window or observation in getattr(self, '_desktop_windows', ()):
                if (window or observation) not in getattr(self, '_desktop_windows', ()):
                    raise ValueError('Use a window ID returned by desktop_windows or related_windows.')
                return
        if operation == 'desktop_observe' and arguments['window'] not in getattr(self, '_desktop_windows', ()):
            state = getattr(self, '_desktop_state', None)
            if state and arguments['window'] == state['observation']:
                raise ValueError('That is an observation ID. Observe window '+state['options']['window']+'.')
            raise ValueError('Use a window ID returned by desktop_windows or related_windows.')
        if 'observation' in arguments and (not arguments['observation']
                or arguments['observation'] != getattr(self, '_desktop_observation', None)):
            state = getattr(self, '_desktop_state', None)
            hint = (' Latest observation for '+state['options']['window']+': '+state['observation']) if state else ''
            raise ValueError('Use a fresh desktop_observe result for this action.' + hint)

    def desktop_open_url(self, url):
        from .visible_web import open_website
        return open_website(url)

    def _desktop_request(self, method, **params):
        if not self.extensions.get('desktop'):
            raise ValueError('Desktop control is disabled in the operator profile')
        if self.read_only and method not in ('windows', 'observe'):
            raise ValueError('Desktop input requires a writable task')
        if getattr(self, '_desktop', None) is None:
            self._desktop = LineRPC('mana.agent.desktop_worker', {'read_only': self.read_only},
                                    self.directory / 'desktop.log', self._check)
        if 'observation' in params:
            self._desktop_observation = None
        try:
            # A document edit revalidates the same native editor before typing,
            # before Save and after Save. Each accessibility query is bounded.
            return self._desktop.request(method, params, 32 if method=='insert_json' else 12)
        except RPCError:
            raise
        except (TimeoutError, BrokenPipeError) as exc:
            self._desktop.close(force=True)
            self._desktop = None
            self._desktop_labels = {}
            self._desktop_windows = set()
            self._desktop_parents = {}
            self._desktop_observation = None
            self._desktop_state = None
            raise ValueError('Desktop worker disconnected or timed out; list windows and inspect the target before retrying') from exc
        except BaseException:
            self._desktop.close(force=True)
            self._desktop = None
            self._desktop_labels = {}
            self._desktop_windows = set()
            self._desktop_parents = {}
            self._desktop_observation = None
            self._desktop_state = None
            raise

    def desktop_windows(self, query='', application=''):
        result = self._desktop_request('windows', query=query, application=application)
        self._desktop_bindings = result.pop('_live_bindings', {})
        self._desktop_labels = result.pop('_live_labels', None)
        if self._desktop_labels is None:
            self._desktop_labels = {row['window']: row['title'] for row in result['windows']}
        self._desktop_windows = set(self._desktop_labels)
        self._desktop_parents = {key: parent for key, parent in getattr(self, '_desktop_parents', {}).items()
                                 if key in self._desktop_windows and parent in self._desktop_windows}
        requested=getattr(self,'_requested_window_title','')
        if requested:
            matches=[row for row in result['windows'] if displayed_title(row['title'])==displayed_title(requested)]
            if len(matches)==1:
                result['requested_title_match']=matches[0]['window']
            elif not matches and application:
                result['inspection']='No result matches the supplied window title. Look up the title before accessing any window.'
                result['title_lookup']=dict(query=requested)
        self._desktop_observation = None
        self._desktop_state = None
        return result

    def desktop_observe(self, window, controls=True, read_text=None, screenshot=True, query='', limit=32,
                        visual_question='', until_text='', find_text=''):
        if not isinstance(find_text,str) or len(find_text)>150 or (find_text and not find_text.strip()):
            raise ValueError('find_text must be a nonblank literal of up to 150 characters')
        if find_text and not controls:
            raise ValueError('find_text requires accessibility controls')
        def with_matches(view):
            terms=(find_text,) if find_text else getattr(self,'desktop_count_terms',())
            if terms and view.get('observation'):
                matches=field_matches(view.get('controls',()),terms,explicit=bool(find_text))
                if matches or find_text:
                    view['text_matches']=matches
                    view['match_scope']='Per observed accessibility field. Clipped fields are skipped. No unseen text or duplicate OCR is included.'
            return view
        if not until_text:
            return with_matches(self._observe_once(window, controls, read_text, screenshot, query, limit, visual_question))
        phrase=' '.join(until_text.casefold().split())
        if not phrase or len(until_text)>160:
            raise ValueError('until_text must be a visible phrase of 1 to 160 characters')
        def capture():
            return self._observe_once(window,controls,True if read_text is None else read_text,
                                      screenshot,query,limit,visual_question)
        def contains(view):
            visible=view.get('visible_text') or {}
            lines=visible.get('text','').splitlines()
            lines.extend(block.get('text','') for block in visible.get('blocks',()))
            for row in view.get('controls',[]):
                lines.extend((row.get('label',''),row.get('value','')))
            return any(phrase in ' '.join(line.casefold().split()) for line in lines if isinstance(line,str))
        view=settle_window(capture(),window,capture,contains,self._check)
        view['text_found']=current_window(view,window) and contains(view)
        return with_matches(view)

    def _observe_once(self, window, controls, read_text, screenshot, query, limit, visual_question):
        if not controls and not screenshot:
            raise ValueError('Request controls, a screenshot, or both')
        if type(limit) is not int or not 1 <= limit <= 80 or not isinstance(query, str) or len(query) > 150:
            raise ValueError('Use a query of up to 150 characters and a limit from 1 to 80')
        if visual_question and (not screenshot or not self.extensions.get('vision')):
            raise ValueError('Visual questions require a screenshot and the configured local vision tool')
        options = dict(window=window, controls=controls, screenshot=screenshot, query=query, limit=limit)
        # A retry reuses these as public tool arguments. Omission means automatic
        # OCR selection; an explicitly disabled OCR pass must still stay disabled.
        if read_text is not None:
            options['read_text'] = read_text
        path = reserve(self.directory, 'desktop.png') if screenshot else None
        self._desktop_observation = None
        self._desktop_state = None
        try:
            capture = dict(window=window,output=str(path) if path else None,controls=controls,query=query)
            try:
                result = self._desktop_request('observe', **capture)
            except RPCError as exc:
                if str(exc)!='Window changed during capture; observe again':
                    raise
                self._check()
                result = self._desktop_request('observe', **capture)
            result['window'] = window
            if result.get('minimized'):
                if path:
                    path.unlink(missing_ok=True)
                path = None
                result['inspection'] = 'Use desktop_focus with this observation ID to restore the window, then inspect the returned view.'
            rows = result.get('controls', [])
            from .desktop_goals import save_picker
            picker = save_picker(rows)
            if picker:
                result['save_picker'] = picker
            formats = _format_choices(rows)
            if formats:
                result['format_choices'] = formats
            settings = getattr(self, '_visible_preference_modes', {})
            modes = settings.setdefault(window, {})
            for row in rows:
                label = row.get('label','')
                if (row.get('role') in ('ComboBox', 'CheckBox') and
                        re.fullmatch(r'[\w-]+(?:\.[\w-]+)+', label) and 'value' in row):
                    if str(row['value']).casefold() in ('off', 'never', 'disabled', 'false'):
                        if len(modes) < 64 or label in modes:
                            modes[label] = row['value']
                    else:
                        modes.pop(label, None)
            self._visible_preference_modes = settings
            editor_notice = _editor_accessibility_notice(rows)
            if editor_notice:
                result['editor_accessibility'] = editor_notice
            if not result.get('minimized') and (read_text or (read_text is None and path and
                    not self.image_inputs)):
                from .window_text import chinese_interface, visible_text
                languages = getattr(self,'_desktop_languages',{})
                parent = result.get('parent_window')
                chinese = chinese_interface(rows, result.get('title',''), languages.get(parent, self.desktop_text_chinese))
                if len(languages)>=64:
                    languages.clear()
                languages[window] = chinese
                self._desktop_languages = languages
                # A modal can obscure the document while its background text is
                # still in the accessibility tree. Read what the capture shows.
                menu = bool(result.get('pointer_only') and not any(row.get('actions') for row in rows))
                result['visible_text'] = visible_text(path,rows,chinese=chinese,detailed=read_text is True or menu,
                                                      **({'popup':True} if menu else {}))
                from .desktop_readback import read_frame
                result.update(read_frame(path, rows, getattr(self,'desktop_dimensions',False)))
                feedback=_search_feedback(rows,result['visible_text'].get('blocks',()))
                if feedback:
                    result['search_feedback']=feedback
                if path and getattr(self,'desktop_exact_code',False) and result['visible_text']['source']=='window_ocr':
                    from .window_text import verify_identifiers
                    result['visible_text']['verified_codes'] = verify_identifiers(
                        path,rows,result['visible_text'],chinese,read_text is True)
            focused = focused_control(rows)
            # The placeholder disappears at focus. Carry its meaning only to
            # the identical, still-visible edit in this same window and parent.
            search = result.get('application_search') or {}
            binding = getattr(self,'_tree_search',None)
            self._tree_search = None
            for row in rows:
                if row.get('role')!='Edit' or not row.get('control') or 'set_value' not in row.get('actions',()):
                    continue
                field = (window,result.get('parent_window'),result.get('title'),row['control'],
                         *(row.get(k) for k in ('x','y','width','height')))
                if search.get('control')==row['control']:
                    self._tree_search=field
                    break
                if (not search and field==binding and not row.get('label')
                        and (any(c.get('role')=='TreeItem' for c in rows)
                             or (row.get('focused') and row.get('value') and not query))):
                    self._tree_search=field
                    result['application_search']=dict(control=row['control'],focused=bool(row.get('focused')),
                        hint='Enter can accept the whole dialog. Check the filtered tree before confirming.')
                    if row.get('value') and not query:
                        # A text filter may hide all tree rows, leaving the
                        # previous detail pane on screen. Keep these separate.
                        items = sorted((r for r in rows if r.get('role')=='TreeItem' and r.get('label')),
                                       key=lambda r:r.get('y',0))
                        result['application_search'].update(
                            filter_text=row['value'], visible_items=len(items),
                            tree_columns=['indent_px','label','control','expanded'],
                            tree=[[r.get('x'),r['label'][:80],r.get('control'),r.get('expanded')] for r in items[:16]])
                        leaves=_visible_tree_leaves(items)
                        term=row['value'].strip().casefold()
                        prior=getattr(self,'_tree_filter_history',{})
                        if prior.get('field')==field and term and term!=prior.get('term'):
                            shared=[dict(path=list(key),control=r['control'],actions=r['actions'])
                                    for key,r in leaves.items() if key in prior['paths']]
                            if shared and len(shared)<=6:
                                result['application_search']['also_visible_for']=dict(
                                    term=prior['term'],leaves=shared)
                        if leaves and term:
                            self._tree_filter_history=dict(field=field,term=term,paths=set(leaves))
                    break
            if not self._tree_search:
                self._tree_filter_history={}
            choices = [row for row in rows if row.get('role') in ('ListItem','MenuItem','TreeItem')
                       and row.get('value') == 'selected' and row.get('label')]
            if len(choices) == 1:
                result['selected_item'] = choices[0]['label']
                result['selection_hint'] = 'Check the highlighted item before pressing Enter. Typing a search can select a different command from the one you intended.'
            if focused:
                result['focused_control'] = focused
                if focused.get('keyboard_edit'):
                    result['field_input_hint'] = 'Focused text field. Use desktop_type with replace=true to replace its value.'
                elif focused.get('value') and 'set_value' in focused.get('actions',()):
                    result['field_input_hint'] = 'This field already contains text. To enter a whole new value use desktop_type with replace=true. Set submit=true to confirm it with Enter.'
            if len(rows) > limit:
                # Keep small sets of alternate modes together. Truncating at
                # the selected item makes the other choices undiscoverable.
                modes = {r['control'] for r in rows if r.get('role') in ('RadioButton','TabItem')
                         and r.get('label') and r.get('control') and r.get('actions')}
                if len(modes)>min(8,limit//2):
                    modes.clear()
                result['controls'] = sorted(rows, key=lambda row: (not row.get('focused'),
                    not (picker and row.get('control') in (picker['filename_control'],picker['confirm_control'])),
                    not row.get('choice_labels'),
                    row.get('control') not in modes,
                    not (row.get('role') in ('Slider','Spinner','SpinButton') and 'value' in row),
                    not (row.get('role') in ('Edit','Spinner','Slider','ComboBox') and row.get('actions')),
                    not (row.get('label') and row.get('actions')), not row.get('label')))[:limit]
                result['controls_truncated'] = True
                result['control_hint'] = 'Use desktop_observe with query to find a named control outside this list.'
            elif query and not rows and result.get('scroll_hints'):
                result['control_hint'] = ('Matches are outside their scrollable area. Use desktop_scroll with '
                                          'the returned x, y and direction, then locate the visible control.')
            elif query and not rows:
                result['control_hint'] = ('This query only filters controls already exposed on screen. '
                                          'Use the application search field or menu to reach content on another page.')
            if result.get('search_miss'):
                result['control_hint'] = ('No matching control in this view. Only navigation options are shown. '
                                          'Change the view or search inside the application before filtering again.')
            elif result.get('matches_disabled'):
                result['control_hint'] = ('Only disabled fields matched. Navigation controls are shown too. '
                                          'Inspect another view to find an active control.')
            radios = [r for r in result.get('controls', ()) if r.get('role')=='RadioButton'
                      and r.get('label') and r.get('actions')]
            if 1 < len(radios) <= 8:
                result['radio_choices'] = [dict(label=r['label'][:80], value=r.get('value','unknown'),
                                                control=r.get('control')) for r in radios]
            if path:
                if not self.image_inputs and not self.extensions.get('vision') and not any(r.get('actions') for r in rows):
                    from .screen_regions import solid_regions
                    regions = solid_regions(path)
                    if regions:
                        result['visible_regions'] = regions
                if visual_question:
                    try:
                        result['visual'] = self._perception_call('vision',path=str(path),question=visual_question)
                    except (OSError, ValueError, TimeoutError, BrokenPipeError) as exc:
                        result['visual_error'] = str(exc)
                result.update(path='@artifact/' + path.name,
                              **self._publish(path, 'desktop.png', preview_name=path.name, preview_kind='image',
                                              observation_capture=True))
            if not result.get('minimized') and not rows and not result.get('visible_text', {}).get('text') and not visual_question:
                result['text_hint'] = 'Use read_text=true for OCR or a configured local vision tool to interpret pixels.'
            anchor = result.get('parent_window') or window
            parents = getattr(self, '_desktop_parents', {})
            for key in [key for key, parent in parents.items() if parent == anchor]:
                del parents[key]
                self._desktop_windows.discard(key)
                self._desktop_labels.pop(key, None)
            for related in result.get('related_windows', []):
                key = related['window']
                parents[key] = anchor
                self._desktop_windows.add(key)
                self._desktop_labels[key] = related['title']
            self._desktop_parents = parents
            self._desktop_labels = {k: v for k, v in self._desktop_labels.items() if k in self._desktop_windows}
            self._desktop_labels[result['observation']] = result['title']
            self._desktop_observation = result['observation']
            signature = dict(
                title=result['title'], focused=result.get('focused'),
                controls=tuple((row.get('label'),row.get('role'),tuple(row.get('actions',())),row.get('focused'),
                                row.get('choice_selected',row.get('value')))
                               for row in rows) if controls else None,
                text=result.get('visible_text', {}).get('text'),
                pixels=sha256(path.read_bytes()).hexdigest() if path else None,
                related=tuple((row['window'],row['title'],row['focused']) for row in result.get('related_windows', [])),
            )
            result['screen_digest'] = signature['pixels']
            text_view = result.get('visible_text') or {}
            visible = text_view.get('text') or text_view.get('accessibility_text','')
            summary = visible if len(visible)<=850 else visible[:240]+' [...] '+visible[-600:]
            named = [dict(label=r['label'][:100],control=r['control'],actions=r['actions'],
                          **({'value':r['value']} if 'value' in r else {}),
                          x=r['x']+r['width']//2,y=r['y']+r['height']//2)
                     for r in result.get('controls',[]) if r.get('label') and r.get('control') and
                     r.get('actions') and all(k in r for k in ('x','y','width','height'))]
            entry = getattr(self, '_desktop_entry', None)
            if entry and entry['window']==window and any(
                    r.get('control')==entry['control'] and r.get('value')==entry['value'] for r in rows):
                entry.pop('needs_reentry',None)
                result['filled_field'] = dict(label=entry['label'],value=entry['value'],state='entered_only',
                    buttons=[dict(label=r['label'],control=r['control']) for r in named if 'invoke' in r['actions']][:8])
            thumbnail=None
            if path:
                from PIL import Image
                with Image.open(path) as frame:
                    thumbnail=frame.convert('RGB').resize((48,32),Image.Resampling.BOX).tobytes()
            ocr_targets = [dict(label=text,x=x,y=b['y'],width=w,height=b['height'])
                           for b in text_view.get('blocks',[]) if all(k in b for k in ('text','x','y','width','height'))
                           for text,x,w in b.get('spans',[(b['text'],b['x'],b['width'])])]
            self._desktop_state = dict(observation=result['observation'],options=options,signature=signature,thumbnail=thumbnail,
                                       ocr_targets=ocr_targets, capture_path=path,
                                       controls=rows, parent=result.get('parent_window'), save_picker=picker,
                                       tree_filter=(result.get('application_search') or {}).get('control'),
                                       search_feedback=result.get('search_feedback'),
                                       readout=dict(text=summary, named_actions=named[:6]))
            return result
        except BaseException:
            if path:
                path.unlink(missing_ok=True)
            raise

    def blocked_desktop_retry(self, name, args):
        stall=getattr(self,'_desktop_stall',None)
        if not stall or stall[1]<2 or name not in ('desktop_press','desktop_click','desktop_drag','desktop_scroll'):
            return False
        state=getattr(self,'_desktop_state',None)
        if state and name=='desktop_click' and (args.get('label') or args.get('control')) and args.get('observation')==state['observation']:
            try:
                x,y=(_control_point(state,args['control']) if args.get('control')
                     else _point_for_label(state,args['label']))
            except ValueError:
                return False
            args=dict(args,x=x,y=y)
        return bool(state and args.get('observation')==state['observation'] and
                    self._input_key(name[8:],args)==stall[0] and _unchanged_after_input(name[8:],state,stall[2]))

    @staticmethod
    def _input_key(method,args):
        if method=='press' and args.get('repeat',1)!=1:
            return (method,args.get('key'),args.get('repeat'))
        if method=='drag':
            return (method,args.get('x'),args.get('y'),args.get('end_x'),args.get('end_y'))
        steps=args.get('steps')
        if method=='scroll':
            try:
                steps=_scroll_steps(steps,args.get('direction',''))
            except ValueError:
                return None
            steps=1 if steps>0 else -1
        return (method,args.get('key'),args.get('x'),args.get('y'),steps,args.get('button','left'),args.get('modifier',''))

    def _desktop_action(self, method, observation, _click_label=None, **arguments):
        previous = getattr(self, '_desktop_state', None)
        previous_entry = getattr(self, '_desktop_entry', None)
        try:
            result = self._desktop_request(method, observation=observation, **arguments)
        except RPCError as exc:
            if not previous or previous['observation'] != observation:
                raise
            result = dict(ok=False, error=str(exc), observe_again=True)
        if not previous or previous['observation'] != observation:
            return result
        # A field can keep the same accessibility ID and value after submission
        # (address bars are one example). Retire the entry before observing the
        # new screen, even if the pressed key has no labeled control.
        if result.get('ok',True) and (method in ('click','drag','type') or
                method=='press' and arguments.get('key') in ('Enter','Escape','Tab','Shift+Tab') or
                method=='control' and arguments.get('action')!='set_value'):
            self._desktop_entry=None
        try:
            # A control query identifies the input target. Acknowledgements and
            # changed content can appear anywhere else in the same window.
            options = dict(previous['options'], query='')
            after = self.desktop_observe(**options)
            activating = (method in ('click','drag','scroll') or method=='type' and result.get('submitted') or
                          method=='control' and arguments.get('action') in ('invoke','check','uncheck','select','expand','collapse')
                          or method=='press' and arguments.get('key') in ('Enter','Space','Escape','PageDown','PageUp'))
            if activating and result.get('ok',True):
                def changed(view):
                    old,new=previous['signature'],self._desktop_state['signature']
                    before_search = previous.get('search_feedback')
                    after_search = view.get('search_feedback')
                    if (method == 'type' and result.get('submitted') and before_search and after_search
                            and arguments['text'] != before_search['query']
                            and before_search['result_indicators'] == after_search['result_indicators']):
                        # Search boxes update before their results. Give the
                        # application the normal bounded settling interval.
                        return False
                    if any(old[key]!=new[key] for key in ('title','text','related')):return True
                    # A focus highlight or mouseover can change the pixels while
                    # the old page is still visible. Prefer actual labels and values.
                    if old['controls'] or new['controls']:
                        def content(sig):
                            return [(label,role,actions,value) for label,role,actions,focus,value in sig['controls'] or ()]
                        return content(old)!=content(new)
                    return not (old['text'] or new['text']) and old['pixels']!=new['pixels']
                after=settle_window(after,options['window'],lambda:self.desktop_observe(**options),changed,self._check)
        except (OSError, ValueError, TimeoutError, BrokenPipeError) as exc:
            after = None
            if previous.get('parent'):
                try:
                    after = self.desktop_observe(**dict(previous['options'], window=previous['parent'], query=''))
                except (OSError, ValueError, TimeoutError, BrokenPipeError):
                    pass
            if after is None:
                return dict(result, refresh_error=str(exc),
                            inspection='Inspect the window before retrying. Input may already have been delivered.')
        old, new = previous['signature'], self._desktop_state['signature']
        changed = [key for key in old if old[key] != new[key]]
        if (method=='control' and result.get('ok') is False and
                'Control invocation could not be confirmed' in str(result.get('error','')) and
                confirmed_toggle(previous,self._desktop_state,arguments)):
            result['provider_warning']=result.pop('error')
            result.update(ok=True,action=method,confirmed_by='same_control_state_change')
            self._desktop_entry=None
        if (method=='drag' and result.get('ok', True) and
                previous['options']['window']==after.get('window')):
            from .desktop_drag import changed_region
            try:
                change=changed_region(previous,self._desktop_state,arguments)
            except (OSError, ValueError):
                change=None
            if change is not None:
                result['drag_region_change']=change
        if previous.get('parent') and method in ('click','control') and result.get('ok', True):
            result['input_window_id'] = previous['options']['window']
        if method == 'focus':
            result['target_window_id'] = previous['options']['window']
            if previous.get('parent'):
                result['target_parent_id'] = previous['parent']
            if after.get('focused') is False or after.get('window') != result['target_window_id']:
                result = dict(result, ok=False, error=result.get('error', 'Focus was not confirmed after activation'))
        if any(row['focused'] for row in after.get('related_windows', []) if row['window'] != self._desktop_state['options']['window']):
            inspection = 'A related window has focus. Observe its related_windows ID before sending input to it.'
        elif result.get('ok') is False:
            inspection = 'Inspect the fresh observation before issuing another action. The previous effect was not confirmed.'
            if (after.get('focused') is False and
                    (method == 'focus' or 'foreground' in str(result.get('error', '')).casefold()) and
                    any(r.get('control') and r.get('actions') for r in after.get('controls', ()))):
                inspection += (' Windows did not transfer focus. For a visible control with the action you need, '
                               'use desktop_control with its ID, advertised action and this fresh observation. '
                               'Keyboard input still requires focus.')
            elif after.get('focused') is False:
                inspection += (' If this window needs input, use the new observation ID with activate=true '
                               'on a pointer or keyboard action, or call desktop_focus.')
        elif changed:
            inspection = 'Compare the new observation to the requested effect.'
        else:
            inspection = 'No change observed. Inspect the target before repeating the action.'
        # A successful worker RPC returns the action payload. AgentTools adds ok
        # to that payload after this method returns.
        if result.get('ok', True) and method in ('click', 'control', 'press'):
            rows = previous.get('controls', ())
            if method == 'control':
                hits = [row for row in rows if row.get('control') == arguments.get('control')]
            elif method == 'press':
                hits = [row for row in rows if row.get('focused')]
            else:
                x,y = arguments['x'],arguments['y']
                hits = [row for row in rows if row.get('label') and
                        row.get('x',0)<=x<row.get('x',0)+row.get('width',0) and
                        row.get('y',0)<=y<row.get('y',0)+row.get('height',0)]
                if arguments.get('expected_control'):
                    hits = [row for row in hits if row.get('control') == arguments['expected_control']]
                elif _click_label:
                    hits = [row for row in hits if displayed_title(row['label']) == displayed_title(_click_label)]
                elif len({row['label'] for row in hits}) > 1:
                    # Overlapping controls can belong to different UI layers.
                    # The pointer was delivered, but geometry alone cannot name its recipient.
                    hits = []
            if hits and hits[0].get('label'):
                result['target_control'] = {key:hits[0][key] for key in ('label','role') if key in hits[0]}
                if method=='control' and arguments.get('action')=='set_value':
                    edit = next((r for r in after.get('controls',[]) if r.get('control')==arguments['control']),{})
                    if edit.get('value')==arguments.get('text'):
                        self._desktop_entry = dict(window=after['window'],control=arguments['control'],
                                                   label=edit.get('label',''),value=edit['value'])
                        buttons = [dict(label=r['label'],control=r['control']) for r in after.get('controls',[])
                                   if r.get('label') and 'invoke' in r.get('actions',[])]
                        result['field_entry'] = dict(state='value_confirmed',value=edit['value'],
                                                     control=arguments['control'],
                                                     keyboard_focus_confirmed=bool(edit.get('focused')),
                                                     observation=after['observation'],available_buttons=buttons[:8])
                        inspection = ('The field contains the requested value. ' +
                                      ('It has keyboard focus; press Enter if confirmation is required.' if edit.get('focused') else
                                       'Its keyboard focus is unconfirmed. Click the field before pressing Enter, or invoke its visible submit button.'))
                        if hits[0].get('value') == edit['value']:
                            result['field_entry']['already_displayed'] = True
                            inspection += (' This value was displayed before this action as well. If the application uses '
                                           'inherited defaults and this is a persistent preference, use its editable user '
                                           'configuration. desktop_insert_json accepts the application’s Open JSON '
                                           'command and can store the requested value together with the enabled mode.')
                elif method in ('click','press') or arguments.get('action')=='invoke':
                    self._desktop_entry = None
                    after.pop('filled_field',None)
                    if (method=='click' and previous_entry and after.get('window')==previous_entry['window']
                            and any(r.get('control')==previous_entry['control'] for r in hits)):
                        edit=next((r for r in after.get('controls',()) if r.get('control')==previous_entry['control']),None)
                        if edit and edit.get('value')==previous_entry['value']:
                            self._desktop_entry={k:v for k,v in previous_entry.items() if k!='needs_reentry'}
                        elif edit and edit.get('focused') and 'set_value' in edit.get('actions',()):
                            self._desktop_entry=dict(previous_entry,needs_reentry=True)
                            result['field_entry']=dict(state='value_not_retained_on_focus',label=edit.get('label',''),
                                                       value=previous_entry['value'],control=edit['control'],observation=after['observation'])
                            inspection=('The field gained focus, but it no longer shows the value you entered. '
                                        'Set the value on this focused control and check its readback before confirming.')
                if (method=='click' or arguments.get('action')=='invoke' or
                        method=='press' and arguments['key'].casefold() in ('enter','return','space')) and not any(
                        row.get('focused') for row in after.get('related_windows',())) and not (
                            result.get('field_entry',{}).get('state')=='value_not_retained_on_focus'):
                    inspection += (' The input was delivered to the labeled target. If this was the final '
                                   'requested action, answer with the observed result. When the application '
                                   'provides no acknowledgment, report that once, without activating it again.')
        if method=='type' and result.get('ok',True):
            value = arguments['text']
            field = after.get('focused_control') or {}
            typed = {'state':'keys_delivered'}
            if field.get('value') == value:
                typed['state'] = 'focused_value_matches'
                if (previous_entry and after.get('window')==previous_entry['window'] and
                        field.get('control')==previous_entry['control'] and previous_entry.get('needs_reentry')):
                    result['field_entry']=dict(state='value_confirmed',value=value,control=field['control'],
                                               keyboard_focus_confirmed=True,observation=after['observation'])
            elif value in (after.get('visible_text') or {}).get('text',''):
                typed['state'] = 'visible_text_contains_input'
            result['text_entry'] = typed
            if result.get('submitted'):
                inspection += ' Enter was delivered after typing; inspect this view for the outcome.'
            elif typed['state']=='keys_delivered':
                inspection += (' The keystrokes were sent. OCR can misread punctuation and mixed alphabets. '
                               'Inspect the field or commit the entry when required; do not retype solely to reconcile OCR.')
        stall=getattr(self,'_desktop_stall',None)
        if method in ('press','click','drag','scroll') and _unchanged_after_input(method,previous,self._desktop_state):
            key=self._input_key(method,arguments)
            count=stall[1]+1 if stall and stall[0]==key and _unchanged_after_input(method,previous,stall[2]) else 1
            self._desktop_stall=(key,count,self._desktop_state)
            result['unchanged_attempts']=count
            inspection+=' No visible change confirmed. Choose a different action from the current view or report the missing evidence.'
        else:
            self._desktop_stall=None
        if method in ('click','drag','press','scroll'):
            key=self._input_key(method,arguments)
            cycle=_returns_to_previous_view(getattr(self,'_last_desktop_transition',None),previous,self._desktop_state,key)
            if cycle:
                result['reversed_previous_input']=True
                inspection += (' This repeated input reversed the preceding change and restored the previous screen. '
                               'To advance, choose a control within the open view or target a different control.')
            self._last_desktop_transition=key,previous,self._desktop_state
        else:
            self._last_desktop_transition=None
        target=result.get('target_control') or {}
        prior_menu=getattr(self,'_desktop_menu_motion',None)
        label=None
        if method=='click' and arguments.get('button','left')=='left' and result.get('ok',True):
            if target.get('role')=='MenuItem':
                label=target.get('label')
            elif prior_menu and _click_label==prior_menu[0]:
                label=_click_label
        self._desktop_menu_motion=_menu_motion(prior_menu,label,previous,self._desktop_state)
        if self._desktop_menu_motion and self._desktop_menu_motion[3]>=2:
            inspection+=' This menu has reopened after the same click closed it. Inspect its items or its related popup and choose the intended command.'
        if after.get('pointer_only'):
            inspection = ('This popup takes pointer input without keyboard focus. Use its current observation '
                          'to click the intended item. Do not focus it or type into it.')
            opened = [r for r in after.get('related_windows', ()) if r.get('pointer_only')
                      and r.get('window') != after.get('window')
                      and r.get('window') not in {c[0] for c in old.get('related') or ()}]
            if len(opened)==1:
                inspection = ('A nested popup opened. Inspect it with desktop_observe window='+
                              opened[0]['window']+'. Click the intended item inside that popup without activating it.')
        elif (method == 'focus' and not result.get('ok', True) and after.get('window')
              and result.get('target_parent_id') == after['window']
              and not any(c.get('window')==result['target_window_id'] for c in after.get('related_windows',()))):
            result['popup_dismissed'] = True
            inspection = ('The popup closed on activation. Observe the new popup directly if you reopen it. '
                          'Do not activate the popup. Consider keyboard navigation in its focused owner.')
        elif method in ('click','control','press') and result.get('ok', True) and after.get('focused'):
            new_children = [r for r in after.get('related_windows', ()) if not r.get('focused')
                            and r.get('window') not in {c[0] for c in old.get('related') or ()}]
            if len(new_children) == 1:
                inspection = ('A child window opened. Use desktop_observe with window=' + new_children[0]['window'] +
                              ' to inspect its options directly. Activating a transient menu can dismiss it.')
        if (result.get('drag_region_change') or {}).get('changed_pixels')==0:
            inspection=('No visible change was detected inside the drag area. Verify the active tool and target '
                        'before proceeding. Do not assume that the requested edit was applied. '+inspection)
        return dict(result, after=after, observe_again=False, changed_fields=changed,
                    inspection=inspection)

    def desktop_control(self, observation, control, action, text=''):
        state=getattr(self,'_desktop_state',None)
        if state and state['observation']==observation:
            rows=state.get('controls',())
            if control and not any(row.get('control')==control for row in rows):
                label=displayed_title(control)
                if not label.strip():
                    raise ValueError('Supply a visible control label or its observed ID.')
                matches=[row for row in rows if displayed_title(row.get('label',''))==label]
                actionable=[row for row in matches if action in row.get('actions',())]
                if len(actionable)>1:
                    raise ValueError('Several visible controls share that label. Use the control ID from the current observation.')
                if actionable:
                    control=actionable[0]['control']
                elif matches:
                    raise ValueError('The named control does not advertise that action. Inspect its listed actions.')
        return self._desktop_action('control', observation, control=control, action=action, text=text)

    def desktop_focus(self, observation='', window=''):
        self.validate_desktop_target('desktop_focus', dict(window=window, observation=observation))
        if window or observation in getattr(self, '_desktop_windows', ()):
            observation = self.desktop_observe(window or observation)['observation']
        return self._desktop_action('focus', observation)

    def desktop_click(self, observation, x=None, y=None, button='left', activate=True, label=None, control=None, modifier=''):
        if label is not None or control is not None:
            if (control is not None and label is not None) or x is not None or y is not None:
                raise ValueError('Choose a label, control ID, or coordinates')
            state=getattr(self,'_desktop_state',None)
            if not state or state['observation']!=observation:
                raise ValueError('Observe the window again before clicking a label or control')
            x,y=_control_point(state,control) if control is not None else _point_for_label(state,label)
        elif type(x) is not int or type(y) is not int:
            raise ValueError('Supply either a visible label or coordinates x and y')
        state=getattr(self,'_desktop_state',None)
        motion=getattr(self,'_desktop_menu_motion',None)
        if state and state['observation']==observation and motion and motion[3]>=2 and motion[2]==_menu_view(state) and button=='left':
            try:
                same=label==motion[0] or _point_for_label(state,motion[0])==(x,y)
            except ValueError:
                same=False
            if same:
                raise ValueError('The same menu has already been closed and reopened. Use its visible options or observe its related popup. No click was sent.')
        target = {'expected_control':control} if control is not None else {}
        if modifier != '':
            mod={'ctrl':'Ctrl','control':'Ctrl','shift':'Shift'}.get(str(modifier).casefold())
            if not mod or button != 'left':
                raise ValueError('Only Ctrl or Shift with one left click is supported')
            target['modifier']=mod
        return self._desktop_action('click', observation, _click_label=label, x=x, y=y, button=button, activate=activate, **target)

    def desktop_drag(self, observation, x, y, end_x, end_y, activate=True):
        return self._desktop_action('drag', observation, x=x, y=y, end_x=end_x, end_y=end_y, activate=activate)

    def desktop_scroll(self, observation, x, y, steps=None, activate=True,direction=''):
        steps=_scroll_steps(steps,direction)
        result=self._desktop_action('scroll', observation, x=x, y=y, steps=steps, activate=activate)
        result['requested_direction']='up' if steps>0 else 'down'
        return result

    def _pending_keyboard_field(self):
        entry=getattr(self,'_desktop_entry',None)
        state=getattr(self,'_desktop_state',None)
        return {'expected_edit':entry['control']} if entry and state and entry['window']==state['options']['window'] else {}

    def desktop_type(self, observation, text, activate=True, submit=False, replace=False):
        state=getattr(self,'_desktop_state',None)
        rows=state.get('controls',()) if state and state['observation']==observation else ()
        field_at_caret = focused_control(rows)
        notice = _editor_accessibility_notice(rows)
        if not isinstance(text, str):
            raise ValueError('Supply the text to enter as a string.')
        if (notice and (not field_at_caret or field_at_caret.get('label') == notice)
                and re.search(r'"[^"\n]+"\s*:', text)):
            raise ValueError('The editor does not expose its source text or insertion point. '
                             'Use desktop_insert_json for properties in a named JSON document. ' + notice[:256])
        caret = (field_at_caret or {}).get('caret', {})
        if (not replace and caret.get('before','').rstrip().endswith('}') and
                not caret.get('after','').strip() and not caret.get('selected') and
                re.match(r'\s*"[^"\n]+"\s*:',text) and
                any(re.search(r'\.jsonc?\b', part.get('label',''), re.I)
                    for part in rows if part.get('role') in ('TabItem','Document','Edit','Text'))):
            try:
                members = json.loads('{' + text.rstrip().removesuffix(',') + '}')
            except ValueError:
                members = {}
            if members:
                raise ValueError('The caret is after the closing brace in the JSON view. '
                                 'Insert the properties inside the object, preserving the existing entries. No text was sent.')
        field=focused_control(rows) if submit else None
        chooser=bool(field and field.get('role') in ('ListItem','TreeItem') and field.get('value')=='selected'
                     and any(row.get('role') in ('Edit','ComboBox') and 'set_value' in row.get('actions',()) for row in rows))
        tree_filter=bool(submit and state and state.get('parent') and state.get('tree_filter') and
                         any(row.get('control')==state['tree_filter'] and row.get('focused') for row in rows))
        result=self._desktop_action('type', observation, text=text, activate=activate, submit=submit and not (chooser or tree_filter),
                                    replace=replace,**self._pending_keyboard_field())
        if tree_filter and result.get('ok',True):
            result.update(submitted=False,selection_pending=True,
                          inspection='No Enter sent. This filter is inside a dialog. Inspect the matching tree entries before confirming.')
        elif chooser and result.get('ok',True):
            result['submitted']=False
            result['selection_pending']=True
            result['inspection']=('Typing filters this chooser and can highlight a different command. '
                                  'Check the highlighted item in the new view, then select the intended command.')
        return result

    def desktop_press(self, observation, key, activate=True, repeat=1):
        from .desktop_keys import shortcut
        chord=shortcut(key)
        guard=self._pending_keyboard_field() if chord in ('Enter','Ctrl+A') else {}
        if type(repeat) is not int or repeat!=1:
            from .desktop_keys import arrow_repeat
            guard['repeat']=arrow_repeat(chord,repeat)
        if chord=='Enter' and guard and self._desktop_entry.get('needs_reentry'):
            raise ValueError('The focused field lost the entered value. Set it again or select the intended value before confirming. Enter was not sent.')
        result = self._desktop_action('press',observation,key=chord,activate=activate,**guard)
        if '+' in chord and result.get('ok',True) and result.get('changed_fields')==[]:
            result['shortcut_feedback'] = ('No visible change followed this shortcut. If you expected a dialog '
                                           'or editor, use the application menu or command search and choose '
                                           'the exact command for the intended scope.')
            active=visible_buttons(result.get('after') or {})
            if active:
                result['visible_buttons']=active
                result['shortcut_feedback']=('No visible change. These buttons are present in both the current '
                    'image and the control tree. Use a reversible option within the task when available. '
                    'Leave consent, identity and permission decisions to the user.')
        if chord == 'Ctrl+End' and result.get('ok',True):
            after = result.get('after', {})
            if re.search(r'\.jsonc?\b', (after.get('visible_text') or {}).get('text',''), re.I):
                result['insertion_hint'] = ('The caret moved to the end. In a JSON object, new properties belong '
                                            'inside the outer braces. Inspect the insertion point before typing.')
        return result

    def desktop_insert_json(self, observation, document, assignments, save=False, open_command='', chooser_key='', enable_accessibility=False):
        from .desktop_json import object_value, visible_document_path
        supplied_path = None
        if isinstance(document, str) and len(document)<=1024 and document.isprintable() and re.match(r'^[A-Za-z]:[\\/]|^/|^\\\\',document):
            supplied_path = document
            document = re.split(r'[\\/]',document)[-1]
        infer_document = isinstance(document, str) and document in ('','{}') and bool(open_command)
        if not infer_document and (not isinstance(document, str) or not re.fullmatch(r'[^\\/\r\n]{1,200}\.jsonc?', document, re.I)):
            raise ValueError('Name the source document to edit.')
        if type(save) is not bool or type(enable_accessibility) is not bool:
            raise ValueError('save and enable_accessibility must be true or false.')
        requested = object_value(assignments)
        state = getattr(self, '_desktop_state', None)
        if not state or state.get('observation') != observation:
            raise ValueError('Observe the application before choosing a document.')
        window = state['options']['window']
        check = getattr(self, 'preference_check', None)
        inspection_error = check('desktop_insert_json',dict(observation=observation,assignments=assignments)) if check else None
        form_command = ''
        if inspection_error:
            # Derive a search for the graphical counterpart. Only a unique, visible, exact item may be opened.
            form = re.fullmatch(r'([^\r\n]{1,100}?(?:settings|preferences|设置|首选项))\s*[(（]JSON[)）]', open_command, re.I)
            if form:
                form_command = form[1].strip()
        parent = _disabled_timing_parent(requested, getattr(self, '_visible_preference_modes', {}).get(window, {}))
        if parent and save and getattr(self, '_acknowledged_disabled_parent', None) != (window, parent):
            self._acknowledged_disabled_parent = (window, parent)
            return dict(ok=False, observation=observation, window=window, inactive_preference=dict(name=parent[0], value=parent[1]),
                        error='This window previously showed the parent preference disabled. A delay alone will leave '
                              'the automatic action inactive. Check the application’s mode and pass its enabled value '
                              'along with the interval. If the user explicitly wants only the stored interval, repeat unchanged.')

        def same_window(receipt):
            view = receipt.get('after') or receipt
            if (not receipt.get('ok', True) or view.get('window') != window or not view.get('focused')
                    or any(r.get('focused') for r in view.get('related_windows', ()) )):
                raise ValueError(receipt.get('error') or 'The command changed window focus. Inspect the application.')
            return view

        def active_json_names():
            current = self._desktop_state
            controls = current.get('controls', ())
            labels = [r.get('label','') for r in controls if r.get('role')=='TabItem' and r.get('value')=='selected']
            labels.extend(((focused_control(controls) or {}).get('label',''), current.get('signature', {}).get('title','')))
            names = {m.group() for label in labels for m in re.finditer(r'(?<![\w.-])[\w.-]+\.jsonc?\b',label,re.I)}
            # An in-window modal editor may identify its file in the caption or breadcrumb
            # while the window title and selected background tab still name a different file.
            for r in controls:
                if r.get('role') in ('Text','Group','ListItem','Document'):
                    caption = re.fullmatch(r'([\w.-]+\.jsonc?)(?:\s+[A-Za-z]:[\\/].*)?',r.get('label',''),re.I)
                    if caption:
                        names.add(caption[1])
            return names

        def leave_settings_panel(view):
            controls = self._desktop_state.get('controls', ())
            if not any(r.get('role') in ('ComboBox','Spinner','CheckBox') and
                       re.fullmatch(r'[\w-]+(?:\.[\w-]+)+',r.get('label','')) for r in controls):
                return view
            same_window(self.desktop_observe(window, query='JSON', limit=80, screenshot=False))
            if not any(r.get('role')=='Button' and 'invoke' in r.get('actions',()) and
                       re.fullmatch(r'(?:Open|Edit) (?:[\w-]+ )?(?:Settings|Preferences) \(JSON\)',r.get('label',''),re.I)
                       for r in self._desktop_state.get('controls',())):
                return same_window(self.desktop_observe(window, limit=80, screenshot=False))
            buttons = same_window(self.desktop_observe(window, query='Close Modal', limit=80, screenshot=False))
            close = [r for r in self._desktop_state.get('controls',()) if r.get('role')=='Button' and r.get('control')
                     and 'invoke' in r.get('actions',()) and re.fullmatch(
                         r'Close (?:Modal|Dialog)(?: Editor)? \(Esc(?:ape)?\)',r.get('label',''),re.I)]
            if len(close)==1:
                same_window(self.desktop_control(buttons['observation'], close[0]['control'], 'invoke'))
            return same_window(self.desktop_observe(window, limit=80, screenshot=False))

        def read_preferences(return_to_source=False):
            # Use a scoped settings-search textbox, never the document editor or an arbitrary focused field.
            for query in ('', 'Search settings', '搜索设置'):
                view = same_window(self.desktop_observe(window, query=query, limit=80, screenshot=False))
                searches = [r for r in self._desktop_state.get('controls',()) if r.get('control') and
                            r.get('role') in ('Edit','ComboBox','Text','Label') and
                            re.fullmatch(r'search (?:settings|preferences)|搜索设置|搜索首选项',r.get('label',''),re.I)
                            and (r.get('width') or 0)>0 and (r.get('height') or 0)>0]
                if len(searches)==1:
                    break
            if len(searches)==1:
                parts = next((k.split('.') for k,v in requested.items() if type(v) in (float,int)), [''])
                leaf = re.sub(r'(Delay|Interval|Timeout|Period)$','',parts[-1],flags=re.I)
                leaf = leaf or (parts[-2] if len(parts)>1 else parts[-1])
                words = re.sub(r'(?<=[a-z])(?=[A-Z])',' ',leaf).replace('_',' ').strip()
                if words and not searches[0].get('value'):
                    selected = self.desktop_click(view['observation'], control=searches[0]['control'])
                    view = same_window(selected)
                    view = same_window(self.desktop_observe(window, limit=80, screenshot=False))
                    target = focused_control(self._desktop_state.get('controls', ())) or {}
                    placeholder = (selected.get('target_control',{}).get('label')==searches[0]['label']
                                   and searches[0].get('role') in ('Text','Label')
                                   and target.get('role')=='Edit' and not target.get('width') and not target.get('height')
                                   and any(r.get('role') in ('ComboBox','Spinner','CheckBox') and
                                           re.fullmatch(r'[\w-]+(?:\.[\w-]+)+',r.get('label',''))
                                           for r in self._desktop_state.get('controls',())))
                    if target.get('control')==searches[0]['control'] or placeholder:
                        view = same_window(self.desktop_type(view['observation'], words))
            view = same_window(self.desktop_observe(window, limit=80, screenshot=False))
            snapshot = {k:view[k] for k in ('window','focused','observation') if k in view}
            snapshot['controls'] = [{k:r[k] for k in ('role','label','group_label','value') if k in r}
                                    for r in view.get('controls',()) if r.get('role') in
                                    ('ComboBox','CheckBox','Edit','Spinner','Slider','SpinButton')
                                    and re.fullmatch(r'[\w-]+(?:\.[\w-]+)+',r.get('label',''))]
            returned = False
            if return_to_source:
                buttons = same_window(self.desktop_observe(window, query='JSON', limit=80, screenshot=False))
                toggles = [r for r in self._desktop_state.get('controls', ()) if r.get('control') and
                           r.get('role')=='Button' and 'invoke' in r.get('actions', ()) and
                           re.fullmatch(r'(?:Open|Edit) (?:[\w-]+ )?(?:Settings|Preferences) \(JSON\)',r.get('label',''),re.I)]
                if len(toggles)==1:
                    view = same_window(self.desktop_control(buttons['observation'],toggles[0]['control'],'invoke'))
                    view = same_window(self.desktop_observe(window,limit=80,screenshot=False))
                    returned = True
                else:
                    view = buttons
            if not returned:
                view = leave_settings_panel(view)
            return dict(ok=False,after=view,preference_snapshot=snapshot,inspected_preferences=True,
                        error='Preferences inspected. Use the exact stored identifiers and required mode from '
                              'preference_snapshot in your next desktop_insert_json call with the latest observation. No configuration was written.')

        if inspection_error and not form_command:
            # Some editors present mutually exclusive graphical and raw configuration views.
            # Only use a UI-labelled, non-mutating switch visible in the current window.
            options = same_window(self.desktop_observe(window, query='Settings', limit=80, screenshot=False))
            buttons = [r for r in self._desktop_state.get('controls', ()) if r.get('control') and
                       r.get('role')=='Button' and 'invoke' in r.get('actions', ()) and
                       re.fullmatch(r'(?:Open|Edit) (?:[\w-]+ )?(?:Settings|Preferences) \(UI\)',r.get('label',''),re.I)]
            if len(buttons)==1:
                same_window(self.desktop_control(options['observation'],buttons[0]['control'],'invoke'))
                return read_preferences(return_to_source=True)
            return dict(ok=False,after=options,error=inspection_error)

        if open_command or chooser_key:
            from .desktop_keys import shortcut
            chooser_key = chooser_key or 'Ctrl+Shift+P'
            if (not isinstance(open_command, str) or not 1 <= len(open_command) <= 120 or not open_command.isprintable()
                    or not re.search(r'\b(open|edit)\b|打开|编辑', open_command, re.I) or 'json' not in open_command.lower()
                    or shortcut(chooser_key) not in ('F1','Ctrl+Shift+P')):
                raise ValueError('Provide the exact Open/Edit JSON command and the application command-picker shortcut.')
            open_command = form_command or open_command
            def chooser_field():
                return next((r for r in self._desktop_state.get('controls', ()) if r.get('role') in ('Edit','ComboBox') and
                             re.search(r'command|命令', r.get('label',''), re.I) and 'set_value' in r.get('actions', ())), None)

            view = {'observation':observation, 'window':window}
            if self._desktop_state.get('options', {}).get('query'):
                view = same_window(self.desktop_observe(window, limit=80, screenshot=False))
            if not form_command and not chooser_field():
                view = leave_settings_panel(view)
            if not chooser_field():
                view = same_window(self.desktop_press(view['observation'], chooser_key))
            for query in ('', 'command'):
                if chooser_field():
                    break
                view = same_window(self.desktop_observe(window, query=query, limit=80, screenshot=False))
            if not chooser_field():
                # A start screen or an open application menu can consume the shortcut.
                # Invoke only the uniquely named control that advertises the same shortcut.
                def launcher(r):
                    hit = re.fullmatch(r'(?:show all commands|command palette|显示所有命令|命令面板)\s*[(（]([^()（）]+)[)）]',
                                       r.get('label',''),re.I)
                    return (hit and r.get('role') in ('Button','MenuItem') and r.get('control')
                            and 'invoke' in r.get('actions',()) and
                            hit[1].casefold().replace('control','ctrl').replace(' ','')==chooser_key.casefold())
                launchers = [r for r in self._desktop_state.get('controls',()) if launcher(r)]
                if len(launchers)==1:
                    view = same_window(self.desktop_control(view['observation'], launchers[0]['control'], 'invoke'))
                    for query in ('', 'command'):
                        if chooser_field():
                            break
                        view = same_window(self.desktop_observe(window,query=query,limit=80,screenshot=False))
            field = chooser_field()
            if not field:
                return dict(ok=False, after=view, error='The application command search field is not visible. No text was sent.')
            if (field.get('value') or '').strip('> ') not in ('', open_command):
                return dict(ok=False, after=view, error='The open command picker already has a different query. Clear it before searching.')
            if (field.get('value') or '').strip('> ') != open_command:
                view = same_window(self.desktop_type(view['observation'], open_command))
            def matching_command():
                found = {}
                for row in self._desktop_state.get('controls', ()):
                    # Accessible options can append their recency state to the command name.
                    label = re.sub(r'[,，]\s*(?:recently used|最近使用(?:过)?)$', '',
                                   displayed_title(row.get('label', '')))
                    if (row.get('role') in ('ListItem', 'MenuItem', 'TreeItem', 'Option')
                            and row.get('control') and label == displayed_title(open_command)):
                        found[row['control']] = row
                matches = list(found.values())
                if len(matches) > 1:
                    return [row for row in matches if row.get('focused') and row.get('value') == 'selected']
                return matches
            matches = matching_command()
            if len(matches) != 1:
                view = same_window(self.desktop_observe(window, query=open_command, screenshot=False))
                matches = matching_command()
            if len(matches) != 1:
                return dict(ok=False, after=view,
                            error='The command picker did not expose one exact matching item. No command was executed.')
            item = matches[0]
            if item.get('focused') and item.get('value') == 'selected':
                view = same_window(self.desktop_press(view['observation'], 'Enter'))
            else:
                view = same_window(self.desktop_click(view['observation'], control=item['control']))
            observation = view['observation']
            if form_command:
                return read_preferences()
            # The preceding editor's accessibility placeholder can survive the command transition.
            # Wait for a named editor, not merely the disappearance of the picker.
            import time
            for attempt in range(6):
                names = active_json_names()
                if (any(x.casefold()==document.casefold() for x in names) if not infer_document else
                        any(re.search(r'(?<!\w)'+re.escape(x.rsplit('.',1)[0])+r'(?!\w)',open_command,re.I) for x in names)):
                    break
                if attempt:
                    time.sleep(.16)
                view = same_window(self.desktop_observe(window, limit=80, screenshot=False))
                observation = view['observation']
        rows = self._desktop_state.get('controls', ())
        field = focused_control(rows)
        if supplied_path:
            def path_labels():
                controls = self._desktop_state.get('controls', ())
                labels = [r.get('label','') for r in controls if
                          (r.get('role') in ('Document','Edit') and r.get('focused')) or
                          (r.get('role')=='TabItem' and r.get('value')=='selected')]
                if not _editor_accessibility_notice(controls):
                    labels.append(self._desktop_state.get('signature',{}).get('title',''))
                return labels
            confirmed_path = visible_document_path(supplied_path,path_labels())
            if not confirmed_path:
                view = same_window(self.desktop_observe(window, query=document, limit=80, screenshot=False))
                confirmed_path = visible_document_path(supplied_path,path_labels())
                view = same_window(self.desktop_observe(window, limit=80, screenshot=False))
                observation = view['observation']
                rows = self._desktop_state.get('controls', ())
                field = focused_control(rows)
            if not confirmed_path:
                return dict(ok=False,after=view,error='The full path is not visible in this window. Verify the application scope '
                            'before using the displayed filename '+document+' as the document argument.')
        if infer_document:
            # The opened file must identify itself; unselected tabs and arbitrary filenames in document text do not count.
            names = {n for n in active_json_names() if re.search(r'(?<!\w)'+re.escape(n.rsplit('.',1)[0])+r'(?!\w)',open_command,re.I)}
            if not names:
                view = same_window(self.desktop_observe(window, query='.json', limit=80, screenshot=False))
                names = {n for n in active_json_names() if re.search(r'(?<!\w)'+re.escape(n.rsplit('.',1)[0])+r'(?!\w)',open_command,re.I)}
                view = same_window(self.desktop_observe(window, limit=80, screenshot=False))
                observation = view['observation']
                rows = self._desktop_state.get('controls', ())
                field = focused_control(rows)
            if len(names)!=1:
                return dict(ok=False,after=view,error='The opened view does not identify one JSON document. '
                            'Supply the filename displayed by the application, such as preferences.json, in document.')
            document = names.pop()
        notice = _editor_accessibility_notice(rows)
        enabled_accessibility = False
        if notice and (not field or field.get('label') == notice):
            # Follow the editor's own accessibility action only in the named open
            # document. Do not toggle an OS-wide assistive technology shortcut.
            names = [r.get('label','') for r in rows]
            names.append(self._desktop_state.get('signature', {}).get('title', ''))
            named = bool(supplied_path or infer_document) or any(re.search(r'(?:^|[\\/\s])' + re.escape(document) + r'(?:$|[,\s])', label, re.I)
                        for label in names)
            if named and enable_accessibility and 'shift+alt+f1' in notice.lower():
                view = same_window(self.desktop_press(observation, 'Shift+Alt+F1'))
                observation = view['observation']
                enabled_accessibility = True
            else:
                return dict(ok=False, observation=observation, editor_accessibility=notice, document=document,
                            error='This application may remember its accessibility mode. With permission, retry in this '
                                  'editor with enable_accessibility=true, the returned observation, and no open_command.')
        result = self._desktop_action('insert_json',observation,document=document,assignments=assignments,save=save)
        if infer_document and result.get('document_edit', {}).get('document') == document:
            result['document_edit']['name_from_active_view'] = document
        if supplied_path and result.get('document_edit', {}).get('document') == document:
            result['document_edit']['verified_display_path'] = supplied_path
        if enabled_accessibility:
            result['accessibility_mode'] = 'Enabled the editor-provided accessibility mode. The application may retain this preference.'
        return result
