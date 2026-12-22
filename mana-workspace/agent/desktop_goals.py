"""Associate verifiable desktop edits with the object and quantity in the request."""
from decimal import Decimal
import re
import unicodedata

from .observations import current_window


def _key(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', str(text)).casefold() if c.isalnum())


_LIMIT = re.compile(r'\b(max(?:imum)?|min(?:imum)?)\.?\s+([\w -]{2,40}?)\s+(?:to|at|of|=|:)\s*(?:just\s+)?(\d+(?:\.\d+)?)\s*(%?)',re.I)
_CN_LIMIT = re.compile(r'(最大|最小|上限|下限)([\u3400-\u9fff]{1,10}?)(?:调到|设为|设置为|改为|为|到|[:：])\s*(\d+(?:\.\d+)?)\s*(%?)')
_COLUMN = re.compile(r"""['"“‘]([^'"\n”’]{1,65})['"”’]\s*(?:column\b|列)""",re.I)
_ADDRESS = re.compile(r'[A-Z]{1,3}[1-9]\d{0,6}(?::[A-Z]{1,3}[1-9]\d{0,6})?',re.I)


def save_action(name, args, receipt):
    """A save gesture and a successful input are separate checks."""
    if name=='desktop_press':
        return args.get('key','').casefold().replace(' ','') in ('ctrl+s','control+s','cmd+s')
    if name!='desktop_click' and not (name=='desktop_control' and args.get('action')=='invoke'):
        return False
    label=(receipt.get('target_control') or {}).get('label','').strip().replace('&','').casefold()
    return bool(re.fullmatch(r'(?:save|save changes|保存|保存更改)(?:\s*[(（][a-z][)）])?(?:\s+(?:enter|ctrl\+s))?',label))


def confirmed_save(state, name, args, receipt):
    """Follow a Save action through a child format or overwrite confirmation."""
    view=receipt.get('after') or {}
    if not view.get('observation'):
        return False
    active=[r.get('window') for r in view.get('related_windows',()) if r.get('focused')]
    if save_action(name,args,receipt):
        state.pop('save_prompt',None)
        if len(active)==1 and active[0] and view.get('window') and active[0]!=view['window']:
            state['save_prompt']=[view['window'],active[0]]
        return not active
    if not state.get('save_prompt') or name not in ('desktop_click','desktop_control','desktop_press','desktop_type'):
        return False
    parent,prompt=state.pop('save_prompt')
    if (view.get('window')!=parent or active or not view.get('focused') or
            receipt.get('input_window_id')!=prompt or
            not (name=='desktop_click' or name=='desktop_control' and args.get('action')=='invoke')):
        return False
    target=receipt.get('target_control') or {}
    label=target.get('label','').replace('&','').strip()
    return (target.get('role')=='Button' and bool(re.fullmatch(
        r'(?:use [^\n]{1,80} format|使用[^\n]{1,80}格式|overwrite|replace|覆盖|替换)(?:\s*[(（][a-z][)）])?',label,re.I)))


def save_picker(rows):
    """Describe a visible filename field separately from inline file renaming."""
    def caption(row):
        label = row.get('label','').replace('&','').casefold()
        return re.sub(r'\s*[(（][a-z][)）]', '',label).strip(' \t:：')
    def usable(row):
        return row.get('control') and row.get('width',0)>0 and row.get('height',0)>0
    names = [r for r in rows if usable(r) and r.get('role') in ('Pane','Edit','ComboBox')
             and caption(r) in ('file name','filename','文件名','文件名称')]
    confirm = [r for r in rows if usable(r) and r.get('role') in ('Button','Pane','SplitButton')
               and caption(r) in ('save','export','保存','导出')]
    if not names or len(confirm)!=1:
        return
    lists = [r for r in rows if usable(r) and r.get('role') in ('ListItem','DataItem')]
    inline = [r['control'] for r in lists]
    for row in rows:
        if row.get('role')!='Edit' or not usable(row):
            continue
        x,y = row['x']+row['width']/2,row['y']+row['height']/2
        if any(r['x']<=x<r['x']+r['width'] and r['y']<=y<r['y']+r['height'] for r in lists):
            inline.append(row['control'])
    fields = [r for r in names if r['control'] not in inline]
    if not fields:
        return
    field = min(fields,key=lambda r:(r['role']!='Edit', r['role']!='ComboBox'))
    return dict(filename_control=field['control'],confirm_control=confirm[0]['control'],
                file_list_controls=inline[:48],
                hint='The file list selects or renames existing files. Click filename_control and type with '
                     'replace=true to change the destination. The file is pending until the dialog is confirmed and closes.')


def _single_output(request):
    """Resolve only a single named save, never a requested window-switch task."""
    if (not re.search(r'\b(?:save|export)\b|保存|导出',request,re.I) or
            re.search(r'\b(?:windows?|focus|switch|activate|compare|both)\b|窗口|聚焦|切换|对比',request,re.I)):
        return ''
    names = re.findall(r"""["“‘']([^\\/:"'”’\n]{1,150}\.[a-zA-Z0-9]{1,12})["”’']""",request)
    return names[0] if len(names)==1 else ''


def _quantity(task):
    if not re.search(r'\b(?:set|change|adjust|limit|cap)\b|设|调|改',task,re.I):
        return
    match = _LIMIT.search(task) or _CN_LIMIT.search(task)
    if match:
        kind, subject, amount, unit = match.groups()
        upper = kind.casefold().startswith('max') or kind in ('上限','最大')
        return ('maximum' if upper else 'minimum', subject, amount, unit)


def _bound(text, kind):
    return re.search(r'\bmax(?:imum)?\b|最大|上限' if kind=='maximum' else
                     r'\bmin(?:imum)?\b|最小|下限',text,re.I)


def _read_bound(view, goal):
    kind, subject, amount, unit = goal
    def label(text):
        return _bound(text,kind) and _key(subject) in _key(text)
    values = []
    inactive = False
    rows = view.get('controls',())
    for row in rows:
        if row.get('role') not in ('Edit','Slider','Spinner','ComboBox','SpinButton') or 'value' not in row:
            continue
        if row.get('disabled'):
            inactive |= any(bool(label(row.get(k,''))) for k in ('label','group_label'))
            continue
        if any(label(row.get(k,'')) for k in ('label','group_label')):
            values.append(str(row['value']))
        elif not row.get('label') and 'x' in row:
            # Only one adjacent caption on the same baseline may name an unnamed editor.
            nearby = [r for r in rows if r.get('label') and r.get('role') in ('Text','Static','Label')
                      and 'x' in r and 0<=row['x']-r['x']-r.get('width',0)<=100 and
                      abs(row['y']+row['height']/2-r['y']-r['height']/2)<=max(6,row['height']/2)]
            if len(nearby)==1 and label(nearby[0]['label']):
                values.append(str(row['value']))
    if not values and not inactive:
        for line in (view.get('visible_text') or {}).get('text','').splitlines():
            if (label(line) and re.fullmatch(r'[^0-9]*[:=]\s*\d+(?:\.\d+)?\s*%?',line.strip())
                    and (not unit or line.strip().endswith(unit))):
                values.append(re.search(r'\d+(?:\.\d+)?\s*%?$',line.strip())[0])
    if inactive:
        return False
    if values:
        return all(re.fullmatch(r'\s*\d+(?:\.\d+)?\s*%?\s*',v)
                   and Decimal(v.strip().rstrip('%').strip())==Decimal(amount) for v in values)


def _page_options(view):
    """Describe visible alternatives to a selected edge-of-dialog radio group."""
    height = view.get('height',0)
    if not view.get('parent_window') or not height:
        return ''
    modes = [r for r in view.get('controls',()) if _key(r.get('role',''))=='radiobutton'
             and r.get('label') and r.get('actions') and not r.get('disabled')
             and r.get('control') and 'y' in r and 'height' in r
             and (r['y']<height*.12 or r['y']+r['height']>height*.88)]
    for current in modes:
        if current.get('value') not in ('On','selected','checked'):
            continue
        choices = [r for r in modes if r.get('value') in ('Off','not selected','unchecked')
                   and abs(r['y']-current['y'])<=max(3,current['height']//2)]
        if 1<=len(choices)<=4:
            return ('Selected option "'+current['label'][:60]+'". Other visible options on this row: '+
                    ', '.join('"'+r['label'][:60]+'" ('+r['control']+')' for r in choices)+'.')
    return ''


def _match_column(label, columns):
    hits = []
    for key,c in columns.items():
        s = _key(c.get('header',''))
        if s and (s == _key(label) or len(s)>=5 and s in _key(label)):
            hits.append(key)
    return hits[0] if len(hits)==1 else None


def _digit_width(task):
    """Require one unambiguous width, ignoring numbers embedded in header names."""
    words = 'one two three four five six seven eight nine ten eleven twelve'.split()
    pattern = r'\b(\d{1,3}|'+'|'.join(words)+r')[-\s]+digits?\b|(\d{1,3})\s*位'
    sizes = {words.index(v)+1 if v in words else int(v)
             for pair in re.findall(pattern, _COLUMN.sub('', task.casefold()))
             for v in pair if v}
    return sizes.pop() if len(sizes)==1 else None


def _line_range(task):
    """Only explicit inclusive line ranges in edit requests."""
    if not re.search(r'\b(?:indent\w*|dedent\w*|outdent\w*|unindent\w*|comment|uncomment|replace|delete|remove)\b|缩进|注释|替换|删除',task,re.I):
        return
    spans=re.findall(r'(?:\blines?\s*|第\s*)([1-9]\d{0,6})\s*行?\s*(?:to|through|[-–—]|至|到)\s*(?:lines?\s*|第\s*)?([1-9]\d{0,6})\s*行?',task,re.I)
    if len(spans)==1:
        start,end=map(int,spans[0])
        if start<end:
            return start,end


def _caret_status(view):
    """One unambiguous editor status readout, with common OCR digit substitutions."""
    text=(view.get('visible_text') or {}).get('text','')
    matches=re.findall(r'(?:\b(?:ln|line)\s*|行\s*)([\dIOl]{1,7})\s*[,，]\s*(?:col(?:umn)?|列)\s*([\dIOl]{1,7})\b'
                       r'([^\n]{0,42})',text,re.I)
    if len(matches)!=1:
        return
    row,col,tail=matches[0]
    convert=str.maketrans('IiLlOo','111100')
    row,col=int(row.translate(convert)),int(col.translate(convert))
    if row and col:
        return row,col,bool(re.search(r'\bselected\b|已选|选中',tail,re.I))


class DesktopGoal:
    def __init__(self, task, saved=None):
        task = task.partition('\n\n')[0]
        self.output = _single_output(task)
        self.saving = bool(re.search(r'\b(?:save|export)\b|保存|导出',task,re.I)) and not re.search(
            r'\b(?:rename|discard|cancel)\b|重命名|取消|放弃',task,re.I)
        self.export = bool(re.search(r'\bexport\b|导出',task,re.I)) and not re.search(
            r'\b(?:cancel|discard|close)\b|取消|放弃|关闭',task,re.I)
        ext = re.search(r'(?:\b(?:to|into|as)\s+(?:(?:an?|the)\s+)?|导出(?:为|成)\s*)'
                        r'["\x60.]?([A-Z][A-Z0-9]{1,9})(?![a-zA-Z0-9])',task,re.I)
        self.export_format = (ext[1].lower() if self.export and ext and
                              (ext[1].isupper() or re.search(r'[\x60.]'+re.escape(ext[1])+r'\b',task)) else '')
        self.limit = _quantity(task)
        self.line_range = _line_range(task)
        self.visual_edit = bool(re.search(r'\b(?:draw|sketch|paint|outline|trace|resize|drag)\b|绘制|画出|画一个|拖动|拖拽|缩放',task,re.I))
        self.removal = bool(re.search(r'\b(?:delete|remove|clear|erase|purge)\b|删除|移除|清除|清空|擦除',task,re.I))
        self.collection_removal = self.removal and bool(re.search(
            r'\b(?:all|selected|matching|records?|entries|items?|history|files?|messages?|rows?)\b|'
            r'记录|条目|历史|筛选|选中|文件|消息',task,re.I))
        self.selection_anchor = None
        self.grid_anchor = None
        self.explicit_ranges = set(re.findall(r'\b[A-Z]{1,3}\d{1,7}:[A-Z]{1,3}\d{1,7}\b',task.upper()))
        columns = list(_COLUMN.finditer(task))
        self.columns = None
        if len(columns)==2 and re.search(r'\b(?:fill|populate|copy|write|place|pad)\b|填充|写入|复制到',task,re.I):
            between = task[columns[0].end():columns[1].start()]
            if re.search(r'\b(?:from|using|based on)\b|根据|来自',between,re.I):
                columns.reverse()
            elif not re.search(r'\b(?:into|in|to)\b|到|至',between,re.I):
                columns = []
            self.columns = [m[1] for m in columns]
        self.zero_fill = bool(re.search(r'\bzero(?:es|s)?\b|补零|补0',task,re.I) and
                              re.search(r'pad|leading|in front|左|前',task,re.I))
        self.digit_width = _digit_width(task) if self.zero_fill else None
        self.state = dict(saved or {})
        self.view = {}

    def save_proof(self, name, args, receipt):
        """Resolve refused exploratory focus only on affirmative delivery evidence.

        Never retry a refusal or grant a target. Require the edited document,
        the observed child and its return to the same renamed document.
        """
        if not self.output:
            return ()
        if name=='desktop_focus' and receipt.get('approval_denied') and not self.state.get('edited'):
            key=receipt.get('target_window_id') or args.get('window')
            if key and not receipt.get('ok'):
                self.state['declined']=list(dict.fromkeys([*self.state.get('declined',()),key]))[-8:]
        if not self.state.get('declined') or not receipt.get('ok'):
            return ()
        view=receipt if name=='desktop_observe' else receipt.get('after') or {}
        win=view.get('window')
        if not win or not view.get('observation') or not view.get('focused') or not current_window(view,win):
            return ()
        if (name=='desktop_type' and not view.get('parent_window') and
                (receipt.get('text_entry') or {}).get('state')=='visible_text_contains_input' and
                set(receipt.get('changed_fields',())).intersection(('text','controls'))):
            self.state['edited']=win
            self.state.pop('dialog',None)
        elif (name=='desktop_type' and args.get('text')==self.output and
              view.get('parent_window') and view.get('parent_window')==self.state.get('edited') and
              (receipt.get('text_entry') or {}).get('state')=='visible_text_contains_input'):
            self.state['dialog']=win
        elif (save_action(name,args,receipt) and win==self.state.get('edited') and
              self.state.get('dialog') and receipt.get('input_window_id')==self.state['dialog'] and
              re.match(re.escape(self.output)+r'(?:$|\s+[-–—|]\s+)',view.get('title',''),re.I)):
            return [k for k in self.state.pop('declined') if k not in (win,self.state['dialog'])]
        return ()

    def _goal_text(self):
        kind,subject,n,u=self.limit
        return f'{kind} {subject} = {n}{u}'

    def _unavailable_selector(self, view):
        """Restrict repeat warnings to a complete list from a live child dialog."""
        formats = view.get('format_choices') or {}
        if (not self.export_format or not view.get('parent_window') or
                not formats.get('masks_complete') or not formats.get('control')):
            return
        aliases = next((group for group in ({'jpeg','jpg','jpe'}, {'tiff','tif'}, {'htm','html'})
                        if self.export_format in group), {self.export_format})
        if not formats.get('available') or aliases.intersection(formats['available']):
            return
        return next((row for row in view.get('controls',())
                     if row.get('control')==formats['control']),None)

    @staticmethod
    def _hits_selector(row,args):
        if args.get('control'):
            return args['control']==row['control']
        if not all(isinstance(args.get(k),int) for k in ('x','y')):
            return False
        return (row.get('x',0)<=args['x']<row.get('x',0)+row.get('width',0)
                and row.get('y',0)<=args['y']<row.get('y',0)+row.get('height',0))

    def before(self, name, args):
        if not self.view or self.view.get('observation') != args.get('observation'):
            return
        if self.view.get('oversize_selection') and (name=='desktop_type' or
                name=='desktop_press' and args.get('key','').casefold() in
                ('ctrl+d','ctrl+v','ctrl+x','delete','backspace')):
            return 'No change sent. '+self.view['oversize_selection']
        if self.line_range and self._selection_edit(name,args) and self.view.get('incomplete_range'):
            self.state['range_pending']=True
            return 'Edit withheld. '+self.view['incomplete_range']
        selector=self._unavailable_selector(self.view)
        if (selector and self.view.get('selector_checked') and name=='desktop_click'
                and self._hits_selector(selector,args)):
            return ('No second click sent. The inspected list has no '+self.export_format.upper()+
                    ' option. Return to the document and inspect its export commands.')
        search=self.view.get('application_search')
        if (self.limit and name=='desktop_type' and search and not search.get('focused') and
                (self.view.get('focused_control') or {}).get('control')!=search['control']):
            query=_key(args.get('text',''))
            if query and query in _key(self._goal_text()) and not query.isnumeric():
                return ('No text sent. Keyboard focus is unconfirmed. To filter this tree, use desktop_control '
                        'with action=set_value and control='+search['control']+
                        ' or click this field first. Inspect which categories remain visible.')
        picker = self.view.get('save_picker')
        if self.saving and picker and name=='desktop_control' and args.get('action')=='set_value':
            target = args.get('control')
            if any(row.get('control') in picker['file_list_controls'] and
                   target in (row.get('control'),row.get('label')) for row in self.view.get('controls',())):
                return ('No value sent. That edits an existing file in the list. The destination field is '+
                        picker['filename_control']+'. Click it and use desktop_type with replace=true.')
        if self.limit and name in ('desktop_click','desktop_control'):
            for c in self.view.get('controls',()):
                if not ((args.get('control') and c.get('control')==args['control']) or
                        (args.get('label') and c.get('label')==args['label'])):
                    continue
                text = c.get('label','')
                if (not self.state.get('bound_ok') and not self.state.get('field_input')
                        and self.state.get('inactive_warning')!=self.view.get('window')
                        and save_action(name,args,{'target_control':c})
                        and (options := _page_options(self.view))
                        and any(r.get('disabled') and str(r.get('value','')).strip().rstrip('%').strip()==self.limit[2]
                                and _key(r.get('role','')) in ('slider','spinner','spinbutton','edit')
                                for r in self.view.get('controls',()))):
                    self.state['inactive_warning']=self.view['window']
                    return ('Save not sent. A disabled field contains the requested number, but no active field '
                            'confirms '+self._goal_text()+'. '+options+' Inspect a different view for the limit.')
                if c.get('role') not in ('CheckBox','RadioButton','Edit','Slider','Spinner'):
                    continue
                if (re.search(r'\b(?:start(?:up|ing)?|initial|default|current)\b|初始|默认|启动|当前',text,re.I)
                        and not _bound(text,self.limit[0]) and
                        (_key(self.limit[1]) in _key(text) or re.search(r'\b(?:level|value)\b|值',text,re.I))):
                    return (f'No change sent. "{text}" changes a starting or current value. The requested limit is '
                            +self._goal_text()+'. Find the control for that limit in the available settings or search.')
        if not self.columns:
            return
        grid = self.view.get('visible_grid') or {}
        focus = (self.view.get('focused_control') or {}).get('control')
        editing = (self.view.get('window') == self.state.get('window') and focus and
                   focus == self.state.get('address_control'))
        if editing and name=='desktop_press' and args.get('key','').lower().replace('control+','ctrl+') in (
                'ctrl+d','ctrl+v','ctrl+shift+end','ctrl+shift+home'):
            return ('No input sent. The address field still has focus. Enter the complete first:last range '
                    'there and press Enter to transfer focus to the grid. Check the selected range before using a grid shortcut.')
        if name!='desktop_type':
            return
        col = self.state.get('target')
        text = str(args.get('text','')).strip()
        if editing and text.startswith('='):
            return 'No input sent. Commit or cancel the address entry before entering a formula in a cell.'
        if grid and _ADDRESS.fullmatch(text) and args.get('submit'):
            focus = self.view.get('focused_control') or {}
            if not focus.get('control') or focus['control']!=grid.get('address_control'):
                return ('No text entered. A cell address typed in the grid overwrites data. '
                        'Select the address field '+str(grid.get('address_control'))+
                        ' before entering a range, or click the target cell.')
        if (grid and col and text.startswith('=') and not re.match(r'^'+re.escape(col)+r'\d',grid['address'])
                and not self.view.get('focused_control',{}).get('role')=='Edit'):
            return f"No formula entered. Selection {grid['address']} is outside the destination column {col}."

    @staticmethod
    def _selection_edit(name,args):
        return (name=='desktop_type' or name=='desktop_press' and
                str(args.get('key','')).lower() in ('tab','shift+tab','delete','backspace','ctrl+x'))

    def _check_lines(self, name, args, receipt, view):
        start,end=self.line_range
        same=self.view.get('window')==view.get('window')
        prev=_caret_status(self.view) if same else None
        pos=_caret_status(view)
        key=args.get('key','').casefold() if name=='desktop_press' else ''
        extending=key.startswith('shift+') or key.startswith('ctrl+shift+')
        if self._selection_edit(name,args) and same:
            if self.view.get('incomplete_range'):
                self.state['range_pending']=True
                receipt['goal_check']=self.view['incomplete_range']
            elif self.view.get('range_covered') and receipt.get('changed_fields'):
                self.state.pop('range_pending',None)
        if not same or (name!='desktop_observe' and not extending):
            self.selection_anchor=None
        elif extending and prev and not prev[2]:
            self.selection_anchor=prev[:2]
        if not pos or not pos[2] or self.selection_anchor!=(start,1):
            return
        row,col,_=pos
        if row==end and col==1:
            msg=(f'The selection ends at line {end}, column 1. It contains no text from line {end}. '
                 'Extend into that line (Shift+End selects to the end of the line) and check the selection before editing.')
            view['incomplete_range']=msg
            receipt['goal_check']=msg
        elif (row==end and col>1) or (row==end+1 and col==1):
            view['range_covered']=True

    def _grid_scope(self, view, receipt):
        # A large highlight can hide the grid lines that identified the address
        # field. Trust that field only in the same window, with the same ID.
        grid=view.get('visible_grid') or {}
        if grid.get('address_control'):
            self.grid_anchor=(view['window'],grid['address_control'])
        if not self.grid_anchor or self.grid_anchor[0]!=view.get('window'):
            return
        fields=[c for c in view.get('controls',()) if c.get('control')==self.grid_anchor[1]
                and c.get('role') in ('Edit','ComboBox') and not c.get('focused')]
        if len(fields)!=1:
            return
        address=str(fields[0].get('value','')).upper()
        m=re.fullmatch(r'[A-Z]{1,3}([1-9]\d{0,6}):[A-Z]{1,3}([1-9]\d{0,6})',address)
        if not m or address in self.explicit_ranges:
            return
        rows=abs(int(m[2])-int(m[1]))+1
        if rows>=100000:
            msg=(f'Selection {address} spans {rows:,} rows and may extend far beyond the data. '
                 'Check the last populated row of the source column. Select only the intended range '
                 'using the address field '+self.grid_anchor[1]+'.')
            view['oversize_selection']=msg
            receipt['goal_check']=msg

    def record(self, name, args, receipt):
        if not name.startswith('desktop_'):
            return
        view = receipt if name=='desktop_observe' else receipt.get('after') or {}
        if not receipt.get('ok') or not view.get('observation') or not current_window(view,view.get('window')):
            return
        if self.visual_edit and name=='desktop_drag':
            delta=(receipt.get('drag_region_change') or {}).get('changed_pixels')
            # Only a measured no-op is negative evidence. An unrelated save,
            # menu animation or regenerated observation cannot undo that fact.
            if delta==0 or (delta is None and receipt.get('changed_fields')==[]):
                self.state.setdefault('unchanged_drag',view.get('window'))
            elif (type(delta) is int and delta>0
                  and self.state.get('unchanged_drag')==view.get('window')):
                self.state.pop('unchanged_drag',None)
        if self.removal:
            target=receipt.get('target_control') or {}
            if (name in ('desktop_control','desktop_type') and
                    (name=='desktop_type' or args.get('action')=='set_value')):
                self.state['field_input']=True
            if (name=='desktop_press' and str(args.get('key','')).casefold() in ('delete','shift+delete','backspace')
                    or (name=='desktop_click' or name=='desktop_control' and args.get('action')=='invoke')
                    and re.search(r'\b(?:delete|remove|clear|erase|purge)\b|删除|移除|清除|清空|擦除',
                                  str(target.get('label','')),re.I)):
                # Deleting text in a search field does not remove the items.
                editing = (view.get('focused_control') or {}).get('role','').casefold() in ('edit','entry','textbox')
                if not (name=='desktop_press' and editing):
                    self.state['removal_input']=True
                    self.state['removal_no_change']=receipt.get('changed_fields')==[]
        if self.grid_anchor or view.get('visible_grid'):
            self._grid_scope(view, receipt)
        if not (self.limit or self.columns or self.export or self.saving or self.line_range):
            if self.grid_anchor:
                self.view=view
            return
        if self.line_range:
            self._check_lines(name,args,receipt,view)
        picker = None
        if self.saving:
            picker = view.get('save_picker') or save_picker(view.get('controls', ()))
            if picker:
                view['save_picker']=picker
        if self.export:
            self._check_export(name,args,receipt,view)
        if self.saving:
            if picker:
                self.state['save_dialog']=view['window']
                receipt.setdefault('goal_check','Save dialog still open. The confirmation control is '+picker['confirm_control']+'.')
            elif self.state.get('save_dialog') and view.get('window')!=self.state['save_dialog']:
                if (receipt.get('input_window_id')==self.state['save_dialog'] and
                        (save_action(name,args,receipt) or name=='desktop_press' and args.get('key','').casefold() in ('enter','return')
                         or re.match(r'export\b|导出',(receipt.get('target_control') or {}).get('label',''),re.I))):
                    self.state.pop('save_dialog',None)
        self.view = view
        if self.limit:
            found = _read_bound(view,self.limit)
            if name=='desktop_type' or (name=='desktop_control' and args.get('action')=='set_value'):
                self.state['field_input']=True
            if found is not None:
                self.state['bound_ok'] = found
            label = (receipt.get('target_control') or {}).get('label','')
            if re.match(r'cancel\b|取消',label,re.I) or (name=='desktop_press' and args.get('key','').lower() in ('esc','escape')):
                self.state['bound_ok'] = False
            if not self.state.get('bound_ok'):
                receipt['goal_check'] = ('Read back '+self._goal_text()+
                    ' on a control explicitly naming the limit. A startup/default value or current level cannot confirm it.')
                search=view.get('application_search') or {}
                matches = [item for item in view.get('scroll_hints', ())
                           if _bound(item['label'],self.limit[0]) and _key(self.limit[1]) in _key(item['label'])]
                editors = [row for row in view.get('controls',()) if row.get('control') and not row.get('disabled')
                           and 'set_value' in row.get('actions',()) and _bound(row.get('label',''),self.limit[0])
                           and _key(self.limit[1]) in _key(row.get('label',''))]
                if len(editors)==1:
                    receipt['goal_check'] += (' Matching visible field: '+editors[0]['control']+
                        '. Use desktop_control with action=set_value and check the field again before saving.')
                elif found is None and len(matches)==1:
                    target = matches[0]
                    receipt['goal_check'] += (' The matching field is clipped by its scroll area. Use desktop_scroll '
                        f"at x={target['x']}, y={target['y']}, direction={target['direction']}, then inspect its new location.")
                elif search.get('control'):
                    qualifier=self.limit[0]
                    subject=self.limit[1].strip()
                    common=search.get('also_visible_for') or {}
                    terms={_key(search.get('filter_text','')),_key(common.get('term',''))}
                    pair=terms=={_key(qualifier),_key(subject)}
                    receipt['goal_check'] += (' The navigation tree has a search field, control '+
                                              search['control']+'. Use desktop_control with action=set_value. '
                                              'A desktop_observe query only filters the current view.')
                    if pair and len(common.get('leaves',()))==1:
                        match=common['leaves'][0]
                        receipt['goal_check'] += (' One visible leaf matched both filters: '+
                            ' / '.join(match['path'])+' (current control '+match['control']+'). '
                            'Inspect that page for the exact label and units before changing a value.')
                    elif not search.get('filter_text'):
                        receipt['goal_check'] += ' Try one distinctive word such as "'+qualifier+'" without the value.'
                    elif not search.get('visible_items'):
                        receipt['goal_check'] += (' No tree items visible. The details can belong to the previous page. '
                                                  'Try a single word such as "'+qualifier+'" or a synonym.')
                    elif search['visible_items']>5 and not pair:
                        next_term=subject if _key(search['filter_text'])==qualifier else qualifier
                        receipt['goal_check'] += (' Many matches. Filter separately by "'+next_term+
                                                  '" to find categories shared by both filters.')
                    else:
                        receipt['goal_check'] += (' Inspect the filtered branches and open a matching leaf. '
                                                  'Expanded ancestor rows need not contain the setting themselves.')
                elif found is None and (options := _page_options(view)):
                    receipt['goal_check'] += (' No matching field identified. '+options+
                                              ' Inspect alternative views before saving. A filter only searches the current page.')
                elif view.get('search_miss'):
                    receipt['goal_check'] += (' No match on this page. Inspect the visible navigation controls '
                                              'for a wider scope or another category. Repeating a filter cannot change pages.')
                if any(c.get('disabled') and 'value' in c and _key(c.get('role','')) in
                       ('slider','edit','spinner','spinbutton') for c in view.get('controls',())):
                    receipt['goal_check'] += ' Disabled fields are inactive even when their numbers match.'
        if (name=='desktop_type' or name=='desktop_press' and
                args.get('key','').lower() in ('ctrl+v','ctrl+x','ctrl+z','delete','ctrl+d','backspace')):
            self.state['grid_ok']=False
        grid = view.get('visible_grid')
        if not self.columns or not grid:
            return
        src,dst = (_match_column(h,grid['columns']) for h in self.columns)
        if not src or not dst or src==dst:
            return
        if self.state.get('window') not in (None,view['window']):
            return
        s,d = (grid['columns'][k] for k in (src,dst))
        self.state.update(window=view['window'],target=dst,address_control=grid.get('address_control'))
        self.state['grid_ok'] = (s['populated_below']>0 and d['populated_below']>=s['populated_below']
                                  and any(d['samples']) and not any(
                                      re.search(r'#(?:ERR|VALUE|REF|NAME|N/A)|Err:',v,re.I) for v in d['samples']))
        if self.zero_fill:
            pairs = [(a,b) for a,b in zip(s['samples'],d['samples']) if a.isdecimal() and b.isdecimal()]
            self.state['grid_ok'] &= (bool(pairs) and len({len(b) for _,b in pairs})==1 and
                                      (not self.digit_width or all(len(b)==self.digit_width for _,b in pairs)) and
                                      all(a.zfill(len(b))==b for a,b in pairs) and
                                      (bool(self.digit_width) or any(len(b)>len(a) for a,b in pairs)))
        receipt['goal_check'] = (f'Source {src} ({self.columns[0]}), destination {dst} ({self.columns[1]}). '
            f"Visible filled rows {s['populated_below']} vs {d['populated_below']}. "
            'Check result samples and save changes.' if self.state['grid_ok'] else
            f'Source {src} ({self.columns[0]}) has {s["populated_below"]} visible rows. '
            f'Destination {dst} ({self.columns[1]}) has {d["populated_below"]}. Verify the correct column and values.')
        if self.digit_width:
            receipt['goal_check'] += f' Expected width: {self.digit_width} digits, including leading zeros.'
        if grid.get('address_editing'):
            receipt['inspection'] = ('The address field is active. Its text is a draft, not a confirmed selection. '
                                     'Enter commits the address or entire first:last range to the grid. '
                                     'A pasted value now would overwrite the address.')
            if receipt.get('field_entry',{}).get('state')=='value_confirmed':
                receipt['field_entry']['selection_pending']=True

    def _check_export(self,name,args,receipt,view):
        chooser = self.state.get('chooser')
        # Fixed-format exports can have a filename picker without a list
        # of formats. A later confirmation in that picker can supersede
        # a cancelled Save As, but only for the same parent document.
        if (view.get('format_choices') or view.get('save_picker')) and view.get('parent_window'):
            self.state['chooser'] = (view['window'],view['parent_window'])
            if not view.get('format_choices'):
                return
            selector=self._unavailable_selector(view)
            if selector:
                if (self.view.get('window')==view['window'] and
                        self.view.get('format_choices')==view['format_choices'] and
                        (self.view.get('selector_checked') or (name=='desktop_click' and
                         args.get('observation')==self.view.get('observation') and
                         self._hits_selector(selector,args)))):
                    view['selector_checked']=True
                cancel=[r['control'] for r in view.get('controls',()) if r.get('control')
                        and r.get('role') in ('Button','Pane') and
                        r.get('label','').strip().replace('&','').casefold() in ('cancel','取消')]
                hint='Cancel control '+cancel[0]+'. ' if len(cancel)==1 else ''
                receipt['goal_check']=(self.export_format.upper()+' is absent from this format list. '
                    'Changing the filename will not convert the document. '+hint+
                    'Return to the document and inspect its export commands.')
            elif (self.export_format and 'masks_complete' not in view['format_choices']
                  and self.export_format not in view['format_choices']['available']):
                receipt['goal_check']=self.export_format.upper()+' was not seen among the listed formats. Check the export options.'
        elif chooser and view.get('window') == chooser[1]:
            # Escape may just collapse a list. Only count an actual return
            # from the file dialog to the same parent document.
            self.state.pop('chooser',None)
            label=(receipt.get('target_control') or {}).get('label','').strip().replace('&','')
            if ((name=='desktop_press' and args.get('key','').casefold() in ('escape','esc')) or
                    re.match(r'cancel\b|取消',label,re.I)):
                self.state['export_cancelled']=True
                self.state['cancelled_parent']=chooser[1]
                receipt['goal_check']='The format dialog was cancelled. No file delivery was confirmed.'
            elif (receipt.get('input_window_id')==chooser[0] and
                  self.state.get('cancelled_parent',chooser[1])==chooser[1] and
                  view.get('focused') and
                  (save_action(name,args,receipt) or re.match(r'export\b|导出',label,re.I)
                   or name=='desktop_press' and args.get('key','').casefold() in ('enter','return'))):
                self.state.pop('export_cancelled',None)
                self.state.pop('cancelled_parent',None)

    def unverified_absence(self,answer):
        # A search can be limited to one view or filter. Do not infer that a
        # requested removal succeeded from a negative search alone.
        return bool(self.removal and self.state.get('field_input') and not self.state.get('removal_input')
                    and re.search(r"\b(?:there (?:are|is|were|was) no|no (?:matching |search )?(?:results|matches|entries|items|records)|"
                                  r"(?:could(?:n't| not)|did(?:n't| not)) find (?:any|a)|nothing to (?:delete|clear|remove))\b|"
                                  r"未(?:搜索|检索|查找|找到|搜)到?|没有(?:任何|找到|匹配|相关)|无需(?:删除|移除|清理)",answer,re.I))

    def pending(self):
        if self.collection_removal and self.state.get('field_input') and (
                not self.state.get('removal_input') or self.state.get('removal_no_change')):
            return ('Filtering or changing a search field does not confirm removal. Verify the target list '
                    'without repeating a destructive operation. If uncertain, report the missing evidence.')
        if self.state.get('unchanged_drag'):
            return ('The last drag did not visibly change the target area. Check the intended tool and surface. '
                    'A Save or a window change cannot verify a visual edit. Report any unverified result.')
        if self.state.get('range_pending'):
            return 'The end of the requested range was excluded. Verify that the edit includes its last line before reporting completion.'
        if self.saving and self.state.get('save_dialog'):
            return 'No confirmed save. Naming or selecting an item in the file dialog does not write the document.'
        if self.export and self.state.get('export_cancelled'):
            return 'The export dialog was cancelled. Complete the export and verify the output before claiming success.'
        if self.limit and not self.state.get('bound_ok'):
            return 'No readback confirms '+self._goal_text()+'. Verify the actual limit, not an ordinary value.'
        if self.columns and self.state.get('target') and not self.state.get('grid_ok'):
            return 'Destination column '+self.state['target']+' is empty, incomplete or unreadable. Verify the filled cells before reporting success.'
