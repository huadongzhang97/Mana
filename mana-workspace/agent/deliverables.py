"""Verify named workspace outputs and spreadsheet attachments."""
import json
from decimal import Decimal
import re
import stat


_FILENAME = r'[\w.-]+(?:[/\\][\w.-]+)*\.[a-zA-Z0-9]{1,12}'
_QUOTES = r"""["'`“”]?"""
EXPLANATION = re.compile(r'^\s*(?:how (?:do|can|should|would)|what (?:is|does|are)|explain\b|如何|怎么做|怎样|为什么)', re.I)
_OUTPUT_NAME = _QUOTES + '(' + _FILENAME + ')' + _QUOTES
_WORKSPACE = r'(?:工作区(?:中|内|里)?|(?:the |your |my )?workspace\b)'
_WRITE = r'(?:保存(?:为)?|写入|导出(?:为)?|(?:save|write|export)\s+(?:(?:the )?(?:results?|output|report|file)\s+as\s+)?)'
_WORKSPACE_SAVES = (
    re.compile(r'(?:在|(?:in|into)\s+)' + _WORKSPACE + r'\s*[,，]?\s*' + _WRITE + r'\s*' + _OUTPUT_NAME, re.I),
    re.compile(_WRITE + r'\s*' + _OUTPUT_NAME + r'\s*(?:到|至|(?:in|to|into)\s+)' + _WORKSPACE, re.I),
    re.compile(r'\b(?:save|write|export)\s+[^.\r\n]{1,80}?\s+(?:in|as|to)\s+' +
               _OUTPUT_NAME + r'\s+(?:in|into|to)\s+' + _WORKSPACE, re.I),
)


def workspace_lookup(task):
    """Detect requests for facts in local files, even when only a short answer is wanted."""
    text = task.partition('\n\n')[0].strip()[:1200]
    text, _ = workspace_outputs(text)
    if re.search(r"(?i)^(?:explain|describe|translate|simulate|how (?:to|would|do|can)|"
                 r"教程|解释|翻译|模拟|假设|示例)|\b(?:do not|don't|without|instead of|tutorial|example)\s+"
                 r"(?:\w+\s+)?(?:read|access|look|use|using|check|open|inspect|search|call)\w*"
                 r"|(?:不要|别|无需|不用|不必|禁止|不需要)(?:再|去|实际)?(?:查|看|读|打|用|使用|访问|检索|调|搜)|如何|怎么做|怎样", text):
        return False
    text = re.split(r'(?i)(?:在|到|至)工作区[里内中]?\s*(?:保存|新建|创建|写|导出|生成|制作|编写|修改|修复)|'
                    r'\b(?:and|then)\s+(?:save|create|export|write)\b', text, maxsplit=1)[0]
    scope = r'(?:工作区|工作目录|项目目录|当前目录)|\b(?:workspace|project directory|working directory)\b'
    if not re.search(scope, text, re.I):
        return False
    # Match the source of the requested information, never a save destination alone.
    source = r'(?:工作区|工作目录|项目目录|当前目录)'
    lookup = r'(?:查出|查询|查一下|找出|找一下|确认|核实|核对|提取|对比|比对|汇总|统计|检索|读出|读取|查看|看看|告诉我|检查|总结)'
    return bool(re.match(
        r'^(?:请|帮我|麻烦|你|能否|可以|直接|\s)*(?:(?:从|根据|基于|在|查阅|读|阅读|查看|读取|检查|核对|对比|检索|搜索|总结|看看)\s*(?:我的|当前|本)?'
        + source + r'.{0,240}(?:' + lookup + r'|文件|文档|资料|报告|记录|日志|数据|表格|内容|清单|[.]\w{1,8})'
        r'|' + lookup + r'.{0,48}?' + source + r'(?:里|中|内|的|\s|/))'
        r'|^(?:(?:please|can you|could you|would you)\s+)*(?:read|check|inspect|compare|search|consult|extract|'
        r'look up|find out|summarize|verify|using|from|based on)\b.{0,130}?\b(?:workspace|project directory|working directory)\b',
        text, re.I))


def workspace_outputs(task):
    """Separate explicit workspace destinations from the steps requiring GUI input."""
    if EXPLANATION.search(task):
        return task, []
    names = []
    for pattern in _WORKSPACE_SAVES:
        names.extend(match[1] for match in pattern.finditer(task))
        task = pattern.sub(' ', task)
    return task, list(dict.fromkeys(names))


def output_versions(task, tools):
    """Track only explicitly requested destinations. Do not read unrelated files."""
    versions = {}
    for name in workspace_outputs(task)[1]:
        try:
            metadata = tools.path(name).stat()
            if stat.S_ISREG(metadata.st_mode):
                versions[name] = [metadata.st_dev, metadata.st_ino, metadata.st_mtime_ns, metadata.st_size]
        except (OSError, ValueError, AttributeError):
            continue
    return versions


def version_conflict(task, data):
    """Detect mixed revisions in a requested latest-only export. Never rewrite user data."""
    request = task.partition('\n\n')[0][:2000]
    if not re.search(r'(?i)(?:最高|最新|最大|最后)(?:的)?(?:修订|版本)|'
                     r'\b(?:highest|latest|newest|max(?:imum)?)\s+(?:rev(?:ision)?|version)\b',request):
        return None
    if not re.search(r'(?i)(?:每[个项条份]|只(?:取|保留|统计|包含|计入)|为准)|\b(?:each|per|only)\b',request):
        return None
    if re.search(r'(?i)历史版本|版本历史|所有版本|全部修订|\b(?:history|all revisions|all versions)\b',request):
        return None
    groups = [data] if isinstance(data,list) else (
        [v for v in data.values() if isinstance(v,list)] if isinstance(data,dict) else [])
    if len(groups)!=1:
        return None
    rows=groups[0]
    if len(rows)<2 or not all(isinstance(r,dict) and r.keys()==rows[0].keys() for r in rows):
        return None
    versions=[k for k in rows[0] if re.fullmatch(r'(?i)rev(?:ision)?|version|版本号?|修订号?',k)]
    if len(versions)!=1:
        return None
    version=versions[0]
    keys=[k for k in rows[0] if k!=version and re.search(r'(?i)(?:^|[_ -])(?:id|key|code)$|编号$|标识符?$',k)]
    if not keys:
        # A unique textual identity column must look like an identifier, not a category or a name.
        keys=[k for k in rows[0] if k!=version and all(isinstance(r[k],str) and
              re.fullmatch(r'(?=.*\d)[\w./-]{2,128}', r[k]) for r in rows)]
    if len(keys)!=1:
        return None
    seen={}
    for i,row in enumerate(rows,1):
        key, rev=row[keys[0]],row[version]
        if (not isinstance(key,(str,int,Decimal)) or isinstance(key,bool) or
                not isinstance(rev,(str,int,Decimal)) or isinstance(rev,bool)):
            continue
        if key in seen and seen[key][1]!=rev:
            return (f'Rows {seen[key][0]} and {i} have different versions of the same identifier. '
                    'Recheck the latest version for each identifier against the source, apply the requested '
                    'filters to that version, and recalculate totals from the retained rows.')
        seen[key]=(i,rev)


def _reported_total_error(name, tools, answer, task=''):
    """Compare an unambiguous numeric total in a JSON output and a written answer."""
    if not name.lower().endswith('.json') or not answer or not hasattr(tools,'_read'):
        return None
    from .protocol import _unique
    try:
        _,text=tools._read(tools.path(name))
        data=json.loads(text,parse_int=Decimal,parse_float=Decimal,object_pairs_hook=_unique)
    except (ValueError,OSError,RecursionError,ArithmeticError):
        return f'Check {name}. The saved file could not be read as valid JSON with unique keys.'
    conflict=version_conflict(task,data)
    if conflict:
        return conflict + ' Read the saved file and correct it before reporting completion.'
    if not isinstance(data,dict):
        return None
    totals=[(key,v) for key,v in data.items() if isinstance(v,Decimal) and
            re.fullmatch(r'(?i)(?:grand[_ -]?)?total(?:[_ -]\w+|(?-i:[A-Z])\w*)?|\w+[_ -]total|合计|总计|总数',key)]
    if len(totals)!=1:
        return None
    key,actual=totals[0]
    plain=re.sub(r'[*~\x60]','',answer)
    mark=r'(?:合计|总计|总数|总量|总额)(?:[\u3400-\u9fff]{0,6})?|\b(?:grand\s+)?total\b(?:\s+(?:amount|quantity|units|value|cost|is|of|was|equals)){0,3}|\b'+re.escape(key)+r'\b'
    values=re.findall(r'(?i)(?:'+mark+r')\s*(?:[:：=]\s*)?([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\d%％]|[.,]\d|[eE][+-]?\d)',plain)
    claims={Decimal(n.replace(',','')) for n in values}
    if len(claims)==1 and actual not in claims:
        return (f'The saved total in {name} ({actual}) differs from your reported total ({next(iter(claims))}). '
                'Verify the included rows against the original evidence and the user criteria. '
                'If the file is wrong, read_file then replace_text and verify the corrected file. '
                'Do not simply copy either number. Report the verified total explicitly.')


def workspace_delivery(task, tools, baseline=None, answer=''):
    missing = []
    current = output_versions(task, tools)
    for name in workspace_outputs(task)[1]:
        if name not in current:
            missing.append(f'Save the requested file {name} in the workspace and verify it exists.')
        elif baseline and baseline.get(name) == current[name]:
            missing.append(f'{name} predates this task and has not changed. No new delivery is confirmed. '
                           'Respect existing files and report the conflict if replacement is not authorized.')
        elif not current[name][-1] and not re.search(r'\b(?:empty|blank|zero.byte)\b|空文件|留空|空白',task,re.I):
            missing.append(f'The requested output {name} is empty. Verify its contents before reporting success.')
        elif current[name][-1]:
            error=_reported_total_error(name,tools,answer,task)
            if error:missing.append(error)
    return missing


def workbook_name(task):
    if not re.search(r'\b(?:attach|deliver|export)\b|附件|交付|导出', task, re.I):
        return None
    names = set(re.findall(r'(?<![\w-])([\w.-]+\.xlsx)\b', task, re.I))
    return names.pop() if len(names) == 1 else None


def workbook_targets(task):
    # Extract an explicit destination, excluding source ranges in formulas.
    return list(re.finditer(
        r'(?i)(?:\b(?:sheet|worksheet)\s+(?:named|called)\s+|工作表(?:名为)?\s*)'
        r'[\"\x27`“]?([\w-]+)[\"\x27`”]?\s*[,，:：]\s*(?:cell\s+)?'
        r'([A-Z]{1,3})([1-9]\d{0,6})\b([^.!?。！？]*)',task))


def verify_workbook_spec(task, name, spec):
    """Catch misplaced cells before publishing an incorrect attachment."""
    if name.casefold() != (workbook_name(task) or '').casefold():
        return
    targets = workbook_targets(task)
    if not targets:
        return
    sheets = {}
    for sheet in spec.get('sheets') or []:
        if not isinstance(sheet,dict) or not isinstance(sheet.get('rows'),list):
            raise ValueError('Provide a name and rows array for each sheet.')
        if any(not isinstance(row,list) for row in sheet['rows']):
            raise ValueError('Use one array per row, with null for empty cells.')
        sheets[str(sheet.get('name','Sheet')).casefold()]=sheet['rows']
    errors = _cell_errors(targets,sheets)
    if errors:
        raise ValueError('No workbook published. '+errors[0]+
                         ' In create_document, rows[0] is row 1, column A is the first item. '
                         'Use [] for blank rows and null for blank cells. Correct the spec and retry.')


def workbook_delivery(task, tools):
    name = workbook_name(task)
    if not name:
        return []
    files = [a for a in getattr(tools,'artifacts',[]) if a.get('display_name','').casefold()==name.casefold()]
    if len(files) != 1:
        return [f'Deliver one current attachment named {name}. The result currently contains {len(files)}.']
    destinations = workbook_targets(task)
    if not destinations:
        return []
    path = '@artifact/'+files[0]['name']
    try:
        sheets = {s['name'].casefold():s['rows'] for s in tools.inspect_document(path)['sheets']}
    except (OSError, ValueError, KeyError, TimeoutError) as exc:
        return ['Could not verify the delivered workbook: '+str(exc)]
    return [error+f' Use edit_document on {path}, with the same output name {name} and the set_cells '
            'operation. The edited artifact is already attached; verify it directly.'
            for error in _cell_errors(destinations,sheets)]


def _cell_errors(destinations,sheets):
    missing = []
    for item in destinations:
        sheet, letters, row, requirement = item.groups()
        col=0
        for char in letters.upper():
            col=26*col+ord(char)-64
        rows=sheets.get(sheet.casefold(),[])
        values=rows[int(row)-1] if int(row)<=len(rows) else []
        value=values[col-1] if col<=len(values) else None
        wants_formula=bool(re.search(r'\bformula\b|公式',requirement,re.I))
        expects_blank=bool(re.search(r'\b(?:blank|empty)\b|留空',requirement,re.I))
        if expects_blank:
            valid=value is None
        elif wants_formula:
            match=re.search(r'\b(SUM|AVERAGE|COUNT|MIN|MAX)\s+formula\b',requirement,re.I)
            valid=isinstance(value,str) and value.startswith('=') and (
                not match or re.search(r'\b'+match[1]+r'\s*\(',value,re.I))
        else:
            valid=value is not None
        if not valid:
            target = letters.upper()+row
            expected = 'a formula' if wants_formula else ('a blank' if expects_blank else 'a value')
            missing.append(f'Expected {expected} in sheet {sheet}, cell {target} (row {row}, column {col}). '
                           f'Current value: {str(value)[:80]!r}.')
    return missing
