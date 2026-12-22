"""Minimum completion evidence for actions and checks the user requested."""
import hashlib
import json
import os
import posixpath
import re
import shutil
from decimal import Decimal

from .deliverables import EXPLANATION, workspace_outputs, workspace_lookup
from .desktop_goals import DesktopGoal, confirmed_save


COMMANDS = {'run_command', 'exec_command'}
EDITS = {'replace_text', 'create_file', 'create_sqlite_database', 'delete_file'}
DESKTOP_INPUT = {'desktop_type', 'desktop_press', 'desktop_click', 'desktop_drag', 'desktop_control', 'desktop_insert_json'}
DESKTOP_NAVIGATION = {'desktop_scroll', 'desktop_focus'}
BROWSER_INPUT = {'browser_fill', 'browser_press', 'browser_click', 'browser_upload',
                 'browser_scroll', 'browser_select_tab', 'browser_close_tab'}
TEST_COMMAND = re.compile(r'(?i)(?:^|\W|_)(?:tests?|unittest|pytest|verify|check|ctest)(?:\W|_|$)')

_DURATION = re.compile(r'(?<![\d.])(\d+(?:\.\d+)?)\s*(milliseconds?|ms|seconds?|secs?|s|minutes?|mins?|毫秒|秒|分钟)(?![a-z])', re.I)
_SETTING_KIND = re.compile(r'delay|time[\s_-]*out|interval|延迟|超时|间隔', re.I)
_LOOKUP = re.compile(r'search|find|filter|搜索|查找|筛选', re.I)
_REQUIRES_MODE = re.compile(
    r"""\bonly applies when\s+["“`']([\w .:-]{1,96})["”`']\s+is set to\s+["“`']?([\w-]{1,64})""", re.I)


def _setting_key(label):
    return ''.join(ch for ch in label.casefold() if ch.isalnum())


def _duration_ms(number, unit):
    unit = unit.casefold()
    scale = 1 if unit in ('ms','毫秒') or unit.startswith('millisecond') else (
        60000 if unit.startswith('min') or unit == '分钟' else 1000)
    return Decimal(number) * scale


def requested_duration_setting(task):
    request = task.partition('\n\n')[0]
    durations = list(_DURATION.finditer(request))
    kind = _SETTING_KIND.search(request)
    configure = re.search(r'\b(?:set|change|configure|adjust)\b|设置|设为|改为|调整',request,re.I)
    automatic = re.search(r'\bdelay\b.*\b(?:auto\w*|automatic|preference|setting)\b', request, re.I)
    if len(durations) != 1 or not kind or EXPLANATION.search(request) or not (configure or automatic):
        return None
    number,unit = durations[0].groups()
    return kind.group().casefold(), number, _duration_ms(number,unit)


def duration_setting_visible(setting, view):
    """Tie a value to its preference. A search query or a draft typed into an editor is insufficient."""
    kind, number, milliseconds = setting
    for row in view.get('controls', ()):
        label = row.get('label','') or row.get('group_label','')
        role = row.get('role','').casefold()
        if kind not in label.casefold() or _LOOKUP.search(label):
            continue
        if role in ('text','label','statictext') and re.search(r'[:=：]', label):
            duration = _DURATION.fullmatch(re.split(r'[:=：]', label)[-1].strip())
            if duration and _duration_ms(*duration.groups()) == milliseconds:
                return True
        if role not in ('edit','spinner','spinbutton','slider','combobox'):
            continue
        value = str(row.get('value','')).strip()
        duration = _DURATION.fullmatch(value)
        if duration and _duration_ms(*duration.groups()) == milliseconds:
            return True
        if re.fullmatch(r'\d+(?:\.\d+)?',value):
            unit = re.search(r'milliseconds?|\bms\b|seconds?|minutes?|毫秒|秒|分钟',
                             label+' '+row.get('group_label',''), re.I)
            if (_duration_ms(value,unit.group()) == milliseconds if unit else Decimal(value) == Decimal(number)):
                return True
    return False


def saved_duration_visible(setting, path, receipt):
    """A read of a settings file the agent edited also supplies a durable readback."""
    if not path or not path.casefold().endswith(('.json','.jsonc','.ini','.toml','.yaml','.yml','.conf','.cfg')):
        return False
    kind,number,milliseconds=setting
    for line in str(receipt.get('content','')).splitlines():
        match=re.fullmatch(r"""\s*["']?([\w .-]+)["']?\s*[:=]\s*["']?(\d+(?:\.\d+)?)\s*([a-zA-Z]+|毫秒|秒|分钟)?["']?[,]?\s*""",line)
        if match and kind in match[1].casefold():
            if match[3]:
                value = _DURATION.fullmatch(match[2]+match[3])
                if value and _duration_ms(*value.groups()) == milliseconds:
                    return True
            elif Decimal(match[2]) == Decimal(number):
                return True
    return False


def reports_pending_ui_change(task, answer):
    """Match an agent's account of a requested change that still needs action."""
    request = task.split('\n\n', 1)[0]
    if EXPLANATION.search(request) or not re.search(
        r'\b(?:enable|disable|turn on|turn off|set|change|save|move|install|update)\b|'
        r'启用|开启|打开|关闭|禁用|设置|修改|保存|移动|安装|更新', request, re.I
    ):
        return False
    # Both signals matter: an optional offer after success and a quoted status
    # read from a window do not, by themselves, make the requested action incomplete.
    admission = re.search(r"\bI (?:have not yet|haven['’]t yet|still haven['’]t|still need to)\b[^.!?\n]*|"
                          r"(?:我|目前|目前我)(?:还没|尚未|仍未|仍需|还需要)[^。！？\n]*", answer, re.I)
    continuation = re.search(r"\b(?:would you like me to|shall I|should I) continue\b|"
                             r"(?:是否|需要我|要我|要不要)(?:再|继续)|(?:继续吗|继续操作.{0,4}[？?])", answer, re.I)
    if not admission or not continuation or admission.start() >= continuation.start():
        return False
    def operations(text):
        stems = r'\benabl|\bdisabl|\bturn(?:ed)? on|\bturn(?:ed)? off|\bset|\bchang|\bsav|\bmov|\binstall|\bupdat|启用|开启|打开|关闭|禁用|设置|修改|保存|移动|安装|更新'
        aliases = {'turn on':'enabl', 'turned on':'enabl', '打开':'enabl', '开启':'enabl', '启用':'enabl',
                   'turn off':'disabl', 'turned off':'disabl', '关闭':'disabl', '禁用':'disabl'}
        return {aliases.get(s,s) for s in re.findall(stems, text.casefold())}
    requested = operations(request)
    unfinished = operations(admission.group())
    return bool(requested & unfinished or re.search(r'\b(?:finish|complet)|完成', admission.group(), re.I))


_ACTION_REQUEST = re.compile(
    r'\b(?:change|set|configure|adjust|enable|disable|install|uninstall|open|close|switch|'
    r'update|move|remove|delete|rename|save|export|download|upload|submit|create|edit|'
    r'click|apply|launch|run|execute|replace|insert|modify|select|turn (?:on|off))\b|'
    r'修改|更改|设为|设置为|调整|切换|开启|关闭|启用|禁用|安装|打开|删除|保存|移动|创建|新建|执行|运行|提交|导出|上传|下载|点击|替换', re.I)
_TASK_FAILURE = re.compile(
    r"(?:^|[.!?。！？\n]|[,;]\s*(?:but|however|so|therefore|as a result)\b[,:]?\s*|"
    r"[，。；](?:但(?:是)?|所以|因此|结果))\s*(?:unfortunately[,:]?\s*)?"
    r"(?:I(?: am|'m|’m| was)? (?:still )?(?:unable to|could not|couldn't|couldn’t|cannot|can't|can’t|"
    r"failed to|did not|didn't|haven't|have not)\s+(?:(?:automatically|successfully)\s+)?"
    r"(?:complete|finish|perform|carry out|do|make|access|verify|confirm|find|read|retrieve|"
    r"change|adjust|measure|detect|set|enable|disable|open|install|switch|apply|save|edit|update|submit|run|execute|"
    r"download|upload|delete|create|modify|send|export|move|locate)\b|"
    r"(?:the )?(?:requested )?(?:task|action|change|operation) (?:failed|remains incomplete|"
    r"was not (?:completed|performed|applied))\b|no changes (?:have been|were) made\b|"
    r"(?:抱歉[，,。]?\s*)?(?:我)?(?:目前|本次|仍然|暂时)?(?:还|仍|暂|并)?(?:无法|未能|尚未|没能|没有|还没)"
    r"(?:成功|自动)?(?:完成|执行|操作|修改|调整|测量|检测|更改|设置|设为|切换|读取|查看|找到|获取|保存|打开|关闭|安装|启用|禁用|确认|验证|发送|提交|创建|写入|删除|导出|下载|上传)|"
    r"(?:任务|操作|修改)(?:仍未完成|失败))", re.I)
_RECOVERY = re.compile(
    r"\b(?:then|now|subsequently|later|instead|finally|after retrying,?)\s+(?:I\s+)?(?:successfully\s+)?"
    r"(?:changed|saved|exported|completed|finished|applied|enabled|disabled|installed|opened|ran|created|verified|works)\b|"
    r"(?:随后|后来|最终|现在|重试后)(?:我)?(?:已|成功)(?:经|成功)?(?:完成|切换|修改|保存|导出|执行|验证|打开)", re.I)
_SUCCESS_CLAIM = re.compile(
    r"^\s*(?:done|completed|finished|success(?:ful)?|(?:the )?(?:requested )?(?:action|task) (?:is )?complete)\b|"
    r"^\s*(?:I(?:'ve| have)?|we(?:'ve| have)?) (?:successfully )?"
    r"(?:changed|set|enabled|disabled|updated|applied|saved|installed|submitted|opened|switched|moved|created|executed|completed)\b|"
    r"^\s*(?:我|任务|操作)?已(?:经)?(?:成功)?(?:完成|切换|修改|打开|提交|保存|执行|设置|创建|安装)", re.I)


def reported_failure(task, answer):
    """Read the agent's own final disposition, not quoted page data or prior attempts."""
    if not answer or EXPLANATION.search(task) or _LITERAL_REQUEST.search(task):
        return False
    prose = re.sub(r'~~~.*?~~~|\x60\x60\x60.*?\x60\x60\x60|(?m:^[ \t]*>[^\n]*)', '', answer, flags=re.S)
    prose = prose.replace('**', '').strip()
    failures = list(_TASK_FAILURE.finditer(prose))
    return bool(failures and not _RECOVERY.search(prose, failures[-1].end()))


_LITERAL_REQUEST = re.compile(r'^\s*(?:say|echo|translate|repeat verbatim|reply with|return exactly)\b|^\s*(?:翻译|复述|原样输出)',re.I)


def needs_action_evidence(task, answer):
    if not answer or EXPLANATION.search(task) or _LITERAL_REQUEST.search(task):
        return False
    request = task.partition('\n\n')[0]
    action = _ACTION_REQUEST.search(request)
    if action and re.search(r'\b(?:window|desktop|application|browser)\b|窗口|桌面|浏览器', task, re.I):
        return True
    return bool(_SUCCESS_CLAIM.search(answer.replace('**','')) and
                (action or re.search(r"\b(?:task|action|operation|requested)\b|任务|操作",answer,re.I)))


def derived_fields(task):
    """Named measures in a requested deliverable often leave the aggregation unit implicit."""
    if not re.search(r'(?i)\b(?:create|build|compute|calculate|implement|derive|generate)\b|创建|建立|建库|建表|计算|生成|实现', task):
        return ()
    candidates = re.findall(r"""[`'“"]([\w][\w -]{0,46})[`'”"]|\b([A-Za-z]\w*_\w+)\b""", task)
    fields = []
    for quoted, identifier in candidates:
        name = quoted or identifier
        words = re.sub(r'([a-z])([A-Z])', r'\1 \2', name).lower().replace('_', ' ')
        if re.search(r'\b(?:average|avg|mean|median|ratio|rate|percent|percentage|score)\b|均值|平均|占比|比率|评分', words):
            if name not in fields:
                fields.append(name)
    for match in re.finditer(r'(?i)\baverage sales\b|平均销量|平均销售额', task):
        if not any(name.casefold().replace('_',' ')==match[0].casefold() for name in fields):
            fields.append(match[0])
    return tuple(fields)


def metric_note_key(field):
    return 'assumption.' + re.sub(r'[^\w.-]', '_', field)[:48]


def reporting_calendar_choice(field, answer):
    if re.sub(r'[ _-]','',field.casefold()) not in ('averagesales','avgsales','平均销量','平均销售额'):
        return False
    return bool(re.fullmatch(r'\s*(?:(?:option\s+|选项?\s*)?a|(?:per |by )?calendar day|daily|按(?:自然日|天)(?:算|计算)?|日均)[.。]?\s*',answer,re.I) or
                (re.search(r'per calendar day|每天|自然日|按天',answer,re.I) and
                 re.search(r'full reporting period|entire reporting period|整个统计期|全部统计期|完整统计期',answer,re.I)
                 and not re.search(r'\bexcept\b|\bexcluding\b|不含|排除',answer,re.I)))


_BASIS = re.compile(
    r'\b(?:per|for each)\s+(?:(?:calendar|reporting|business|order)\s+)?(?:day|week|month|year|row|line|customer|order|visit|user|transaction|session)\b'
    r'|\b(?:daily|weekly|monthly|yearly|divided by|ratio of)\b|\b(?:avg|sum|count|median)\s*\('
    r'|÷|\w\s+/\s+\w|(?:按|每)(?:个|一|笔|条)?(?:自然日|订单明细|订单行|订单|记录|用户|天|日|周|月)|日均|除以', re.I)


def measure_question(field, task):
    """Only an unambiguous definition near this measure resolves its basis."""
    is_sales = re.sub(r'[ _-]', '', field.casefold()) in ('averagesales', 'avgsales', '平均销量', '平均销售额')
    clauses=re.split(r'[.;!?。；！？\n]', task)
    for i,clause in enumerate(clauses):
        if field.casefold() not in clause.casefold():
            continue
        if len(derived_fields('Create '+clause)) > 1:
            parts=re.split(r'[,，;；]', clause)
            clause=' '.join(part for part in parts if field.casefold() in part.casefold())
        value=clause.replace('_',' ')
        if i+1<len(clauses) and len(derived_fields(task))==1 and re.match(
                r'\s*(?:use |calculate (?:it|this) |its (?:unit|denominator)|按|以|口径|分母)', clauses[i+1], re.I):
            value+=' '+clauses[i+1]
        if _BASIS.search(value) and not re.search(r'\bor\b|\bversus\b|还是|或者|或按',value,re.I):
            return None
    chinese = bool(re.search(r'[\u3400-\u9fff]', task))
    if is_sales:
        if chinese:
            return f'{field} 按哪种口径计算？A. 每个商品的总销量除以统计期的自然天数（含零销量日）；B. 总销量除以该商品的订单明细行数。也可以指定其他定义。'
        return (f'How should I calculate {field}? A. Units sold per product per calendar day in the reporting period, '
                'including zero-sale days. B. Units sold per order line for that product. You can also specify another definition.')
    return (f'{field} 应该基于哪些记录，按什么单位或分母计算？' if chinese else
            f'Which records, unit and denominator should I use to calculate {field}?')


def explain_measures(fields, notes, answer, task):
    """Make the chosen definition visible. A column header or a numeric sample is insufficient."""
    missing, additions = [], []
    plain = answer.replace('`', '').replace('*', '')
    for field in fields:
        definition = (notes.get(metric_note_key(field)) or '').strip()
        clauses = re.finditer(re.escape(field) + r'[ \t]*(?:[:=：]|[—–]|\bis\b|\bmeans\b|\buses\b|\bwas calculated\b|表示|按|为|定义为)[ \t]*([^\n|]+)', plain, re.I)
        described = any(re.search(r'(?i)\b(?:per|sum|count|mean|average|divided|weighted|total|median|unit|price|quantity|fraction|ratio|over)\b|每|除以|平均|合计|总数|加权|按', m[1]) for m in clauses)
        if described or (definition and definition.casefold() in plain.casefold()):
            continue
        if definition:
            additions.append(field + ' — ' + definition)
        else:
            missing.append(field)
    if additions:
        title = '计算口径' if re.search(r'[\u3400-\u9fff]', answer or task) else 'Calculation basis'
        answer = answer.rstrip() + '\n\n' + title + '\n\n' + '\n'.join('- ' + line for line in additions)
    return answer, missing


def listing_scope(arguments, task):
    """Directory operations whose outcome a subsequent complete listing can verify."""
    argv = arguments.get('argv', [])
    if not argv or arguments.get('cwd', '.') != '.':
        return None
    program, args = argv[0], argv[1:]
    if program not in ('ls', 'find', 'mkdir') or re.search(r'\b(?:run|execute|use)\s+(?:the\s+)?`?'+program+r'\b', task, re.I):
        return None
    if program == 'mkdir':
        if len(args)!=1 or not re.fullmatch(r'[\w .\-/\\]+',args[0]) or args[0].startswith('-'):
            return None
        path = args[0]
    elif program == 'find':
        if not args or not re.fullmatch(r'(?: -(?:name|iname) [\w.*?-]+| -type [fd])+', ' '+' '.join(args[1:])):
            return None
        path = args[0]
    else:
        if any(a.startswith('-') and not re.fullmatch('-[alh1]+', a) for a in args):
            return None
        paths = [a for a in args if not a.startswith('-')]
        if len(paths)>1:
            return None
        path = paths[0] if paths else '.'
    path = posixpath.normpath(path.replace('\\','/'))
    if posixpath.isabs(path):
        # An invented absolute prefix can be corrected when the task named the
        # workspace folder itself. Never let a basename stand in for an explicit path.
        base = posixpath.basename(path)
        if program=='mkdir' or not base or path.casefold() in task.casefold() or not re.search(r'(?<![/\\\w])'+re.escape(base)+r'(?![/\\\w])',task,re.I):
            return None
        path = base
    return program, path


def command_key(name, arguments):
    invocation = {k:v for k,v in arguments.items() if k!='retry_of'}
    argv = invocation.get('argv') or []
    # Only normalize optional quotes around two literal, whitespace-free copy
    # operands. Shell operators, substitutions, options and globs keep their
    # original identities. This does not rewrite or execute the command.
    if name=='exec_command' and len(argv)==3 and argv[0].lower() in ('cmd','cmd.exe') and argv[1].lower()=='/c':
        path = r'(?:[\w.-]+[\\/])*[\w.-]+[\\/]?'
        operand = r'(?:"('+path+r')"|('+path+r'))'
        match = re.fullmatch(r'copy '+operand+' '+operand,argv[2],re.I)
        if match:
            src1,src2,dst1,dst2 = match.groups()
            invocation['argv'] = argv[:2]+['copy '+(src1 or src2)+' '+(dst1 or dst2)]
    return 'command:' + json.dumps([name, invocation], sort_keys=True)


def windows_python_stub(arguments, receipt, task):
    argv=arguments.get('argv', [])
    if (os.name!='nt' or len(argv)<2 or argv[0].lower()!='python3' or not argv[1].lower().endswith('.py')
            or receipt.get('exit_code')!=9009 or receipt.get('output_bytes')!=0
            or is_test_invocation(arguments) or re.search(r'\bpython3\b',task,re.I)):
        return False
    local=os.environ.get('LOCALAPPDATA')
    executable=shutil.which(argv[0])
    return bool(local and executable and os.path.normcase(executable)==os.path.normcase(
        os.path.join(local,'Microsoft','WindowsApps','python3.exe')))


def is_test_invocation(arguments):
    if arguments.get('name'):
        return bool(TEST_COMMAND.search(arguments['name']))
    argv = arguments.get('argv') or []
    if not argv:
        return False

    def basename(word):
        return re.split(r'[/\\]', word)[-1].lower()

    program = re.sub(r'\.(exe|cmd|bat)$', '', basename(argv[0]))
    if re.fullmatch(r'python(?:w|[\d.]*)|py', program):
        args = list(argv[1:])
        while args and re.fullmatch(r'-[BIEsu]+|-\d(?:\.\d+)?', args[0]):
            args.pop(0)
        if args[:1] == ['-m']:
            return len(args) > 1 and args[1] in ('pytest', 'unittest', 'tox', 'nose2')
        return bool(args and args[0].lower().endswith('.py') and TEST_COMMAND.search(basename(args[0])))
    if program in ('go', 'cargo', 'dotnet', 'npm', 'yarn', 'pnpm', 'make', 'gradle', 'gradlew', 'mvn'):
        args = argv[1:]
        if args[:1] == ['run'] and program in ('npm', 'pnpm', 'yarn'):
            args = args[1:]
        return bool(args and TEST_COMMAND.search(args[0]))
    if program == 'node':
        return '--test' in argv[1:2] or bool(len(argv)>1 and TEST_COMMAND.search(basename(argv[1])) and not argv[1].startswith('-'))
    return program in ('tox', 'nose2', 'jest', 'vitest') or bool(TEST_COMMAND.search(program))


def python_body_digest(code):
    return hashlib.sha256(code.replace('\r\n','\n').rstrip('\r\n').encode('utf-8')).hexdigest()


def repaired_inline_digest(argv, receipt):
    if (len(argv)!=3 or argv[1]!='-c' or not re.fullmatch(r'(?i)(?:python|python3)(?:\.exe)?',os.path.basename(argv[0]))
            or 'SyntaxError:' not in receipt.get('output','')):
        return None
    lines=argv[2].rstrip().splitlines()
    if not lines or lines[-1].strip() not in ('"',"'"):
        return None
    body='\n'.join(lines[:-1])
    try:
        compile(body,'<string>','exec')
    except (SyntaxError,ValueError,RecursionError):
        return None
    return python_body_digest(body)


def requirements(task):
    """Recognize explicitly requested operations, without classifying explanations as actions."""
    if EXPLANATION.search(task):
        return set()
    expected = set()
    if workspace_lookup(task):
        expected.add('workspace_read')
    if re.search(r'(?i)\b(?:browser|web(?: ?page|site)|form)\b|https?://|浏览器|网页|网页表单', task):
        if re.search(r'(?i)\bdownload\b|下载', task):
            expected.add('download')
        if re.search(r'(?i)\b(?:fill|enter|type)\b[^.!?]*(?:form|field)|填写|填入', task):
            expected.add('browser_fill')
        if re.search(r'(?i)\bsubmit\b|提交', task):
            expected.add('browser_submit')
        if re.search(r'(?i)\b(?:click|upload|scroll|switch tabs?)\b|点击|上传|滚动|切换标签', task):
            expected.add('browser_input')
    if re.search(r'(?i)\b(?:desktop|windows?)\b|桌面|窗口', task):
        desktop_task, _ = workspace_outputs(task)
        request = desktop_task.split('\n\n', 1)[0]
        document_edit = (re.search(r'\b(?:change|rename|edit|modify|format|replace|insert|delete|add|fill|populate|pad)\b',request,re.I)
                         and re.search(r'\b(?:document|text|font|paragraph|spreadsheet|(?:work)?sheet\d*|cell|column|slide)s?\b',request,re.I))
        if (re.search(r'(?i)\bsave\s+(?:the|this|a|my)\s+(?:note|document|file|changes)\b|保存(?:便签|文档|文件|修改)', desktop_task)
                or document_edit and re.search(r'\bsave\s+(?:the\s+)?(?:document\s+)?edits\b',desktop_task,re.I)):
            expected.add('desktop_save')
        if re.search(r'(?i)\b(?:enter|type|click|save|update|press)\b|输入|填入|填写|点击|保存|更新', desktop_task):
            expected.add('desktop_input')
        if re.search(r'(?i)\b(?:scroll|focus)\b|滚动|聚焦', task):
            expected.add('desktop_navigation')
        if re.search(r'(?i)\b(?:read|inspect|check|capture|screenshot|compare|reconcile)\b|读|截图|查|看|核对|比对', desktop_task):
            expected.add('desktop_observe')
    if re.search(
            r'(?i)\b(?:fix|implement|edit|update|modify|add)\b[^.!?\n]*'
            r'(?:\b(?:python|source|repo(?:sitory)?|package|cli|function|file)\b|'
            r'\b(?:the|this|existing|source)\s+code\b|\.(?:py|js|ts|go|rs|cpp)\b)|'
            r'(?:修复|实现|修改|编写|添加)[^。！？\n]*(?:代码|脚本|源码|项目)', task):
        expected.add('edit')
    if re.search(r'(?i)\b(?:run|re-run|rerun|execute)\b[^.!?\n]{0,100}(?:\btests?\b|\bpytest\b|\bunittest\b|\bverify[_-])|'
                 r'(?:运行|执行|重跑|跑)(?:[\w ]{0,12})测试|测试通过|跑绿', task):
        expected.add('test')
    return expected


LABELS = {
    'workspace_read': 'Read the relevant workspace files or search their contents before answering. A directory listing alone cannot establish their contents. If access is blocked, report that instead of guessing.',
    'download': 'Download the requested file through the browser and check its attachment receipt.',
    'browser_fill': 'Fill the requested fields in the browser and check the tool receipt.',
    'browser_submit': 'Check the form submission receipt. Inspect the page before retrying any submission.',
    'browser_input': 'Complete the requested browser action and check the resulting page.',
    'desktop_input': 'Complete the requested desktop action and verify the resulting window.',
    'desktop_save': 'Activate Save in the target window. Check the resulting view for any pending dialog, then report what the application confirmed.',
    'desktop_navigation': 'Complete the requested window navigation.',
    'desktop_observe': 'Inspect the target window before reporting its contents.',
    'edit': 'Apply the requested file change in the workspace.',
    'test': 'Run the requested tests successfully after the last file change.',
}


class Completion:
    def __init__(self, task, previous=None, mcp_matches=(), history=()):
        previous = previous or {}
        self.expected = requirements(task)
        self.has_receipt = previous.get('service_task') == task and bool(previous.get('has_receipt'))
        self.actions = set(previous.get('actions', ()))
        if previous.get('service_task') != task:
            self.actions.discard('workspace_read')
        self.unresolved = dict(previous.get('unresolved', {}))
        self.tests_passed = bool(previous.get('tests_passed'))
        self.verifying_terminals = dict(previous.get('verifying_terminals', {}))
        self.failed_exec = dict(previous.get('failed_exec', {}))
        self.listing_probes = dict(previous.get('listing_probes', {}))
        self.listings = dict(previous.get('listings', {}))
        for key in tuple(self.unresolved):
            if not key.startswith('command:["exec_command",'):
                continue
            name,args=json.loads(key[len('command:'):])
            normalized=command_key(name,args)
            if normalized!=key:
                self.unresolved[normalized]=self.unresolved.pop(key)
                for failure in self.failed_exec.values():
                    if failure['key']==key:
                        failure['key']=normalized
            scope=listing_scope(args,task)
            if scope and 'listing_probes' not in previous:
                self.listing_probes[normalized]=scope
        self.mcp_matches = set(mcp_matches)
        self.service_calls = {tuple(pair) for pair in previous.get('service_calls', ())
                              if previous.get('service_task') == task}
        self.service_blocked = {tuple(pair) for pair in previous.get('service_blocked', ())
                                if previous.get('service_task') == task}
        self.task = task
        self.desktop_goal = DesktopGoal(task,previous.get('desktop_goal') if previous.get('service_task')==task else None)
        self.duration_setting = requested_duration_setting(task)
        self.duration_verified = bool(previous.get('service_task') == task and previous.get('duration_verified'))
        self.duration_paths = set(previous.get('duration_paths', ())) if previous.get('service_task') == task else set()
        self.duration_modes = dict(previous.get('duration_modes', {})) if previous.get('service_task') == task else {}
        self.automatic_timing = bool(self.duration_setting and re.search(
            r'\bauto\w*|自动', task.partition('\n\n')[0], re.I))
        self.preference_names = previous.get('preference_names', {}) if previous.get('service_task') == task else {}
        self.preference_view = None
        self.saved_preference_view = previous.get('saved_preference_view') if previous.get('service_task') == task else None
        self.saved_interval = previous.get('saved_interval') if previous.get('service_task') == task else None
        self.ledger = dict(previous.get('ledger', {})) if previous.get('service_task') == task else {}
        self.transcript = None
        self.screen_codes = set()
        self.code_requested = bool(re.search(r'confirmation (?:code|id)|receipt code|确认码|验证码',task,re.I))

    def checkpoint(self):
        return dict(actions=sorted(self.actions), unresolved=self.unresolved, tests_passed=self.tests_passed,
                    has_receipt=self.has_receipt, desktop_goal=dict(self.desktop_goal.state),
                    verifying_terminals=self.verifying_terminals,
                    failed_exec=self.failed_exec, listing_probes=self.listing_probes, listings=self.listings,
                    service_task=self.task, duration_verified=self.duration_verified, duration_paths=sorted(self.duration_paths),
                    duration_modes=self.duration_modes, saved_preference_view=self.saved_preference_view,
                    preference_names=self.preference_names, saved_interval=self.saved_interval,
                    ledger=self.ledger, service_calls=sorted(self.service_calls),
                    service_blocked=sorted(self.service_blocked))

    def correction_error(self, name, arguments):
        warning = self.desktop_goal.before(name, arguments)
        if warning:
            return warning
        if name == 'desktop_type' and self.automatic_timing:
            text = arguments.get('text')
            if isinstance(text, str) and re.match(r'^\s*[{"]', text):
                fragment = text.strip().rstrip(',').strip()
                try:
                    obj = json.loads(fragment if fragment.startswith('{') else '{' + fragment + '}')
                except ValueError:
                    obj = None
                if (isinstance(obj, dict) and any(isinstance(k, str) and '.' in k and
                        re.search(r'auto|delay|interval|time.?out|period', k, re.I) for k in obj)):
                    return ('These are configuration properties. Use desktop_insert_json with the complete assignments '
                            + json.dumps(obj, ensure_ascii=False) +
                            ', save=true, and the name of the application’s actual user configuration document. '
                            'If needed, pass the app’s displayed command for opening the editable JSON preferences in open_command. '
                            'The tool checks the opened tab, preserves unrelated properties, and verifies the saved values. '
                            'An unnamed editor cannot confirm a preference change.')
        if name == 'desktop_insert_json' and self.automatic_timing:
            from .desktop_json import object_value
            try:
                obj = object_value(arguments.get('assignments', ''))
            except (ValueError, TypeError):
                return None  # The tool reports its normal parameter error.
            if self.preference_view and self.preference_view[0] == arguments.get('observation'):
                unknown = self._unrecognized_intervals(obj, self.preference_view[1])
                if unknown:
                    return ('The application has not identified this timing preference: ' + ', '.join(unknown) +
                            '. Open its graphical Settings view, search for the action in ordinary words, '
                            'and inspect the displayed preference and its enabled mode before editing the configuration.')
        if name != 'exec_command' or 'retry_of' not in arguments:
            return None
        previous = self.failed_exec.get(arguments['retry_of'])
        if (not previous or previous['key'] not in self.unresolved or
                arguments.get('argv', [])[:1] != [previous['executable']] or
                arguments.get('cwd', '.') != previous['cwd']):
            return 'retry_of must identify an outstanding ad hoc failure for the same executable and working directory'
        return None

    def _unrecognized_intervals(self, obj, window):
        if not self.automatic_timing:
            return []
        names = self.preference_names.get(window, ())
        task = self.task.partition('\n\n')[0]
        unknown = []
        for key, value in obj.items():
            if not isinstance(key, str) or '.' not in key or type(value) not in (int, float, str):
                continue
            suffix = re.search(r'[._-]?(delay|interval|timeout|period)$', key, re.I)
            if suffix and key not in names and key[:suffix.start()] not in names and not re.search(
                    r'(?<![\w.])'+re.escape(key)+r'(?![\w.])', task):
                unknown.append(key)
        return unknown

    def _observe_duration_mode(self, view, receipt):
        window = view.get('window')
        request = self.task.partition('\n\n')[0]
        if not window or re.search(r'without (?:enabling|turning on)|(?:keep|leave) [^.!?]{0,45}(?:off|disabled)\b|不要(?:启用|开启)|保持关闭',
                                   request, re.I):
            return
        rows = view.get('controls', ())
        for row in rows:
            if not duration_setting_visible(self.duration_setting, {'controls':[row]}):
                continue
            rule = _REQUIRES_MODE.search(row.get('group_label','')) or _REQUIRES_MODE.search(row.get('label',''))
            if rule:
                existing = self.duration_modes.get(window, {})
                if (existing.get('preference'), existing.get('required')) != rule.groups():
                    self.duration_modes[window] = dict(preference=rule[1], required=rule[2], observed=None)
                break
        mode = self.duration_modes.get(window)
        if not mode:
            return
        key = _setting_key(mode['preference'])
        values = {str(row['value']) for row in rows if row.get('value') is not None
                  and _setting_key(row.get('label','')) == key
                  and row.get('role','').casefold() in ('combobox','combo box','checkbox','check box','edit','entry')}
        if values:
            mode['observed'] = values.pop() if len(values) == 1 else None
        if mode['observed'] != mode['required']:
            receipt['setting_activation'] = dict(mode,
                next_action='Apply the prerequisite and requested interval in the intended user settings. '
                            'If the form only displays an inherited default, use its editable user configuration '
                            'to store both values, preserve its other entries, then reopen and verify.')
            parents = [p for p in self.preference_names.get(window, ()) if _setting_key(p) == key]
            fields = [r for r in rows if r.get('label') in self.preference_names.get(window, ())
                      and duration_setting_visible(self.duration_setting, {'controls':[r]})
                      and re.fullmatch(r'\d+(?:\.\d+)?', str(r.get('value','')))]
            if len(parents) == 1 and len({r['label'] for r in fields}) == 1:
                field = fields[0]
                raw = str(field['value'])
                receipt['setting_activation'].update(
                    assignments={parents[0]:mode['required'], field['label']:float(raw) if '.' in raw else int(raw)},
                    suggested_tool='desktop_insert_json', save=True)

    def _verify_saved_interval(self, window, edit, view):
        from .desktop_json import object_value, same_value
        name = edit['document']
        updates = edit.get('assignments', {})
        if self._unrecognized_intervals(updates, window):
            return False
        def matches(key, value):
            return (not self._unrecognized_intervals({key:value}, window) and
                    saved_duration_visible(self.duration_setting,name,dict(content=json.dumps(key)+': '+json.dumps(value))))
        for key,value in updates.items():
            if matches(key,value):
                self.saved_interval = [window,name,key]
                return True
        # Saving the dependent mode can be a separate edit. Recheck the previously
        # verified field in the actual post-save editor contents, not in cached values.
        field = view.get('focused_control') or {}
        if (not self.saved_interval or self.saved_interval[:2] != [window,name] or not field.get('focused')
                or name.casefold() not in field.get('label','').casefold().split(', ')):
            return False
        source = field.get('editor_value') or field.get('visible_document') or field.get('selected_document')
        try:
            persisted = object_value(source)
        except (ValueError,TypeError):
            return False
        key = self.saved_interval[2]
        return (key in persisted and all(k in persisted and same_value(persisted[k],v) for k,v in updates.items())
                and matches(key,persisted[key]))

    def _read_saved_preference_view(self, name, arguments, view):
        # A fully visible editable configuration can also be read
        # back via the desktop, independently of workspace file tools.
        field = view.get('focused_control') or {}
        document = field.get('visible_document')
        source_tab = next((r.get('label','') for r in view.get('controls', ())
            if r.get('role')=='TabItem' and r.get('value')=='selected' and
            re.search(r'\.jsonc?\b',r.get('label',''),re.I)), '')
        if document and source_tab and field.get('control'):
            digest = hashlib.sha256(document.encode('utf8')).hexdigest()
            binding = [view['window'],source_tab,field['control'],digest]
            if name=='desktop_press' and str(arguments.get('key','')).casefold()=='ctrl+s':
                self.saved_preference_view = binding
            if name=='desktop_observe' and binding==self.saved_preference_view:
                try:
                    obj = json.loads(document)
                except ValueError:
                    obj = None
                if isinstance(obj,dict):
                    kind = self.duration_setting[0]
                    values = {k:v for k,v in obj.items() if kind in k.casefold() and type(v) in (int,float,str)}
                    if len(values)==1 and not self._unrecognized_intervals(values, view['window']):
                        lines = '\n'.join(json.dumps(k)+': '+json.dumps(v) for k,v in values.items())
                        self.duration_verified |= saved_duration_visible(self.duration_setting,'document.json',dict(content=lines))
                    mode = self.duration_modes.get(view['window'])
                    if mode:
                        matching = [v for k,v in obj.items() if _setting_key(k)==_setting_key(mode['preference'])]
                        if len(matching)==1:
                            mode['observed'] = matching[0]

    def record(self, name, arguments, receipt, call_id=None):
        for window in self.desktop_goal.save_proof(name,arguments,receipt):
            self.unresolved.pop('desktop_focus:'+window,None)
        self.desktop_goal.record(name,arguments,receipt)
        if (receipt.get('ok') and not receipt.get('skipped') and not receipt.get('approval_denied')
                and receipt.get('exit_code') in (None, 0)
                and name not in {'update_plan','ask_user','pin_context','remember','search_tools',
                    'mcp_list_tools','list_agents','message_agent','spawn_agent','cancel_agent',
                    'desktop_windows','desktop_focus'}):
            self.has_receipt = True
            if 'workspace_read' in self.expected and (
                    (name=='read_file' and 'content' in receipt) or
                    (name=='read_document' and 'units' in receipt) or
                    (name in ('search_files','search_documents') and (receipt.get('matches') or
                     (not receipt.get('truncated') and not receipt.get('errors') and
                      (receipt.get('files_examined') or receipt.get('scanned_files')))))):
                self.actions.add('workspace_read')
        if name == 'desktop_insert_json' and receipt.get('inspected_preferences') and not receipt.get('ok'):
            view = receipt.get('after') or {}
            snapshot = receipt.get('preference_snapshot') or view
            if (view.get('focused') and view.get('window') and view.get('observation')
                    and snapshot.get('window') == view['window'] and snapshot.get('focused')):
                observation = dict(snapshot, ok=True)
                self.record('desktop_observe', {'window':view['window']}, observation)
                self.preference_view = (view['observation'],view['window'])
                if observation.get('setting_activation'):
                    activation = observation['setting_activation']
                    receipt['setting_activation'] = activation
                    if activation.get('assignments') and arguments.get('document') and arguments.get('save') is True:
                        params = {k:arguments[k] for k in ('document','open_command','chooser_key','enable_accessibility') if k in arguments}
                        params.update(observation=view['observation'], assignments=json.dumps(activation['assignments']), save=True)
                        receipt['next_tool'] = dict(name='desktop_insert_json', arguments=params)
            return
        parent = receipt.get('inactive_preference') or {}
        if (name == 'desktop_insert_json' and self.duration_setting and parent.get('name') and receipt.get('window')
                and not re.search(r'without enabling|(?:keep|leave).{0,40}(?:off|disabled)|不要启用|保持关闭',
                                  self.task.partition('\n\n')[0], re.I)):
            key = 'inactive_mode:' + json.dumps([receipt['window'], parent['name']])
            self.unresolved[key] = ('verify that the automatic action controlled by ' + parent['name'] +
                                    ' is enabled in the requested mode')
        if name in DESKTOP_INPUT and receipt.get('ok'):
            entry=receipt.get('field_entry') or {}
            window=(receipt.get('after') or {}).get('window')
            value=entry.get('value')
            if (window and entry.get('control') and isinstance(value,str) and value.strip()
                    and value.casefold() in self.task.split('\n\n',1)[0].casefold()):
                key='field_value:'+json.dumps([window,entry['control'],value],ensure_ascii=False)
                if entry.get('state')=='value_not_retained_on_focus':
                    self.unresolved[key]='re-enter '+repr(value)+' in the focused field and check the committed value'
                elif entry.get('state')=='value_confirmed' and entry.get('keyboard_focus_confirmed'):
                    self.unresolved.pop(key,None)
        stalled_window = (receipt.get('after') or {}).get('window') if receipt.get('desktop_cycle') or receipt.get('popup_dismissed') else (
            receipt.get('target_window_id') if receipt.get('desktop_stalled') else None)
        if stalled_window:
            self.unresolved['desktop_stall:'+stalled_window] = 'choose a different desktop action and check its result'
            return
        if name=='desktop_windows' and receipt.get('ok') and len(receipt.get('windows',()))<100:
            from .observations import displayed_title
            for key in list(self.unresolved):
                if not key.startswith('desktop_focus:'):
                    continue
                wanted=displayed_title(key.partition(':')[2])
                matches=[r['window'] for r in receipt.get('windows',())
                         if r.get('window') and displayed_title(r.get('title',''))==wanted]
                if len(matches)==1:
                    self.unresolved['desktop_focus:'+matches[0]]=self.unresolved.pop(key)
        if name in EDITS:
            self.ledger.pop(arguments.get('path'),None)
            if self.duration_setting and receipt.get('ok') and arguments.get('path'):
                self.duration_paths.add(arguments['path'])
                self.duration_verified = False
        if name == 'read_file' and receipt.get('ok'):
            from .evidence import approved_record
            path = receipt.get('path','')
            if (self.duration_setting and path in self.duration_paths and
                    saved_duration_visible(self.duration_setting,path,receipt)):
                self.duration_verified = True
            fact = approved_record(self.task,receipt)
            if fact and (path in self.ledger or len(self.ledger)<8):
                self.ledger[path] = fact
                receipt['latest_approved_record'] = fact['row']
            elif not receipt.get('truncated'):
                self.ledger.pop(path,None)
        if name == 'desktop_observe' or name in DESKTOP_INPUT or name in DESKTOP_NAVIGATION:
            self.transcript = None
            self.screen_codes.clear()
            self.actions.discard('desktop_observe')
            view = receipt if name == 'desktop_observe' else (receipt.get('after') or {})
            from .observations import current_window
            target = arguments.get('window') if name == 'desktop_observe' else None
            observed_window = view.get('window')
            # A pointer-only child can never own keyboard focus. Resolve a failed
            # activation only after a different, verified input on that child.
            if (name in DESKTOP_INPUT and receipt.get('ok') and not receipt.get('unchanged_attempts')
                    and view.get('observation') and observed_window and receipt.get('input_window_id')
                    and set(receipt.get('changed_fields', ())).intersection(('controls','text','title','related'))):
                self.unresolved.pop('desktop_focus:'+receipt['input_window_id'], None)
                if view.get('parent_window') and current_window(view, observed_window):
                    self.unresolved.pop('desktop_stall:'+view['parent_window'], None)
            if (receipt.get('ok') and view.get('observation') and observed_window
                    and view.get('focused') is True and current_window(view, observed_window)):
                if self.unresolved.pop('desktop_focus:'+observed_window, None):
                    self.actions.add('desktop_navigation')
                if (name in DESKTOP_INPUT | DESKTOP_NAVIGATION and not receipt.get('unchanged_attempts')
                        and set(receipt.get('changed_fields', ())).intersection(('controls','text','title','related'))):
                    self.unresolved.pop('desktop_stall:'+observed_window, None)
            if (receipt.get('ok') and view.get('observation')
                    and current_window(view, target or view.get('window'))
                    and view.get('text_found') is not False):
                for key in tuple(self.unresolved):
                    if key.startswith('inactive_mode:'):
                        owner, setting = json.loads(key[len('inactive_mode:'):])
                        if owner == observed_window:
                            edit = receipt.get('document_edit') or {}
                            observed = [row['value'] for row in view.get('controls', ()) if
                                        row.get('label') == setting and row.get('role') in ('ComboBox','CheckBox')
                                        and 'value' in row]
                            if edit.get('editor_readback') and edit.get('save_sent') and setting in edit.get('assignments', {}):
                                observed.append(edit['assignments'][setting])
                            if observed and all(str(v).casefold() not in ('', 'off','never','disabled','false') for v in observed):
                                self.unresolved.pop(key)
                        continue
                    if not key.startswith('field_value:'):
                        continue
                    original_window, control, value = json.loads(key[len('field_value:'):])
                    if original_window == observed_window and any(
                            row.get('control')==control and not row.get('focused') and row.get('value')==value
                            for row in view.get('controls', ())):
                        self.unresolved.pop(key)
                if self.duration_setting:
                    if self.automatic_timing and observed_window:
                        self.preference_view = (view['observation'], observed_window)
                        names = self.preference_names.setdefault(observed_window, [])
                        for row in view.get('controls', ()):
                            label = row.get('label', '')
                            if (row.get('role', '').casefold() in ('combobox','edit','spinner','spinbutton','slider','checkbox','entry')
                                    and re.fullmatch(r'[\w-]+(?:\.[\w-]+)+', label) and label not in names and len(names)<128):
                                names.append(label)
                    self._observe_duration_mode(view, receipt)
                    if name in DESKTOP_INPUT:
                        self.duration_verified = False
                        self.saved_preference_view = None
                    if name != 'desktop_type' and not (name=='desktop_control' and arguments.get('action')=='set_value'):
                        self.duration_verified |= duration_setting_visible(self.duration_setting,view)
                    self._read_saved_preference_view(name, arguments, view)
                    edit=receipt.get('document_edit') or {}
                    document_matches = (edit.get('verified_display_path') and edit['verified_display_path']==arguments.get('document')) or edit.get('document') == arguments.get('document') or (
                        arguments.get('document') in ('','{}') and edit.get('name_from_active_view') and
                        edit.get('document') == edit['name_from_active_view'])
                    if (name=='desktop_insert_json' and edit.get('editor_readback') and edit.get('save_sent')
                            and edit.get('unrelated_fields_preserved') and document_matches):
                        obj=edit.get('assignments',{})
                        self.duration_verified |= self._verify_saved_interval(observed_window,edit,view)
                        mode=self.duration_modes.get(observed_window)
                        if mode:
                            for k,v in obj.items():
                                if _setting_key(k)==_setting_key(mode['preference']):mode['observed']=v
                from .evidence import transcript_line, confirmation_codes
                self.transcript = transcript_line(view)
                self.screen_codes = confirmation_codes(view)
                visible = view.get('visible_text') or {}
                if (visible.get('text') or any(block.get('text') for block in visible.get('blocks', ()))
                        or any(row.get('label') or row.get('value') for row in view.get('controls', ()))
                        or view.get('visual') or view.get('visible_regions')
                        or receipt.get('model_image_status') == 'attached'
                        or view.get('artifact') and re.search(r'screenshot|截图',self.task,re.I)):
                    self.actions.add('desktop_observe')
                    self.unresolved.pop('desktop_target_lookup',None)
        if name == 'mcp_call':
            pair = (arguments['server'], arguments['tool'])
            if receipt.get('ok') and not receipt.get('isError'):
                self.service_calls.add(pair)
                self.service_blocked.discard(pair)
            elif receipt.get('outcome_unknown') or receipt.get('error')=='User denied this operation.' or 'may have executed' in str(receipt.get('error','')):
                self.service_blocked.add(pair)
        if name == 'list_files' and receipt.get('ok') and not receipt.get('truncated') and 'entries' in receipt:
            path = posixpath.normpath(arguments.get('path','.').replace('\\','/'))
            self.listings[path] = all(e.get('kind')=='file' for e in receipt['entries'])
            for key,(program,directory) in list(self.listing_probes.items()):
                if directory==path and (program!='find' or self.listings[path]):
                    self.unresolved.pop(key, None)
                    del self.listing_probes[key]
                    self.failed_exec = {k:v for k,v in self.failed_exec.items() if v['key']!=key}
        if name in ('terminal_start', 'terminal_read', 'terminal_write', 'terminal_stop'):
            self.record_terminal(name, arguments, receipt)
            return
        if name in COMMANDS:
            if receipt.get('invalid_retry'):
                return
            kind = command_key(name, arguments)
            prior = self.failed_exec.get(arguments.get('retry_of'))
            if prior:
                kind = prior['key']
            command = arguments.get('name') or ' '.join(arguments.get('argv', ()))
            failed = receipt.get('ok') is False or receipt.get('status') != 'completed' or receipt.get('exit_code') != 0
            if failed:
                scope = listing_scope(arguments, self.task) if name=='exec_command' else None
                if scope and not receipt.get('outcome_unknown'):
                    program, path = scope
                    if program!='mkdir' and path in self.listings and (program=='ls' or self.listings[path]):
                        return
                    self.listing_probes[kind] = scope
                self.unresolved[kind] = command
                if (name=='exec_command' and call_id and arguments.get('argv') and
                        receipt.get('status')=='completed' and type(receipt.get('exit_code')) is int and
                        receipt['exit_code']!=0 and not is_test_invocation(arguments)):
                    executable = arguments['argv'][0]
                    self.failed_exec[call_id] = dict(key=kind, executable=executable,cwd=arguments.get('cwd','.'))
                    corrected=repaired_inline_digest(arguments['argv'],receipt)
                    if corrected:
                        self.failed_exec[call_id]['corrected_body']=corrected
                    if windows_python_stub(arguments,receipt,self.task):
                        self.failed_exec[call_id]['unstarted_script']=arguments['argv'][1:]
                    self.unresolved[kind] = executable + ' (' + call_id + ')'
                    receipt['retry_of'] = call_id
            else:
                self.unresolved.pop(kind, None)
                self.listing_probes.pop(kind, None)
                # The Windows Store placeholder never entered Python. A later
                # successful execution of the same script and argv in the same
                # directory supplies the missing receipt without replaying it.
                argv=arguments.get('argv', [])
                digest=receipt.get('executed_python_body_sha256')
                if digest:
                    for failure in self.failed_exec.values():
                        if (failure.get('corrected_body')==digest and failure['cwd']==arguments.get('cwd','.')
                                and argv and argv[0]==failure['executable']):
                            self.unresolved.pop(failure['key'],None)
                if name=='exec_command' and len(argv)>=2 and argv[0].casefold()=='python':
                    for ident, failure in list(self.failed_exec.items()):
                        if (failure.get('unstarted_script')==argv[1:] and
                                failure['cwd']==arguments.get('cwd','.')):
                            self.unresolved.pop(failure['key'],None)
                            del self.failed_exec[ident]
                self.failed_exec = {k:v for k,v in self.failed_exec.items() if v['key'] in self.unresolved}
                if is_test_invocation(arguments):
                    self.tests_passed = True
            return
        # A refused text placeholder for a requested attachment never wrote
        # a workspace file. Only a receipt for that exact attachment can
        # resolve the format error. Other edits and denials stay separate.
        if (name == 'create_file' and not receipt.get('ok') and receipt.get('unsupported_document_format')
                and not receipt.get('approval_denied')):
            path=arguments.get('path','')
            if (re.fullmatch(r'[\w .-]+\.(?:xlsx|docx|pptx)',path,re.I)
                    and re.search(r'\b(?:attach|attachment|downloadable)\b|附件|可下载',self.task,re.I)
                    and re.search(r'(?<![\w./\\-])'+re.escape(path)+r'(?![\w-])',self.task)):
                self.unresolved['attachment:'+path] = 'deliver '+path
                return
        if (name in ('create_document','edit_document','export_file') and receipt.get('ok')
                and not receipt.get('approval_denied') and not receipt.get('skipped')):
            item = receipt.get('artifact') or {}
            if (isinstance(item,dict) and isinstance(item.get('display_name'),str)
                    and item.get('name') and type(item.get('bytes')) is int and item['bytes']>0):
                self.unresolved.pop('attachment:'+item['display_name'],None)
        if name in EDITS:
            kind = 'edit:' + arguments.get('path', '')
        elif name in DESKTOP_INPUT:
            kind = 'desktop_input'
        elif name=='desktop_focus' and (receipt.get('target_window_id') or arguments.get('window')):
            if (not receipt.get('ok') and receipt.get('invalid_desktop_target') is True
                    and not any(receipt.get(key) for key in ('target_window_id','after','approval_denied'))
                    and 'desktop_observe' in self.expected and 'desktop_navigation' not in self.expected
                    and not self.expected.intersection({'desktop_save','desktop_input'})
                    and arguments.get('window','') not in self.task):
                # A read-only lookup with an invented ID has no real window
                # to refocus. A fresh, authorized read can resolve this error.
                self.unresolved['desktop_target_lookup']='read the window using a valid target'
                return
            # A later approved action can bring this same window to the front.
            # Use the desktop worker's target ID, which survives changes of title.
            kind = 'desktop_focus:'+(receipt.get('target_window_id') or arguments['window'])
            if receipt.get('ok'):
                self.unresolved.pop('desktop_focus',None)
        elif name in DESKTOP_NAVIGATION:
            kind = name
        elif name in BROWSER_INPUT or name in ('desktop_observe', 'desktop_windows', 'browser_navigate',
                                                'browser_new_tab', 'browser_snapshot', 'browser_download'):
            kind = name
        else:
            return
        if not receipt.get('ok'):
            self.unresolved[kind] = name
            return
        self.unresolved.pop(kind, None)
        if name in EDITS:
            self.actions.add('edit')
            self.tests_passed = False
            for check in self.verifying_terminals.values():
                check['after_last_edit'] = False
        elif name in DESKTOP_INPUT:
            self.actions.add('desktop_input')
            if (name=='desktop_type' or name=='desktop_control' and arguments.get('action')=='set_value'
                    or self.desktop_goal.columns and name=='desktop_press' and
                    arguments.get('key','').casefold() in ('ctrl+d','ctrl+v','ctrl+x','ctrl+z','backspace','delete')):
                self.actions.discard('desktop_save')
            if confirmed_save(self.desktop_goal.state,name,arguments,receipt):
                self.actions.add('desktop_save')
        elif name in DESKTOP_NAVIGATION:
            self.actions.add('desktop_navigation')
        elif name in BROWSER_INPUT:
            self.actions.add('browser_input')
            if name == 'browser_fill':
                self.actions.add('browser_fill')
        if receipt.get('form_submission'):
            self.actions.add('browser_submit')
        if any(d.get('artifact') for d in receipt.get('downloads', ())) or (name == 'browser_download' and receipt.get('artifact')):
            self.actions.add('download')
            self.unresolved.pop('browser_download', None)

    def record_terminal(self, name, arguments, receipt):
        terminal = receipt.get('terminal_id') or arguments.get('terminal_id')
        if name=='terminal_start' and terminal and receipt.get('ok'):
            command = ' '.join(arguments.get('argv', ()))
            if is_test_invocation(arguments):
                self.verifying_terminals[terminal] = dict(command=command,after_last_edit=True)
                self.tests_passed = False
        check = self.verifying_terminals.get(terminal)
        if not check or not receipt.get('ok'):
            return
        if name=='terminal_write':
            # Interactive terminal commands cannot be identified reliably from output.
            check['after_last_edit'] = False
        if receipt.get('running') is not False and name!='terminal_stop':
            return
        check = self.verifying_terminals.pop(terminal)
        key='command:terminal:'+check['command']
        if receipt.get('exit_code')==0 and check['after_last_edit']:
            self.unresolved.pop(key,None)
            self.tests_passed = True
        elif receipt.get('exit_code') not in (None,0):
            self.unresolved[key] = check['command']

    def answer_from_readback(self, answer):
        if self.code_requested and 'desktop_input' in self.actions and len(self.screen_codes)==1:
            # Only normalize a transcription of the very same visible characters.
            code = next(iter(self.screen_codes))
            answer = re.sub(r'(?<![\w-])'+r'[ \t]*'.join(map(re.escape,code))+r'(?![\w-])',
                            lambda _:code, answer)
        return answer

    def remaining(self, plan, manual_verification=False, answer=''):
        missing = self.expected - self.actions
        if self.tests_passed or manual_verification:
            missing.discard('test')
        errors = [LABELS[key] for key in sorted(missing)]
        if 'desktop_input' in self.actions:
            warning = self.desktop_goal.pending()
            if warning:
                errors.append(warning)
        request = self.task.partition('\n\n')[0]
        if reported_failure(request, answer):
            errors.append('The final answer reports unfinished work. Do not claim success. '
                          'Use a different permitted approach if possible, or report the blocker.')
        elif (not manual_verification and not self.has_receipt and not self.service_calls
              and not self.actions.difference({'desktop_navigation'})
              and needs_action_evidence(self.task, answer)):
            errors.append('No successful task operation was observed. Perform and verify the requested action '
                          'using the available tools, or explain what prevented it.')
        if self.duration_setting and 'desktop_input' in self.actions:
            for mode in self.duration_modes.values():
                if mode['observed'] != mode['required']:
                    errors.append('The interval control requires '+repr(mode['preference'])+' = '+repr(mode['required'])+
                                  '. Verify that mode in the same preference scope. Current readback: '+repr(mode['observed'])+'.')
        if self.duration_setting and 'desktop_input' in self.actions and not self.duration_verified:
            errors.append('Read the time value back in the relevant preference or the configuration file you saved. Check the setting scope and enabled mode; the current receipt does not confirm that change.')
        if ('desktop_input' in self.actions and 'desktop_save' not in (self.actions | missing)
                and re.search(r"(?im)(?:^|[.!?。！？]\s+|\n)\s*(?:(?:now\s+)?I\s+(?:should|need to|will)|let me)\s+"
                              r"(?:save\b|(?:press|use|hit)\s+(?:the\s+)?(?:Ctrl|Control|Cmd)\s*\+\s*S\b)"
                              r"[^.!?\n]*[.!?]?\s*$|(?:接下来|现在|下一步)(?:我(?:要|将|需要|应该)?)?(?:保存|按下?\s*Ctrl\+S)[^。！？\n]*[。！]?\s*$",
                              answer)):
            errors.append(LABELS['desktop_save'])
        if self.actions.intersection({'desktop_input','desktop_navigation','browser_input'}) and reports_pending_ui_change(self.task, answer):
            errors.append('Your answer says the requested change is still pending. Continue within the existing permissions and inspect the resulting state. If blocked, report what remains incomplete.')
        if any(v.casefold() in answer.casefold() for fact in self.ledger.values() for v in fact['other_values']):
            errors.append('The answer contains a value from a superseded or unapproved record. Match the current '
                          'approved record to the requested lookup: '+json.dumps([f['row'] for f in self.ledger.values()],ensure_ascii=False))
        if self.transcript and re.search(r'latest message|最新.{0,5}消息',self.task,re.I) and re.search(r'exact text|原文',self.task,re.I):
            if not all(part.casefold() in answer.casefold() for part in self.transcript):
                errors.append('Check the sender, time and complete final message against the observed transcript: '+
                              ' '.join(self.transcript))
        if 'desktop_input' in self.expected and self.code_requested:
            if not any(re.search(r'(?<![\w-])'+re.escape(c)+r'(?![\w-])',answer) for c in self.screen_codes):
                errors.append('Read and report the confirmation code from the actual post-action window. If it is unreadable, explain that.')
        if self.mcp_matches and not self.service_calls.intersection(self.mcp_matches):
            if self.service_blocked.intersection(self.mcp_matches):
                errors.append('The connected service operation was denied or its outcome is unknown. '
                              'Explain this to the user without retrying the operation.')
            else:
                errors.append('Obtain a successful result from the connected service for the requested operation. '
                              'Use mcp_list_tools for the schema and mcp_call to perform it.')
        commands = [label for key, label in self.unresolved.items() if key.startswith('command:')]
        if commands:
            errors.append('Resolve the failing command checks: '+', '.join(dict.fromkeys(commands)))
        failed_actions = [label for key,label in self.unresolved.items() if not key.startswith('command:')]
        if failed_actions:
            errors.append('Resolve or explain the unsuccessful actions: '+', '.join(dict.fromkeys(failed_actions)))
        if any(step.get('status') in ('pending', 'in_progress') for step in plan):
            errors.append('The task plan still has unfinished steps.')
        return ('verification_failed' if commands or 'test' in missing else 'incomplete'), errors
