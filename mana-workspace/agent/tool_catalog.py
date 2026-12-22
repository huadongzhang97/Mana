"""Deterministic tool discovery; permission checks remain in the full registry."""
import re
from .protocol import function, STRING, INTEGER

CORE = {'list_files','read_file','search_files','replace_text','create_file','delete_file',
        'run_command','exec_command','update_plan','ask_user','remember','pin_context',
        'search_history','read_history','create_svg','read_artifact','export_file',
        'spawn_agent','list_agents','wait_agents','message_agent','cancel_agent',
        'desktop_open_url','desktop_windows','desktop_observe','browser_navigate','browser_snapshot',
        'mcp_list_tools','mcp_call'}
DESKTOP = {'desktop_open_url','desktop_windows','desktop_observe','desktop_control','desktop_insert_json',
        'desktop_click','desktop_drag','desktop_focus','desktop_type','desktop_press','desktop_scroll',
}
DESKTOP_READING = {'desktop_windows','desktop_observe','desktop_scroll','desktop_focus'}
BROWSER = {'browser_navigate','browser_snapshot','browser_click','browser_fill','browser_press',
        'browser_download','browser_upload','browser_screenshot','browser_tabs',
        'browser_new_tab','browser_select_tab','browser_close_tab','browser_scroll'}
TERMINAL = {'exec_command','terminal_start','terminal_read','terminal_write','terminal_stop'}
DOCUMENTS = {'read_document','search_documents','inspect_document','preview_file','create_document','edit_document'}
PERCEPTION = {'understand_image','ocr_document','view_image'}
WEB = {'web_search','read_webpage','fetch_url'}
MCP = {'mcp_list_tools','mcp_call'}
KNOWLEDGE = {'semantic_search'}
MEDIA = {'generate_image','edit_image','create_svg','preview_svg','export_file'}
FAMILIES = (
    ('database', r'\bsqlite\b|\.db\b|数据库|建库', {'create_sqlite_database'}),
    ('desktop', r'\b(?:desktop|window|screen)\b|桌面|窗口|屏幕', DESKTOP),
    ('browser', r'\b(?:browser|website|webpage|web page|form)\b|https?://|浏览器|网页|网站|表单', BROWSER),
    ('terminal', r'\b(?:terminal|shell|command line|pty)\b|终端|命令行', TERMINAL),
    ('documents', r'\b(?:office|docx|xlsx|pptx|pdf|spreadsheet|slides|excel|powerpoint)\b|文档|表格|幻灯片', DOCUMENTS),
    ('perception', r'\b(?:screenshot|image|ocr|vision)\b|截图|图片|图像|识图', PERCEPTION),
    ('web', r'\b(?:web search|search online|look up online)\b|联网|网页搜索', WEB),
    ('mcp', r'\bmcp\b|连接器', MCP),
    ('knowledge', r'\b(?:knowledge base|semantic search|rag)\b|知识库|语义检索', KNOWLEDGE),
    ('media', r'\b(?:generate an image|edit an image|svg)\b|生成图片|编辑图片|矢量图', MEDIA),
)
TOOL_GROUPS = {name:family for family,_,names in FAMILIES for name in names}
ALIASES = {'浏览器':'browser', '网页':'browser web', '搜索':'search', '文档':'document',
           '图片':'image', '图像':'image', '终端':'terminal', '语义':'semantic',
           '表格':'document spreadsheet', '幻灯片':'document presentation', '识别':'ocr vision',
           '桌面':'desktop', '窗口':'desktop window', '鼠标':'desktop click', '键盘':'desktop press'}


def definition():
    return function('search_tools', 'Discover callable tools by capability or name. This searches the tool catalog only. To find data in workspace files use search_files or read_file. Newly discovered tools become callable on the NEXT model turn.',
                    dict(query=STRING, limit=INTEGER), ['query'])


class ToolCatalog:
    def __init__(self, definitions, mode='auto', selected=(), task=''):
        if mode not in ('auto','full'):
            raise ValueError('tool discovery must be auto or full')
        self.all = {d['function']['name']:d for d in definitions}
        self.lazy = mode=='auto' and len(self.all)>32
        from .completion import requirements
        from .deliverables import workspace_outputs
        source,outputs=workspace_outputs(task)
        self.read_desktop=(self.lazy and requirements(task)=={'desktop_observe'} and
            not re.search(r'(?i)\b(?:open|launch|edit|switch|drag|select|navigate|paste|send|move|delete)\b'
                          r'|打开|启动|编辑|切换|拖动|选择|粘贴|发送|移动|删除',source))
        self.screen_outputs=outputs if self.read_desktop and 'create_file' in self.all else []
        self.selected = (CORE | set(selected)) & self.all.keys()
        if self.read_desktop:
            # Start screen inspection with a small catalog. Workspace writes
            # and new input actions remain discoverable under the usual policy.
            self.selected = ({'ask_user','update_plan','pin_context','search_history'}
                             | set(selected)) & self.all.keys()
            if re.search(r'(?i)\b(?:directory|folder|workspace|files?)\b|\.\w{2,6}\b|文件|目录|工作区',source):
                self.selected.update({'list_files','read_file'} & self.all.keys())
        elif self.lazy and re.search(r'(?i)\b(?:desktop|sqlite)\b|桌面|窗口|数据库|建库', task):
            # Keep the working set small on local models. Other tools remain discoverable.
            self.selected = ({'list_files','read_file','ask_user','update_plan','pin_context','search_history'}
                             | set(selected)) & self.all.keys()
        self.add_task_tools(task)

    def add_task_tools(self, task):
        # A desktop read and a file delivery often belong to the same task.
        # Avoid expanding the whole document/graphics catalog just to save text.
        from .deliverables import workspace_outputs
        if workspace_outputs(task)[1]:
            self.selected.update({'create_file','read_file','replace_text'} & self.all.keys())
        for family,pattern,names in FAMILIES:
            if re.search(pattern,task,re.I):
                if family=='desktop' and self.read_desktop:
                    names=DESKTOP_READING
                self.selected.update(names & self.all.keys())
                if family in ('desktop','browser'):
                    self.selected.update(PERCEPTION & self.all.keys())

    def visible(self, messages):
        # Model templates may need definitions for calls retained in the transcript.
        for message in messages:
            if message.get('role')=='user' and message.get('mana_guidance_id'):
                if self.read_desktop:
                    self.read_desktop=False
                    self.screen_outputs=[]
                    self.selected.update(DESKTOP & self.all.keys())
                self.add_task_tools(message['content'])
            for call in message.get('tool_calls', []):
                name=call['function']['name']
                if name in self.all:self.selected.add(name)
                if name in {'desktop_windows','desktop_observe','browser_navigate','browser_snapshot'}:
                    group = DESKTOP if name.startswith('desktop_') else BROWSER
                    if group is DESKTOP and self.read_desktop:
                        group=DESKTOP_READING
                    self.selected.update((group | PERCEPTION) & self.all.keys())
        if not self.lazy:return list(self.all.values())
        return [d for name,d in self.all.items() if name in self.selected]+[definition()]

    def search(self, query, limit=5):
        if not isinstance(query,str) or not query.strip() or len(query)>500:
            raise ValueError('tool search query must contain 1..500 characters')
        if type(limit) is not int or not 1<=limit<=8:
            raise ValueError('tool search limit must be 1..8')
        expanded=query.casefold()+' '+ ' '.join(v for k,v in ALIASES.items() if k in query)
        terms=re.findall(r'[\w.-]+',expanded)
        ranked=[]
        for name,definition in self.all.items():
            description=definition['function']['description'];text=(name+' '+description+' '+TOOL_GROUPS.get(name,'')).casefold()
            score=sum(4 if term in name.casefold() else 1 if term in text else 0 for term in terms)
            if query.strip().casefold()==name.casefold():score+=100
            if score:ranked.append((score,name,description))
        ranked.sort(key=lambda row:(-row[0],row[1]))
        chosen=ranked[:limit]
        new_names = [name for _,name,_ in chosen if self.lazy and name not in self.selected]
        self.selected.update(new_names)
        return dict(tools=[dict(name=name,description=description,capability=TOOL_GROUPS.get(name,'workspace'))
                           for _,name,description in chosen],
                    newly_available=new_names,
                    next_action=('Use the relevant tool on the next turn.' if new_names else
                                 'No additional tool was enabled. Use the available tools or answer from your existing evidence.'),
                    available_next_turn=bool(chosen),more_matches=len(ranked)>limit)
