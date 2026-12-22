"""Bridge a model's structured tool request to an owned workspace task."""
import json
import re

from mana.agent.protocol import function, STRING, validate_call
from mana.agent.visible_web import requested_url
from mana.agent.deliverables import workspace_lookup

TOOL = {"type":"function", "function":{
    "name":"use_workspace_tools",
    "description":("Perform the user's requested action with the workspace tools. Call this for "
                   "interacting with browser pages or desktop windows, reading or editing files, "
                   "or other tasks requiring tools. Answer conversational or explanatory questions directly."),
    "parameters":{"type":"object","properties":{},"required":[]},
}}

ENTRY_TOOLS = [
    function("desktop_open_url", "Open a website for the user in their visible default browser.",
             {"url": STRING}, ["url"]),
    function("browser_navigate", "Open a URL in Mana's browser and inspect or interact with the page.",
             {"url": STRING}, ["url"]),
    function("desktop_windows", "Find a window to inspect or operate on the user's desktop.",
             {"query": STRING}, []),
]

def available_routes(policy):
    enabled = set(policy.get("tools", [])) - set(policy.get("disabled", []))
    routes = [TOOL] + [tool for tool in ENTRY_TOOLS if tool["function"]["name"] in enabled]
    servers = policy.get("mcp_servers", [])
    if servers and {"mcp_list_tools", "mcp_call"} <= enabled:
        routes.append(function("mcp_list_tools", "Use a connected MCP service for a live request. "
            "Its tools and approvals are handled inside the workspace.",
            {"server": {"type": "string", "enum": servers}}, ["server"]))
    return routes

def prepare_request(payload, routes):
    from .exact_output import inline_extraction
    text=payload["messages"][-1].get("content","")
    if isinstance(text,str) and inline_extraction(text):
        return
    instruction = ("You are Mana, a local assistant. Answer ordinary questions directly. "
                   "Extract and format information already in the conversation directly. For an action "
                   "that needs an external resource or a change to workspace state, call an available tool. "
                   "Use browser_navigate for a website or desktop_windows for an existing desktop "
                   "window when offered. Use use_workspace_tools for other workspace actions.")
    messages = payload["messages"]
    if messages[0]["role"] == "system":
        messages[0] = dict(messages[0], content=instruction + "\n\n" + messages[0]["content"])
    else:
        messages.insert(0, {"role":"system", "content":instruction})
    payload["tools"] = routes

def explicit_desktop_task(text, history=()):
    # The target is a live document, not an attachment or a passage of
    # conversation. Route the imperative to the existing permission-checked
    # desktop session even when a model might otherwise reply with a tutorial.
    first = text.partition('\n\n')[0]
    if not re.search(r'\b(?:how (?:can|do|to|would)|instructions?|tutorial|without (?:using|opening)|'
                     r'explain|describe|simulate|instead of|do not|don.t)\b|怎么|怎样|如何|教程|步骤|不要|别操作|模拟',
                     first,re.I):
        live = r'(?:the |my )?(?:current(?:ly open)?|active|open) (?:document|spreadsheet|workbook|presentation|drawing)\b'
        cn = r'(?:当前(?:打开的|的)?|正在编辑的|已打开的)(?:文档|表格|工作簿|演示文稿|图纸)'
        if re.match(r'^\s*(?:(?:please|can you|could you|would you)\s+)*(?:save|export|print|rename)\s+'+live+
                    r'|^\s*(?:请|帮我|请帮我|麻烦|能否|可以|你|一下|\s)*(?:(?:把|将)'+cn+
                    r'(?:另存|保存|导出|打印|重命名)|(?:另存|保存|导出|打印|重命名)(?:一下)?'+cn+r')', first,re.I):
            return True
    return bool(re.match(
        r'^\s*(?:(?:请|麻烦|你|帮我|能否|能不能|可以)\s*)*(?:使用|利用|用|通过)\s*桌面(?:操控|控制)?工具'
        r'\s*[,，]?\s*(?:来|帮我|去|再|直接|给我|替我)*\s*(?:看|查|读|打开|点击|点开|操作|输入|检查|切换|播放|下棋)'
        r'|^\s*(?:(?:please|can you|could you)\s+)*use (?:the |your )?desktop tools? to '
        r'(?:check|inspect|read|look|open|click|type|play|switch|observe|find|select)\b',text,re.I))


def explicit_workspace_task(text):
    """Route a concrete deliverable request before asking a model to select a tool.

    Only the user's words reach the agent. A tool-shaped string in an answer or
    a file body must never supply arguments or grant permission.
    """
    if workspace_lookup(text):
        return True
    first=text.partition('\n\n')[0][:1200]
    if re.search(r"(?i)\b(?:how to|tutorial|explain|describe|pseudocode|without|instead of|do not|don't|"
                 r"only (?:show|print|return|reply)|as (?:a |an )?(?:example|illustration))\b|"
                 r"不要|不用|不需要|别(?:执行|写|改|运行|保存)|只(?:给|输出|说明|展示)|示例|教程|如何|怎么",first):
        return False
    if not re.match(r'(?i)^\s*(?:(?:please|can you|could you|would you)\s+)*'
                    r'(?:create|build|implement|save|update|edit|write|fix|generate|export|attach|deliver)\b'
                    r'|^\s*(?:请|帮我|麻烦|你|能否|可以|在工作区[中内里]?|把|将|\s)*(?:生成|新建|创建|保存|修改|修复|编写|写|导出|制作)',first):
        return False
    return bool(re.search(r'(?i)\b(?:in|into|to|under)\s+(?:(?:the|my|this)\s+)?(?:workspace|working directory|project directory)\b|'
                          r'(?:在|到|至)(?:工作区|当前目录|项目目录)',first)
                or (re.search(r'[\w.-]+\.[a-zA-Z0-9]{1,12}(?![a-zA-Z0-9])',first) and
                    re.search(r'(?i)\b(?:attach|deliver|save as|run\b.{0,40}\b(?:tests?|command))\b|附件|保存为|运行测试',first)))


def requests_navigation(text, routes):
    if any(route["function"]["name"]=="use_workspace_tools" for route in routes) and explicit_workspace_task(text):
        return True
    for route in routes:
        spec = route["function"]
        if spec["name"] != "mcp_list_tools":
            continue
        servers = spec["parameters"]["properties"]["server"]["enum"]
        mentions = any(re.search(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])", text, re.I) for s in servers)
        if (mentions or re.search(r"\bmcp\b", text, re.I)) and re.match(
                r"^\s*(?:(?:please|can you|could you|would you)\s+)*(?:use|query|look up|check|fetch|list|get|reserve|book)\b"
                r"|^\s*(?:请|帮我|请帮我)?(?:用|使用|通过|查询|查一下|查看|预订)", text, re.I):
            return True
    if requested_url(text) and any(t["function"]["name"] == "desktop_open_url" for t in routes):
        return True
    if not any(t["function"]["name"] == "browser_navigate" for t in routes):
        return False
    return bool(re.match(
        r"^\s*(?:(?:please\s+)?(?:open|visit|navigate\s+to|go\s+to)\s+"
        r"|(?:请\s*)?(?:帮我\s*)?(?:用浏览器\s*)?(?:打开|访问)\s*)https?://[^\s]+",
        text, re.IGNORECASE))

def needs_tools(calls, routes):
    if not calls:
        return False
    for call in calls:
        fn = call["function"]
        validate_call(fn["name"], json.loads(fn["arguments"]), routes)
    return True

def recent_history(messages):
    remaining = 16000
    history = []
    for message in reversed(messages[-64:]):
        if len(message["content"]) > remaining:
            break
        history.append(message)
        remaining -= len(message["content"])
    return list(reversed(history))

def published_files(job, attempt):
    """Only offer final user-facing outputs, never previews or replaced drafts."""
    attempts=job.get('attempts') or []
    if attempt not in attempts:
        return []
    if attempt==attempts[-1]:
        result=job.get('result') or {}
        status=job.get('status')
    else:
        result=next((item for item in job.get('conversation',[]) if item.get('attempt')==attempt),{})
        status=result.get('status')
    if status not in ('completed','verified'):
        return []
    files=[]
    for item in result.get('artifacts',[]):
        name=item.get('name','')
        if not isinstance(name,str) or not re.fullmatch(r'(?:file|svg|browser)-[a-f0-9]{32}\.[a-zA-Z0-9]{1,10}',name):
            continue
        display=item.get('display_name') or name
        if (not isinstance(display,str) or not re.fullmatch(r'[^<>:"/\\|?*\x00-\x1f]{1,180}',display)
                or not display.casefold().endswith('.'+name.rsplit('.',1)[1].casefold())):
            display=name
        files.append(dict(name=name,display_name=display,bytes=item.get('bytes')))
    return files


def settle_turn(store, db, tenant, link, job):
    owner = tenant, "chat:" + link["user"], link["chat_id"]
    row = db.execute("SELECT body FROM objects WHERE tenant=? AND kind=? AND id=?", owner).fetchone()
    if not row:
        return
    chat = json.loads(row[0])
    for turn in reversed(chat["turns"]):
        if turn.get("tool_session") != job["id"]:
            continue
        attempt = turn["tool_attempt"]
        previous = next((a for a in job.get("conversation", []) if a["attempt"] == attempt), {})
        if not turn.get("tool_pending"):
            if "questions" not in turn and "questions" in previous:
                turn["questions"] = previous["questions"]
                store.put(*owner[:2],chat,db)
            continue
        latest = (job.get("attempts") or [None])[-1] == attempt
        status = job["status"] if latest else previous.get("status")
        if not status or status in ("running", "queued", "waiting"):
            return
        result = (job.get("result") or {}) if latest else previous
        turn["tool_pending"] = False
        turn["tool_status"] = status
        files=published_files(job,attempt)
        if files:
            turn["attachments"]=files
        turn["questions"] = previous.get("questions",[])
        turn["answer"]["content"] = result.get("final_answer") or result.get("error") or ""
        turn.setdefault("guidance", []).extend(g["text"] for g in previous.get("guidance", []) if g.get("text"))
        store.put(*owner[:2], chat, db)
        return
