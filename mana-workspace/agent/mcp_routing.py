"""Route live service requests using the operator's configured tool names."""
import re


def matching_tools(task, servers, readonly):
    text = re.sub(r'wi[\s\-‑]?fi','wifi',task.casefold().strip())
    text = re.sub(r"^(?:(?:could|can|would) you\s+|please\s+|帮我|请)+",'',text)
    for server in servers:
        text = re.sub(r'^use (?:the )?' + re.escape(server.casefold()) +
                      r'(?: mcp)?(?: service| server)? to ', '', text)
    if re.search(r"\b(?:how|why|explain|simulate|example|script|code|documentation|tutorial|if|instead|do not|don't|without|file|report|poem|article|browser|terminal)\b|如何|教程|不要|如果|浏览器|终端", text):
        return ()
    write = re.match(r'(?:turn|set|disable|enable|switch|update|create|start|stop|reserve|book)\b|打开|关闭|设置|启用|禁用|预订', text)
    query = re.match(r"(?:is|are|check|show|get|list|what's|what is)\b|查询|检查|查看", text)
    if not write and not query:
        return ()
    if query and re.match(r"(?:is|are|what's|what is)\b", text) and not re.search(
            r'\b(?:on|off|enabled|disabled|status|state|current|running|available)\b',text):
        return ()
    words = set(re.findall(r'[a-z0-9]+', text))
    generic = {'get','set','update','create','start','stop','fetch','list','check','read','write','enable',
               'disable','status','state','service','current','the','all','info','is','on','off'}
    matches = []
    for server, spec in servers.items():
        for name in spec['allowed_tools']:
            read_tool = name in spec['read_only_tools']
            if (readonly and not read_tool) or (write and read_tool) or (query and not read_tool):
                continue
            terms = re.findall(r'[a-z0-9]+', re.sub(r'([a-z])([A-Z])', r'\1_\2', name).casefold())
            if write and re.match(r'(?:please\s+)?create\b', text) and not {'create','add','new'} & set(terms):
                continue
            if (set(terms) - generic) & words:
                matches.append((server, name))
    return tuple(matches)
