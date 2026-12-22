"""Trusted operator configuration, never taken from model/tool output."""
import copy
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit


DEFAULT_BROWSER_CHANNEL = "chromium"
if sys.platform == "win32" and any(
    (Path(os.environ[name]) / "Microsoft/Edge/Application/msedge.exe").is_file()
    for name in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA") if os.environ.get(name)
):
    DEFAULT_BROWSER_CHANNEL = "msedge"


def origin(url):
    p=urlsplit(url)
    if p.scheme not in ('http','https') or not p.hostname or p.username or p.password:
        raise ValueError('browser requires an HTTP(S) origin without credentials')
    port=p.port or (443 if p.scheme=='https' else 80)
    host=p.hostname.encode('idna').decode().lower()
    return p.scheme+'://'+('['+host+']' if ':' in host else host)+(':'+str(port) if port!=(443 if p.scheme=='https' else 80) else '')


def extensions_config(raw=None,base=None):
    raw=copy.deepcopy({} if raw is None else raw)
    if not isinstance(raw,dict) or set(raw)-{'documents','desktop','browser','mcp_servers','ocr','vision','semantic','search','images'}:
        raise ValueError('unknown Agent extension settings')
    desktop = raw.get('desktop', False)
    if type(desktop) is not bool:raise ValueError('desktop must be boolean')
    documents=raw.get('documents',True)
    if type(documents) is not bool:raise ValueError('documents must be boolean')
    browser=raw.get('browser')
    if browser is not None:
        if not isinstance(browser,dict) or set(browser)-{'origins','channel','timeout_seconds','allow_public','visible'}:raise ValueError('invalid browser settings')
        if type(browser.get('visible',False)) is not bool:raise ValueError('invalid browser visibility')
        origins=browser.get('origins',[])
        if type(browser.get('allow_public',False)) is not bool:raise ValueError('allow_public must be boolean')
        if not isinstance(origins,list) or not (0 if browser.get('allow_public') else 1)<=len(origins)<=32:raise ValueError('browser requires 1..32 permitted origins')
        for value in origins:
            if not isinstance(value,str):raise ValueError('browser origins must be strings')
            p=urlsplit(value)
            if p.path not in ('','/') or p.query or p.fragment:raise ValueError('configure browser origins, not paths')
        channel=browser.get('channel', DEFAULT_BROWSER_CHANNEL)
        if channel not in ('msedge','chrome','chromium'):raise ValueError('unsupported browser channel')
        timeout=browser.get('timeout_seconds',30)
        if type(timeout) is not int or not 1<=timeout<=120:raise ValueError('invalid browser timeout')
        browser=dict(origins=sorted(set(origin(v) for v in origins)),channel=channel,timeout_seconds=timeout,allow_public=browser.get('allow_public',False),visible=browser.get('visible',False))
    servers=raw.get('mcp_servers',{})
    if not isinstance(servers,dict) or len(servers)>16:raise ValueError('invalid MCP servers')
    clean={}
    for name,spec in servers.items():
        if not isinstance(name,str) or not re.fullmatch('[A-Za-z_][A-Za-z_0-9-]{0,47}',name):raise ValueError('invalid MCP server name')
        if not isinstance(spec,dict) or set(spec)-{'argv','cwd','allowed_tools','read_only_tools','env_keys','timeout_seconds','protocol','transport','url','bearer_env','oauth'}:raise ValueError('invalid MCP server settings')
        transport=spec.get('transport','http' if 'url' in spec else 'stdio')
        if transport not in ('http','stdio','sse'):raise ValueError('unsupported MCP transport')
        argv=spec.get('argv') if transport=='stdio' else [sys.executable]
        if not isinstance(argv,list) or not argv or any(not isinstance(v,str) or not v or '\0' in v for v in argv):raise ValueError('MCP argv must be an array')
        if Path(argv[0]).suffix.lower() in ('.bat','.cmd'):raise ValueError('MCP needs an executable, not a batch file')
        if transport=='stdio':
            from .processes import user_executable
            argv=[user_executable(argv[0]),*argv[1:]]
        allowed=spec.get('allowed_tools',[]);readonly=spec.get('read_only_tools',[])
        for names in (allowed,readonly):
            if not isinstance(names,list) or len(names)>128 or any(not isinstance(v,str) or not re.fullmatch('[A-Za-z0-9_.-]{1,128}',v) for v in names):
                raise ValueError('MCP tool names must be explicit; wildcards are unsupported')
        if not allowed or set(readonly)-set(allowed):raise ValueError('MCP allowed_tools required; read_only_tools must be a subset')
        keys=spec.get('env_keys',[])
        if not isinstance(keys,list) or any(not isinstance(v,str) or not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*',v) for v in keys):raise ValueError('invalid MCP env_keys')
        timeout=spec.get('timeout_seconds',60)
        if type(timeout) is not int or not 1<=timeout<=600:raise ValueError('invalid MCP timeout')
        protocol=spec.get('protocol','auto')
        if protocol not in ('auto','2026-07-28','2025-11-25','2025-06-18','2024-11-05'):raise ValueError('unsupported MCP version')
        if transport in ('http','sse'):
            from .advanced_config import http_options
            clean[name]=dict(http_options(spec),allowed_tools=allowed,read_only_tools=readonly,timeout_seconds=timeout,protocol=protocol)
            clean[name]['transport']=transport
            if transport=='sse':
                if protocol not in ('auto','2024-11-05'):raise ValueError('legacy SSE requires 2024-11-05')
                clean[name]['protocol']='2024-11-05'
            elif protocol=='2024-11-05':raise ValueError('select sse transport for 2024-11-05')
            continue
        if set(spec)&{'url','bearer_env','oauth'}:raise ValueError('stdio MCP cannot use HTTP settings')
        value=spec.get('cwd','.')
        if not isinstance(value,str) or not value or '\0' in value:raise ValueError('MCP cwd must be a directory path')
        cwd=Path(value)
        if not cwd.is_absolute():cwd=Path(base or '.')/cwd
        cwd=cwd.resolve()
        if not cwd.is_dir():raise ValueError('MCP cwd does not exist')
        clean[name]=dict(argv=argv,cwd=str(cwd),allowed_tools=allowed,read_only_tools=readonly,
                         env_keys=keys,timeout_seconds=timeout,protocol=protocol)
    from .advanced_config import local_options
    from .product_config import options
    return dict(documents=documents,desktop=desktop,browser=browser,mcp_servers=clean,**local_options(raw,base),**options(raw,base))
