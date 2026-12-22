"""Validation for opt-in local perception and remote MCP endpoints."""
from mana.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
from mana_engine.api import private_address
import os
from pathlib import Path
from urllib.parse import urlsplit
import re
from .extensions_config import origin

def secure_url(value, *, allow_lan_http=False):
    if not isinstance(value,str) or len(value)>4096 or any(ord(c)<33 for c in value):raise ValueError('invalid URL')
    p=urlsplit(value);origin(value)
    if p.fragment or p.username is not None or p.password is not None:raise ValueError('URL credentials/fragments are forbidden')
    if p.scheme!='https' and p.hostname not in ('127.0.0.1','::1','localhost'):
        if allow_lan_http and p.scheme == 'http':
            if private_address(p.hostname):
                return value
            raise ValueError('For HTTP, enter the private IPv4 address of your model server. Use HTTPS for other hosts.')
        raise ValueError('HTTPS is required except on loopback')
    return value

def env_name(value):
    if value is not None and (not isinstance(value,str) or not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*',value)):
        raise ValueError('credential must be an environment variable name')
    return value

def local_options(raw,base):
    from mana.layout import PROJECT_ROOT
    out={}
    for name in ('ocr','vision','semantic'):
        spec=raw.get(name)
        if name in ('ocr','vision') and spec=='auto':
            tools=project_path('.venv-agent-tools')
            python=tools/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
            model=project_path('.agent-models/vision/model.safetensors')
            spec=True if (tools/'mana-ready.json').is_file() and python.is_file() and (name=='ocr' or model.is_file()) else None
        if spec is None or spec is False:out[name]=None;continue
        if spec is True:spec={}
        if not isinstance(spec,dict) or set(spec)-{'model_path','threads','timeout_seconds'}:raise ValueError('invalid '+name+' settings')
        if name=='ocr' and 'model_path' in spec:raise ValueError('OCR uses bundled RapidOCR weights')
        threads=spec.get('threads',4);timeout=spec.get('timeout_seconds',180)
        if type(threads) is not int or not 1<=threads<=32 or type(timeout) is not int or not 10<=timeout<=600:
            raise ValueError('invalid local tool resource settings')
        config=dict(threads=threads,timeout_seconds=timeout)
        if name!='ocr':
            value=spec.get('model_path',str(project_path('.agent-models')/('embeddings' if name=='semantic' else 'vision')))
            if not isinstance(value,str) or not value or '\0' in value:raise ValueError('invalid model_path')
            path=Path(value)
            if not path.is_absolute():path=Path(base or '.')/path
            config['model_path']=str(path.resolve())
        out[name]=config
    return out

def http_options(spec):
    if set(spec)&{'argv','cwd','env_keys'}:raise ValueError('HTTP MCP cannot have stdio settings')
    url=secure_url(spec.get('url'))
    if urlsplit(url).query:raise ValueError('MCP URL must not contain credentials/query parameters')
    bearer=env_name(spec.get('bearer_env'));auth=spec.get('oauth')
    if bearer and auth:raise ValueError('choose bearer_env or OAuth')
    if auth is not None:
        if not isinstance(auth,dict) or set(auth)-{'client_id','client_secret_env','scopes','allowed_origins','callback_port'}:
            raise ValueError('invalid OAuth settings')
        allowed=auth.get('allowed_origins',[])
        if not isinstance(allowed,list) or not 1<=len(allowed)<=16:raise ValueError('OAuth requires explicit allowed_origins')
        for item in allowed:
            secure_url(item)
            if item.rstrip('/')!=origin(item):raise ValueError('OAuth allowlist contains origins only')
        client=auth.get('client_id')
        if client is not None and (not isinstance(client,str) or not 1<=len(client)<=4096):raise ValueError('invalid client_id')
        scopes=auth.get('scopes',[])
        if not isinstance(scopes,list) or len(scopes)>64 or any(not isinstance(s,str) or not re.fullmatch('[!-~]+',s) or '"' in s or '\\' in s for s in scopes):
            raise ValueError('invalid OAuth scopes')
        port=auth.get('callback_port',0)
        if type(port) is not int or not (port==0 or 1024<=port<=65535):raise ValueError('invalid OAuth callback_port')
        auth=dict(client_id=client,client_secret_env=env_name(auth.get('client_secret_env')),scopes=scopes,
                  allowed_origins=sorted(set(origin(u) for u in allowed)),callback_port=port)
    return dict(transport='http',url=url,bearer_env=bearer,oauth=auth)
