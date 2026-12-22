"""Bounded HTTP(S) requests with explicit transport policy and no redirects."""
import json
from urllib.parse import urlsplit
from urllib.request import Request,build_opener,HTTPRedirectHandler,ProxyHandler
from urllib.error import HTTPError,URLError
from .advanced_config import secure_url

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

def open_http(url,method='GET',data=None,headers=None,timeout=30,*,allow_lan_http=False):
    secure_url(url, allow_lan_http=allow_lan_http)
    handlers = [NoRedirect]
    if allow_lan_http and urlsplit(url).scheme == 'http':
        # Keep the local model's bearer key and prompts off configured HTTP proxies.
        handlers.append(ProxyHandler({}))
    try:return build_opener(*handlers).open(Request(url,data=data,headers=headers or {},method=method),timeout=timeout)
    except HTTPError as exc:return exc
    except (URLError,OSError):raise ValueError('HTTP connection failed (credentials and URL details omitted)')

def read_json(response,limit=2*1024*1024):
    data=response.read(limit+1)
    if len(data)>limit:raise ValueError('HTTP response exceeds size limit')
    try:value=json.loads(data)
    except (ValueError,UnicodeError):raise ValueError('HTTP endpoint did not return valid JSON')
    if not isinstance(value,dict):raise ValueError('HTTP response must be an object')
    return value

def json_http(url,method='GET',body=None,headers=None):
    h=dict(headers or {})
    if body is not None:h['Content-Type']='application/json'
    with open_http(url,method,json.dumps(body).encode() if body is not None else None,h) as r:
        if not 200<=r.status<300:raise ValueError('HTTP endpoint returned status '+str(r.status))
        return read_json(r)
