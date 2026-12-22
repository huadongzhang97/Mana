"""User-driven OAuth authorization code + PKCE, isolated from model traces."""
import base64
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import re
import secrets
import threading
import time
from urllib.parse import urlsplit,urlencode,parse_qs
from .extensions_config import origin
from .advanced_config import secure_url
from .credentials import default_store,key_for
from .http_support import open_http,read_json,json_http

def checked_url(spec,url):
    secure_url(url)
    allowed=set(spec['oauth']['allowed_origins'])|{origin(spec['url'])}
    if origin(url) not in allowed:raise ValueError('OAuth endpoint origin is not in the operator allowlist')
    return url

def discover(spec):
    url=spec['url'];p=urlsplit(url);root=origin(url)
    candidates=[];challenge_scope=None
    # A non-mutating unauthenticated GET obtains the resource challenge.
    with open_http(url,timeout=15,headers={'Accept':'application/json'}) as response:
        header=response.headers.get('WWW-Authenticate','')
        match=re.search(r'resource_metadata="([^"]+)"',header,re.I)
        if match:candidates.append(match[1])
        match=re.search(r'\bscope="([^"]*)"',header,re.I)
        if match:challenge_scope=match[1]
    candidates += [root+'/.well-known/oauth-protected-resource'+p.path.rstrip('/'),root+'/.well-known/oauth-protected-resource']
    resource=None
    for candidate in dict.fromkeys(candidates):
        checked_url(spec,candidate)
        try:resource=json_http(candidate);break
        except ValueError:continue
    if not resource or resource.get('resource')!=url:raise ValueError('OAuth resource metadata is missing or resource binding does not match MCP URL')
    issuers=resource.get('authorization_servers',[])
    if not isinstance(issuers,list) or not issuers:raise ValueError('OAuth metadata has no authorization server')
    issuer=next((i for i in issuers if isinstance(i,str) and origin(i) in spec['oauth']['allowed_origins']),None)
    if not issuer:raise ValueError('authorization server is not in allowed_origins')
    checked_url(spec,issuer);a=urlsplit(issuer);base=origin(issuer);path=a.path.rstrip('/')
    metadata=None
    for candidate in dict.fromkeys([base+'/.well-known/oauth-authorization-server'+path,
                                  base+'/.well-known/openid-configuration'+path,
                                  issuer.rstrip('/')+'/.well-known/openid-configuration']):
        try:metadata=json_http(checked_url(spec,candidate));break
        except ValueError:continue
    if not metadata or metadata.get('issuer')!=issuer:raise ValueError('OAuth issuer metadata mismatch')
    for field in ('authorization_endpoint','token_endpoint'):checked_url(spec,metadata.get(field))
    if 'S256' not in metadata.get('code_challenge_methods_supported',[]):raise ValueError('OAuth server must support PKCE S256')
    configured=spec['oauth']['scopes']
    # Do not silently expand operator-approved scopes from server metadata.
    needed=(challenge_scope or '').split()
    if configured and set(needed)-set(configured):raise ValueError('OAuth challenge requests scopes outside configured scopes')
    if not configured and needed:raise ValueError('configure the required OAuth scopes: '+' '.join(needed))
    metadata['requested_scope']=' '.join(needed or configured)
    return metadata

def grant(spec,metadata,fields,client_id,secret=None):
    fields=dict(fields,client_id=client_id,resource=spec['url'])
    if secret:fields['client_secret']=secret
    url=checked_url(spec,metadata['token_endpoint'])
    with open_http(url,'POST',urlencode(fields).encode(),{'Content-Type':'application/x-www-form-urlencoded'},30) as r:
        if r.status!=200:raise ValueError('OAuth token exchange failed (HTTP '+str(r.status)+'); reconnect in Extensions')
        result=read_json(r,65536)
    if not isinstance(result.get('access_token'),str) or result.get('token_type','').lower()!='bearer':
        raise ValueError('OAuth server returned an unsupported token')
    if any(c in result['access_token'] for c in '\r\n') or len(result['access_token'])>32768:raise ValueError('invalid access token')
    expiry=result.get('expires_in',3600)
    if type(expiry) not in (int,float) or not 0<expiry<=366*86400:raise ValueError('invalid OAuth expiry')
    return dict(access_token=result['access_token'],refresh_token=result.get('refresh_token'),
                expires_at=time.time()+expiry,scope=result.get('scope',fields.get('scope','')),
                client_id=client_id,metadata=metadata,client_secret=secret)

def access_token(spec,store=None):
    if spec.get('bearer_env'):
        value=os.environ.get(spec['bearer_env'])
        if not value:raise ValueError('MCP bearer environment variable is not set')
        if '\r' in value or '\n' in value:raise ValueError('invalid bearer token')
        return value
    if not spec.get('oauth'):return None
    store=store or default_store();value=store.read(spec)
    if not value:raise ValueError('MCP OAuth login required; use the Agent Extensions panel')
    if value['expires_at']<time.time()+30:
        if not value.get('refresh_token'):raise ValueError('MCP OAuth expired; reconnect in Extensions')
        secret=os.environ.get(spec['oauth'].get('client_secret_env') or '') or value.get('client_secret')
        new=grant(spec,value['metadata'],dict(grant_type='refresh_token',refresh_token=value['refresh_token']),value['client_id'],secret)
        new['refresh_token']=new.get('refresh_token') or value['refresh_token'];store.write(spec,new);value=new
    return value['access_token']

class OAuthManager:
    def __init__(self,servers,store=None):
        self.servers=servers;self.store=store or default_store();self.pending={};self.lock=threading.RLock()
    def spec(self,name):
        s=self.servers.get(name)
        if not s or not s.get('oauth'):raise ValueError('OAuth server not configured')
        return s
    def status(self,name):
        with self.lock:
            spec=self.spec(name);pending=self.pending.get(name);saved=self.store.read(spec)
            return dict(server=name,connected=bool(saved),expires_at=saved.get('expires_at') if saved else None,
                        pending=bool(pending and not pending['done'].is_set()),error=pending.get('error') if pending else None)
    def begin(self,name):
        with self.lock:
            spec=self.spec(name)
            old=self.pending.get(name)
            if old and not old['done'].is_set():raise ValueError('OAuth login is already pending')
            metadata=discover(spec);verifier=secrets.token_urlsafe(48);state=secrets.token_urlsafe(32)
            pending=dict(done=threading.Event(),error=None);manager=self
            class Handler(BaseHTTPRequestHandler):
                def log_message(self,*args):pass
                def do_GET(self):
                    u=urlsplit(self.path);q=parse_qs(u.query)
                    expected='127.0.0.1:'+str(self.server.server_port)
                    if self.headers.get('Host')!=expected or u.path!='/callback' or q.get('state')!=[state] or pending['done'].is_set():
                        self.send_error(400,'Invalid OAuth callback');return
                    ok=False
                    try:
                        if q.get('error'):raise ValueError('Authorization was denied')
                        if len(q.get('code',[]))!=1 or len(q['code'][0])>8192:raise ValueError('Invalid authorization code')
                        if time.monotonic()>pending['deadline']:raise ValueError('OAuth login timed out')
                        # One-shot state is consumed before exchanging the code.
                        pending['done'].set()
                        result=grant(spec,metadata,dict(grant_type='authorization_code',code=q['code'][0],
                            redirect_uri=pending['redirect'],code_verifier=verifier),pending['client_id'],pending['secret'])
                        with manager.lock:
                            if pending.get('cancelled'):raise ValueError('OAuth login was cancelled')
                            manager.store.write(spec,result);ok=True
                    except Exception as exc:pending['error']=str(exc)
                    finally:pending['done'].set()
                    text=('Connected. You can close this page.' if ok else 'Authorization failed. Check Agent Extensions.').encode()
                    self.send_response(200 if ok else 400);self.send_header('Content-Type','text/plain; charset=utf-8')
                    self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(text)));self.end_headers();self.wfile.write(text)
            server=ThreadingHTTPServer(('127.0.0.1',spec['oauth']['callback_port']),Handler)
            server.daemon_threads=True;server.timeout=.2
            redirect='http://127.0.0.1:'+str(server.server_port)+'/callback'
            client=spec['oauth'].get('client_id');secret=os.environ.get(spec['oauth'].get('client_secret_env') or '')
            try:
                if not client:
                    endpoint=metadata.get('registration_endpoint')
                    if not endpoint:raise ValueError('configure a pre-registered OAuth client_id')
                    registration=json_http(checked_url(spec,endpoint),'POST',dict(client_name='Mana Agent',
                        redirect_uris=[redirect],grant_types=['authorization_code','refresh_token'],response_types=['code'],
                        token_endpoint_auth_method='none'))
                    client=registration.get('client_id');secret=registration.get('client_secret')
                    if not isinstance(client,str) or not client:raise ValueError('OAuth registration returned no client_id')
                pending.update(server=server,deadline=time.monotonic()+600,redirect=redirect,client_id=client,secret=secret)
                self.pending[name]=pending
                def serve():
                    try:
                        while not pending['done'].is_set() and time.monotonic()<pending['deadline']:server.handle_request()
                        if not pending['done'].is_set():pending['error']='OAuth login timed out'
                    finally:
                        server.server_close();pending['done'].set()
                thread=threading.Thread(target=serve,daemon=True);pending['thread']=thread;thread.start()
                query=dict(response_type='code',client_id=client,redirect_uri=redirect,state=state,
                    code_challenge=base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip('='),
                    code_challenge_method='S256',resource=spec['url'])
                if metadata['requested_scope']:query['scope']=metadata['requested_scope']
                endpoint=metadata['authorization_endpoint']
                return dict(authorization_url=endpoint+('&' if '?' in endpoint else '?')+urlencode(query),
                            callback=redirect,expires_in=600)
            except BaseException:server.server_close();raise
    def disconnect(self,name):
        with self.lock:
            spec=self.spec(name);pending=self.pending.get(name)
            if pending:pending['cancelled']=True;pending['done'].set()
            self.store.delete(spec)
            return dict(disconnected=True,note='Local credentials removed; provider-side grants can be revoked in the provider account.')
    def close(self):
        for p in self.pending.values():p['cancelled']=True;p['done'].set()
        for p in self.pending.values():p['thread'].join(1)
