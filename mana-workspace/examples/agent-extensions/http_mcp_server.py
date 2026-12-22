"""Loopback-only MCP/OAuth TEST fixture. Auto-consent here is for tests, never production."""
import base64
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import secrets
import threading
import time
from urllib.parse import urlsplit,parse_qs,urlencode

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def reply(self,status,value=None,headers=None):
        payload=json.dumps(value).encode() if value is not None else b''
        self.send_response(status)
        for k,v in (headers or {}).items():self.send_header(k,v)
        self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)));self.end_headers()
        self.wfile.write(payload)
    @property
    def base(self):return 'http://127.0.0.1:'+str(self.server.server_port)
    def do_GET(self):
        path=urlsplit(self.path).path
        if path.startswith('/.well-known/oauth-protected-resource'):
            return self.reply(200,dict(resource=self.base+'/mcp',authorization_servers=[self.base],scopes_supported=['tools:read']))
        if path=='/.well-known/oauth-authorization-server':
            return self.reply(200,dict(issuer=self.base,authorization_endpoint=self.base+'/authorize',
              token_endpoint=self.base+'/token',registration_endpoint=self.base+'/register',code_challenge_methods_supported=['S256']))
        if path=='/authorize':
            q=parse_qs(urlsplit(self.path).query)
            if q.get('resource')!=[self.base+'/mcp'] or q.get('code_challenge_method')!=['S256']:return self.reply(400)
            code=secrets.token_urlsafe(20);self.server.codes[code]=q
            return self.reply(302,headers={'Location':q['redirect_uri'][0]+'?'+urlencode(dict(code=code,state=q['state'][0]))})
        return self.reply(401,headers={'WWW-Authenticate':'Bearer resource_metadata="'+self.base+'/.well-known/oauth-protected-resource", scope="tools:read"'})
    def do_DELETE(self):self.server.deleted+=1;self.reply(204)
    def do_POST(self):
        length=int(self.headers.get('Content-Length','0'));raw=self.rfile.read(length)
        if self.path=='/register':return self.reply(201,dict(client_id='mana-fixture'))
        if self.path=='/token':
            q=parse_qs(raw.decode());self.server.grants.append(q)
            if q.get('resource')!=[self.base+'/mcp']:return self.reply(400)
            if q.get('grant_type')==['authorization_code']:
                original=self.server.codes.pop(q.get('code',[''])[0],None)
                if not original:return self.reply(400)
                verifier=q.get('code_verifier',[''])[0]
                challenge=base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip('=')
                if original['code_challenge']!=[challenge] or original['redirect_uri']!=q.get('redirect_uri'):return self.reply(400)
            elif q.get('refresh_token')!=['fixture-refresh']:return self.reply(400)
            return self.reply(200,dict(access_token='fixture-access',refresh_token='fixture-refresh',token_type='Bearer',expires_in=3600))
        if self.path=='/redirect':return self.reply(307,headers={'Location':self.base+'/wrong'})
        if self.path!='/mcp':self.server.wrong+=1;return self.reply(404)
        self.server.calls.append((self.headers.get('Authorization'),self.headers.get('Mcp-Session-Id')))
        if self.server.oauth and self.headers.get('Authorization')!='Bearer fixture-access':return self.do_GET()
        req=json.loads(raw);method=req['method'];params=req.get('params',{})
        if method=='server/discover':
            if not self.server.modern:return self.reply(400)
            if self.headers.get('Mcp-Method')!=method or self.headers.get('MCP-Protocol-Version')!='2026-07-28':return self.reply(400)
            result=dict(supportedVersions=['2026-07-28'])
        elif method=='initialize':
            return self.reply(200,dict(jsonrpc='2.0',id=req['id'],result=dict(protocolVersion='2025-11-25',capabilities={},serverInfo=dict(name='test',version='1'))),
                              {'Mcp-Session-Id':'fixture-session'})
        elif method=='notifications/initialized':return self.reply(202)
        elif method=='tools/list':
            result=dict(tools=[
                dict(name='echo',description='Echo supplied text',inputSchema=dict(type='object',properties=dict(text={'type':'string','x-mcp-header':'Text'}),required=['text'])),
                dict(name='slow',description='Delayed tool',inputSchema=dict(type='object',properties={})),
                dict(name='write',description='Test side effect',inputSchema=dict(type='object',properties={}))])
        elif method=='tools/call':
            if params['name']=='slow':time.sleep(3)
            if params['name']=='write':self.server.writes+=1
            if self.server.modern and params['name']=='echo':
                from mana.agent.http_mcp_worker import header_value
                if self.headers.get('Mcp-Param-Text')!=header_value(params['arguments']['text']):return self.reply(400)
            result=dict(content=[dict(type='text',text=params.get('arguments',{}).get('text','ok'))])
        else:return self.reply(200,dict(jsonrpc='2.0',id=req.get('id'),error=dict(code=-32601,message='unknown method')))
        answer=dict(jsonrpc='2.0',id=req['id'],result=result)
        if self.server.sse and method=='tools/call':
            data=('event: message\ndata: '+json.dumps(dict(jsonrpc='2.0',method='notifications/progress',params={}))+
                  '\n\nevent: message\ndata: '+json.dumps(answer)+'\n\n').encode()
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Content-Length',str(len(data)));self.end_headers()
            try:self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
        else:self.reply(200,answer)

def server(port=0,modern=True,oauth=False,sse=True):
    s=ThreadingHTTPServer(('127.0.0.1',port),Handler);s.daemon_threads=True
    s.modern=modern;s.oauth=oauth;s.sse=sse;s.codes={};s.calls=[];s.grants=[];s.writes=0;s.wrong=0;s.deleted=0
    return s

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8769);p.add_argument('--oauth',action='store_true');a=p.parse_args()
    s=server(a.port,oauth=a.oauth)
    print('TEST fixture only: http://127.0.0.1:'+str(s.server_port)+'/mcp',flush=True)
    try:s.serve_forever()
    except KeyboardInterrupt:pass
    finally:s.server_close()
