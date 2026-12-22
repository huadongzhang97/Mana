"""Streamable HTTP MCP bridged to the owned JSON-line RPC supervisor."""
import base64
import json
import re
import sys
import time
from .http_support import open_http,read_json
from .oauth import access_token

LIMIT=2*1024*1024

def header_value(value):
    text=str(value).lower() if type(value) is bool else str(value)
    if text.strip()!=text or any(ord(c)<32 or ord(c)>126 for c in text) or text.startswith('=?base64?') and text.endswith('?='):
        return '=?base64?'+base64.b64encode(text.encode()).decode()+'?='
    return text

def header_paths(schema):
    found=[];names=set()
    def walk(node,path=(),reachable=True,depth=0):
        if depth>20:raise ValueError('schema too deep')
        if isinstance(node,dict):
            if 'x-mcp-header' in node:
                name=node['x-mcp-header']
                if not reachable or not path or not isinstance(name,str) or not re.fullmatch("[!#$%&'*+.^_`|~0-9A-Za-z-]{1,100}",name):
                    raise ValueError('invalid x-mcp-header')
                if name.lower() in names or node.get('type') not in ('string','integer','boolean'):raise ValueError('invalid x-mcp-header type/duplicate')
                names.add(name.lower());found.append((name,path))
            for key,value in node.items():
                if key=='properties' and isinstance(value,dict):
                    for child,sub in value.items():walk(sub,path+(child,),reachable,depth+1)
                elif isinstance(value,(dict,list)):walk(value,path,False,depth+1)
        elif isinstance(node,list):
            for sub in node:walk(sub,path,False,depth+1)
    walk(schema)
    return found

class HTTPBridge:
    def __init__(self,config):
        self.config=config;self.session=None;self.version=None;self.schemas={}
    def headers(self,message=None):
        h={'Accept':'application/json, text/event-stream','Content-Type':'application/json'}
        token=access_token(self.config)
        if token:h['Authorization']='Bearer '+token
        if self.session:h['Mcp-Session-Id']=self.session
        version=((message or {}).get('params',{}).get('_meta',{}).get('io.modelcontextprotocol/protocolVersion')) or self.version
        if version:h['MCP-Protocol-Version']=version
        if message and version=='2026-07-28':
            h['Mcp-Method']=message['method'];params=message.get('params',{})
            if 'name' in params:h['Mcp-Name']=header_value(params['name'])
            if message['method']=='tools/call':
                for name,path in self.schemas.get(params.get('name'),[]):
                    value=params.get('arguments',{})
                    for key in path:
                        value=value.get(key) if isinstance(value,dict) else None
                    if value is not None:
                        if type(value) is int and abs(value)>2**53-1:raise ValueError('header integer outside safe range')
                        h['Mcp-Param-'+name]=header_value(value)
        return h
    def accept(self,value,message):
        if not isinstance(value,dict) or value.get('jsonrpc')!='2.0':raise ValueError('invalid MCP HTTP response')
        if 'method' in value:
            if 'id' in value:
                # Older servers may request ping, sampling or elicitation; no model execution is exposed.
                answer=dict(jsonrpc='2.0',id=value['id'])
                if value['method']=='ping':answer['result']={}
                else:answer['error']=dict(code=-32601,message='client capability unavailable')
                with open_http(self.config['url'],'POST',json.dumps(answer).encode(),self.headers(),5) as r:
                    if r.status not in (200,202,204):raise ValueError('MCP client response failed')
            return None
        if value.get('id')!=message.get('id'):return None
        result=value.get('result',{})
        if message.get('method')=='initialize':self.version=result.get('protocolVersion')
        if message.get('method')=='tools/list' and isinstance(result,dict):
            filtered=[]
            for row in result.get('tools',[]):
                try:paths=header_paths(row.get('inputSchema',{}))
                except ValueError:continue
                self.schemas[row['name']]=paths;filtered.append(row)
            result['tools']=filtered
        return value
    def call(self,message):
        headers=self.headers(message);start=time.monotonic()
        with open_http(self.config['url'],'POST',json.dumps(message).encode(),headers,self.config['timeout_seconds']) as r:
            if r.status in (401,403):
                return dict(jsonrpc='2.0',id=message.get('id'),error=dict(code=-32000-r.status,
                    message='MCP HTTP access denied (authentication, authorization scope or service policy). Check credentials and provider access rules. Request was not retried.'))
            if r.status==404 and self.session:raise ValueError('MCP session expired. Request was not replayed.')
            if not 200<=r.status<300:
                try:value=read_json(r)
                except ValueError:value=None
                if value and 'error' in value:return dict(value,id=message.get('id'))
                if message.get('method')=='server/discover' and r.status in (400,404,405):
                    return dict(jsonrpc='2.0',id=message.get('id'),error=dict(code=-32601,message='legacy HTTP handshake required'))
                raise ValueError('MCP HTTP status '+str(r.status)+'; request was not retried')
            session=r.headers.get('Mcp-Session-Id')
            if session and message.get('method')=='initialize':
                if len(session)>1024 or any(ord(c)<33 or ord(c)>126 for c in session):raise ValueError('invalid MCP session ID')
                self.session=session
            if 'id' not in message:return None
            if r.status in (202,204):raise ValueError('MCP request returned no result')
            content=r.headers.get('Content-Type','').split(';')[0].strip()
            if content=='application/json':return self.accept(read_json(r),message)
            if content!='text/event-stream':raise ValueError('MCP requires JSON or SSE response')
            data=[];total=0
            while True:
                line=r.readline(65537)
                if not line:break
                total+=len(line)
                if len(line)>65536 or total>LIMIT:raise ValueError('MCP SSE response exceeds size limit')
                if time.monotonic()-start>self.config['timeout_seconds']:raise ValueError('MCP SSE timeout; request was not retried')
                line=line.decode('utf-8').rstrip('\r\n')
                if line.startswith('data:'):data.append(line[5:].lstrip(' '))
                if not line and data:
                    value=json.loads('\n'.join(data));data=[]
                    result=self.accept(value,message)
                    if result is not None:return result
            raise ValueError('MCP SSE stream ended before response; request was not replayed')
    def close(self):
        if self.session:
            try:
                with open_http(self.config['url'],'DELETE',headers=self.headers(),timeout=2):pass
            except Exception:pass

def main():
    from .legacy_sse import LegacySSE
    config=json.loads(sys.stdin.buffer.readline())
    bridge=LegacySSE(config) if config.get('transport')=='sse' else HTTPBridge(config)
    try:
        for line in sys.stdin.buffer:
            message=json.loads(line)
            try:result=bridge.call(message)
            except Exception as exc:
                result=dict(jsonrpc='2.0',id=message.get('id'),error=dict(code=-32050,message=str(exc)))
            if result is not None and message.get('id') is not None:
                sys.stdout.write(json.dumps(result)+'\n');sys.stdout.flush()
    finally:bridge.close()
if __name__=='__main__':main()
