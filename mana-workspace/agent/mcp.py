"""Opt-in stdio MCP tools with explicit operator allowlists and schema validation."""
import json
from .rpc import LineRPC,RPCError
from .dependencies import optional_module

MODERN='2026-07-28'
LEGACY=('2025-11-25','2025-06-18','2024-11-05')


class MCPClient:
    def __init__(self,config,directory,name,check):
        self.config=config;self.version=None;self.tools={}
        remote=config.get('transport') in ('http','sse')
        self.rpc=LineRPC('mana.agent.http_mcp_worker' if remote else 'mana.agent.mcp_worker',config,directory/('mcp-'+name+'.log'),check)
        try:self._connect()
        except BaseException:self.close();raise

    def meta(self):
        return {'io.modelcontextprotocol/protocolVersion':MODERN,
                'io.modelcontextprotocol/clientInfo':dict(name='mana-agent',version='0.1.0'),
                'io.modelcontextprotocol/clientCapabilities':{}}

    def _connect(self):
        requested=self.config.get('protocol','auto')
        if requested in ('auto',MODERN):
            try:
                result=self.rpc.request('server/discover',{'_meta':self.meta()},timeout=min(5,self.config['timeout_seconds']))
                versions=result.get('supportedVersions',[])
                if MODERN not in versions:raise ValueError('MCP server has no mutually supported modern version')
                self.version=MODERN;return
            except RPCError as exc:
                if exc.error.get('code') not in (-32601,-32600) or requested==MODERN:raise
            except TimeoutError:
                if requested==MODERN:raise
        version=requested if requested in LEGACY else LEGACY[0]
        response=self.rpc.request('initialize',dict(protocolVersion=version,capabilities={},
            clientInfo=dict(name='mana-agent',version='0.1.0')),self.config['timeout_seconds'])
        self.version=response.get('protocolVersion')
        if self.version not in LEGACY:raise ValueError('unsupported MCP protocol version')
        self.rpc.notify('notifications/initialized',timeout=self.config['timeout_seconds'])

    def request(self,method,params=None):
        params=dict(params or {})
        if self.version==MODERN:params['_meta']=self.meta()
        try:result=self.rpc.request(method,params,self.config['timeout_seconds'])
        except RPCError as exc:
            if self.config.get('transport') in ('http','sse') and exc.error.get('code')==-32050:
                raise BrokenPipeError(str(exc)) from exc
            raise
        if result.get('resultType','complete')!='complete':raise ValueError('MCP request requires unsupported interactive input')
        return result

    def list_tools(self):
        rows=[];cursor=None;seen=set()
        for _ in range(16):
            result=self.request('tools/list',dict(cursor=cursor) if cursor else {})
            page=result.get('tools')
            if not isinstance(page,list):raise ValueError('invalid MCP tool list')
            rows.extend(page)
            if len(rows)>512:raise ValueError('too many MCP tools')
            cursor=result.get('nextCursor')
            if not cursor:break
            if not isinstance(cursor,str) or cursor in seen:raise ValueError('invalid MCP pagination')
            seen.add(cursor)
        else:raise ValueError('too many MCP pages')
        self.tools={}
        for row in rows:
            name=row.get('name')
            if name in self.tools:raise ValueError('duplicate MCP tool')
            if name in self.config['allowed_tools']:self.tools[name]=row
        return dict(protocol=self.version,tools=[dict(name=n,description=r.get('description','')[:4000],
            inputSchema=r.get('inputSchema',{}),read_only=n in self.config['read_only_tools']) for n,r in self.tools.items()])

    def call(self,name,arguments):
        if name not in self.config['allowed_tools']:raise ValueError('MCP tool not in operator allowlist')
        if name not in self.tools:self.list_tools()
        if name not in self.tools:raise ValueError('MCP tool is not available')
        schema=self.tools[name].get('inputSchema')
        def check(value,depth=0):
            if depth>20:raise ValueError('MCP schema is too deeply nested')
            if isinstance(value,dict):
                for key,item in value.items():
                    if key in ('$ref','$dynamicRef') and (not isinstance(item,str) or not item.startswith('#')):raise ValueError('external MCP schema references are disabled')
                    check(item,depth+1)
            elif isinstance(value,list):
                if len(value)>256:raise ValueError('MCP schema is too large')
                for item in value:check(item,depth+1)
        check(schema)
        if not isinstance(schema,dict) or len(json.dumps(schema))>65536:raise ValueError('invalid MCP schema')
        js=optional_module('jsonschema')
        dialect=schema.get('$schema','https://json-schema.org/draft/2020-12/schema')
        if dialect not in ('https://json-schema.org/draft/2020-12/schema','http://json-schema.org/draft-07/schema#'):
            raise ValueError('unsupported MCP JSON Schema dialect')
        validator=js.Draft7Validator if 'draft-07' in dialect else js.Draft202012Validator
        try:validator.check_schema(schema);validator(schema).validate(arguments)
        except (js.ValidationError,js.SchemaError) as exc:raise ValueError('MCP arguments/schema invalid: '+exc.message[:500])
        result=self.request('tools/call',dict(name=name,arguments=arguments))
        # Text executors cannot consume base64 image/audio payloads.
        content=[];remaining=16000;truncated=False
        for block in result.get('content',[])[:32]:
            if block.get('type')=='text':
                text=block.get('text','');part=text[:remaining];remaining-=len(part)
                truncated=truncated or len(part)<len(text)
                content.append(dict(type='text',text=part))
            else:content.append(dict(type=block.get('type'),note='Non-text MCP content is not sent to the text model.'))
        structured=result.get('structuredContent')
        if len(json.dumps(structured))>16000:structured={'truncated':True}
        return dict(content=content,structuredContent=structured,isError=bool(result.get('isError')),
                    protocol=self.version,truncated=truncated)

    def close(self):self.rpc.close()
