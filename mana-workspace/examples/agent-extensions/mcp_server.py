"""Small offline MCP server for the example profile and integration tests."""
import json
from pathlib import Path
import sys
import time

modern='--modern' in sys.argv
for line in sys.stdin:
    request=json.loads(line);method=request.get('method');args=request.get('params',{});ident=request.get('id')
    if ident is None:continue
    result={};error=None
    if method=='server/discover':
        if modern:result=dict(supportedVersions=['2026-07-28'],serverInfo=dict(name='mana-example',version='1'),capabilities=dict(tools={}))
        else:error=dict(code=-32601,message='method not found')
    elif method=='initialize':
        result=dict(protocolVersion='2025-11-25',capabilities=dict(tools={}),serverInfo=dict(name='mana-example',version='1'))
    elif method=='tools/list':
        result=dict(tools=[
            dict(name='echo',description='Return the supplied text.',inputSchema=dict(type='object',properties=dict(text=dict(type='string')),required=['text'],additionalProperties=False)),
            dict(name='write_note',description='Write a note in the configured server directory.',inputSchema=dict(type='object',properties=dict(text=dict(type='string')),required=['text'],additionalProperties=False)),
            dict(name='wait',description='A cancellation test.',inputSchema=dict(type='object',properties={})),
            dict(name='fail',description='Return a tool-level error.',inputSchema=dict(type='object',properties={}))])
    elif method=='tools/call':
        name=args['name'];values=args.get('arguments',{})
        if name=='wait':time.sleep(10)
        if name=='write_note':Path('mcp-note.txt').write_text(values['text'],encoding='utf-8')
        result=dict(content=[dict(type='text',text=values.get('text','ok'))],isError=name=='fail')
    elif method=='ping':result={}
    else:error=dict(code=-32601,message='unknown method')
    if modern:result['resultType']='complete'
    print(json.dumps(dict(jsonrpc='2.0',id=ident,**(dict(error=error) if error else dict(result=result)))),flush=True)
