"""Supported Chat Completions tool schema; returns calls, never executes local tools."""
import json
import re
from .protocol import validate_value


def validate_tools(tools):
    if not isinstance(tools,list) or not 1<=len(tools)<=64:raise ValueError('tools must contain 1..64 functions')
    clean=[];names=set()
    def schema(s,depth=0):
        if not isinstance(s,dict) or depth>12 or set(s)-{'type','properties','required','additionalProperties','items','enum','description'}:
            raise ValueError('unsupported tool JSON schema feature')
        kind=s.get('type')
        if kind not in ('string','integer','number','boolean','object','array'):raise ValueError('unsupported schema type')
        if kind=='object':
            props=s.get('properties',{});required=s.get('required',[])
            if not isinstance(props,dict) or not isinstance(required,list) or any(not isinstance(k,str) for k in required) or set(required)-set(props):
                raise ValueError('invalid object schema')
            if s.get('additionalProperties',False) is not False:raise ValueError('additionalProperties must be false')
            for child in props.values():schema(child,depth+1)
        if kind=='array':schema(s.get('items'),depth+1)
    for t in tools:
        if not isinstance(t,dict) or t.get('type')!='function' or set(t)-{'type','function'}:raise ValueError('only function tools are supported')
        f=t.get('function')
        if not isinstance(f,dict) or set(f)-{'name','description','parameters','strict'}:raise ValueError('invalid function definition')
        name=f.get('name')
        if not isinstance(name,str) or not re.fullmatch('[A-Za-z_][A-Za-z_0-9]{0,63}',name) or name in names:raise ValueError('invalid/duplicate function name')
        params=f.get('parameters',dict(type='object',properties={}))
        if not isinstance(params,dict) or params.get('type')!='object':raise ValueError('function parameters must be an object')
        schema(params);names.add(name)
        if not isinstance(f.get('description',''),str):raise ValueError('invalid description')
        if 'strict' in f and type(f['strict']) is not bool:raise ValueError('strict must be boolean')
        clean.append(dict(type='function',function=dict(name=name,description=f.get('description',''),parameters=params)))
    return clean


def validate_messages(messages):
    if not isinstance(messages,list) or not 1<=len(messages)<=4096:raise ValueError('messages must be a nonempty list')
    result=[];pending=set();known=set()
    for index,m in enumerate(messages):
        if not isinstance(m,dict):raise ValueError('invalid message')
        role=m.get('role')
        if role not in ('system','user','assistant','tool') or role=='system' and index!=0:raise ValueError('invalid message role/order')
        content=m.get('content','')
        if content is None:content=''
        if not isinstance(content,str):raise ValueError('only text messages are supported')
        row=dict(role=role,content=content)
        if role=='tool':
            ident=m.get('tool_call_id')
            if ident not in pending:raise ValueError('tool result does not match a pending call')
            pending.remove(ident);row['tool_call_id']=ident
            if m.get('name'):row['name']=m['name']
        else:
            if pending:raise ValueError('missing tool results')
            if role=='assistant' and m.get('tool_calls'):
                if not isinstance(m['tool_calls'],list):raise ValueError('tool_calls must be a list')
                calls=[]
                for c in m['tool_calls']:
                    if not isinstance(c,dict) or not isinstance(c.get('function'),dict):raise ValueError('invalid function call')
                    ident=c.get('id');f=c.get('function',{})
                    if not isinstance(ident,str) or not ident or ident in known or c.get('type')!='function':raise ValueError('invalid call ID/type')
                    args=f.get('arguments',{})
                    if isinstance(args,str):args=json.loads(args)
                    if not isinstance(args,dict) or not isinstance(f.get('name'),str):raise ValueError('invalid function call')
                    pending.add(ident);known.add(ident)
                    calls.append(dict(id=ident,type='function',function=dict(name=f['name'],arguments=args)))
                row['tool_calls']=calls
        result.append(row)
    if pending or result[-1]['role'] not in ('user','tool'):raise ValueError('last message must be user or complete tool results')
    return result


def parse_completion(generated,definitions):
    from .protocol import parse_calls
    from .native_protocols import parse_response
    from mana_engine.api import think_text
    text=think_text(generated['text'],final=True)['content']
    if generated.get('finish_reason') in ('length','max_tokens') or generated.get('output_includes_eos') is False:
        return dict(generated,text=text,finish_reason='length',tool_calls=[])
    content,calls=parse_response(text,definitions,generated.get('agent_protocol'))
    for c in calls:c['function']['arguments']=json.dumps(c['function']['arguments'],ensure_ascii=False)
    return dict(generated,text=content,tool_calls=calls,finish_reason='tool_calls' if calls else 'stop')
