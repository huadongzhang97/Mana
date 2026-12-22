"""Strict model-native tool decoding; canonical calls stay shared across executors."""
import json
import re
from .protocol import parse_calls, validate_call, _unique

from mana_engine.protocols import PROTOCOLS, native_protocol

def _blocks(text, opening, closing):
    pattern=re.escape(opening)+r'(.*?)'+re.escape(closing)
    found=list(re.finditer(pattern,text,re.S))
    if not found or len(found)>8:raise ValueError('incomplete or excessive tool calls')
    content=text[:found[0].start()].strip()
    tail=re.sub(pattern,'',text[found[0].start():],flags=re.S)
    if tail.strip():raise ValueError('malformed tool block or text after tool calls')
    return content,[m[1] for m in found]

def _arguments(name,body,pattern,definitions,dsml=False):
    schema=next((t['function']['parameters'] for t in definitions if t['function']['name']==name),None)
    if schema is None:raise ValueError('unknown or disabled tool: '+name)
    args={};cursor=0
    for m in re.finditer(pattern,body,re.S):
        if body[cursor:m.start()].strip():raise ValueError('invalid parameter framing')
        key=m[1];value=m[3] if dsml else m[2]
        if key in args:raise ValueError(f'duplicate parameter {key} for {name}')
        if key not in schema.get('properties',{}):
            raise ValueError(f'unknown parameter {key} for {name}; allowed: {", ".join(schema.get("properties",{})) or "(none)"}')
        is_string=schema['properties'][key].get('type')=='string'
        if dsml and (m[2]=='true')!=is_string:raise ValueError('DSML string flag conflicts with argument schema')
        # Native MiniMax/GLM/DSML templates place literal string values between
        # tags; never HTML-unescape or strip code indentation/newlines here.
        if not is_string:value=json.loads(value,object_pairs_hook=_unique)
        args[key]=value;cursor=m.end()
    if body[cursor:].strip():raise ValueError('incomplete parameter')
    return validate_call(name,args,definitions)

def parse_native(text,definitions,protocol):
    if protocol in ('native','mimo'):return parse_calls(text,definitions,framing_newlines=protocol=='native')
    if protocol=='glm':
        if '<tool_call' not in text and '</tool_call' not in text and '<arg_' not in text:return text.strip(),[]
        content,blocks=_blocks(text,'<tool_call>','</tool_call>')
        calls=[]
        for body in blocks:
            match=re.fullmatch(r'\s*([A-Za-z_][A-Za-z_0-9.-]*)\s*(.*?)\s*',body,re.S)
            if not match:raise ValueError('invalid GLM function')
            calls.append(_arguments(match[1],match[2],r'<arg_key>([^<>]+)</arg_key>\s*<arg_value>(.*?)</arg_value>',definitions))
    elif protocol in ('dsml','dsml41','minimax'):
        dsml=protocol!='minimax'
        prefix='｜DSML｜ ' if protocol=='dsml41' else '｜DSML｜' if dsml else ''
        block='calls' if protocol=='dsml41' else 'tool_calls' if dsml else 'minimax:tool_call'
        markers=('｜DSML｜',) if dsml else ('<minimax:', '</minimax:', '<invoke', '</invoke', '<parameter', '</parameter')
        if not any(marker in text for marker in markers):return text.strip(),[]
        content,blocks=_blocks(text,'<'+(prefix if dsml else '')+block+'>','</'+(prefix if dsml else '')+block+'>')
        calls=[]
        for body in blocks:
            cursor=0
            pattern='<'+re.escape(prefix)+r'invoke name="([^"<>]+)">\s*(.*?)\s*</'+re.escape(prefix)+'invoke>'
            for m in re.finditer(pattern,body,re.S):
                if body[cursor:m.start()].strip():raise ValueError('invalid invoke framing')
                param='<'+re.escape(prefix)+r'parameter name="([^"<>]+)"'+(r' string="(true|false)"' if dsml else '')+r'>(.*?)</'+re.escape(prefix)+'parameter>'
                calls.append(_arguments(m[1],m[2],param,definitions,dsml))
                cursor=m.end()
            if body[cursor:].strip():raise ValueError('incomplete invoke')
        if not calls:raise ValueError('empty tool block')
    else:raise ValueError('unsupported native tool protocol: '+protocol)
    if len(calls)>8:raise ValueError('excessive tool calls')
    if any(x in content for x in ('<tool_call','<minimax:tool_call','｜DSML｜','<invoke','<arg_')):
        raise ValueError('malformed tool preamble')
    return content,calls

def parse_response(text,definitions,protocol=None):
    if protocol in ('json','harmony'):
        from .adapters import parse_json_response
        return parse_json_response(text,definitions)
    return parse_native(text,definitions,protocol or 'native')


def native_messages(messages,protocol):
    """Bind results to IDs, including templates that represent calls sequentially."""
    if not any(m.get('tool_calls') for m in messages):return messages
    rows=[];i=0
    while i<len(messages):
        message=messages[i];calls=message.get('tool_calls',[]) if message['role']=='assistant' else []
        if not calls:
            rows.append(message);i+=1;continue
        j=i+1;results={}
        while j<len(messages) and messages[j]['role']=='tool':
            row=messages[j];ident=row.get('tool_call_id')
            if ident in results:raise ValueError('duplicate tool result ID')
            results[ident]=row;j+=1
        ids=[c['id'] for c in calls]
        if len(set(ids))!=len(ids) or set(ids)!=set(results):raise ValueError('missing or unmatched native tool results')
        if protocol=='harmony':
            # Published Harmony templates only render tool_calls[0] and infer
            # each result's speaker from the preceding assistant call.
            for k,c in enumerate(calls):
                row=dict(message,tool_calls=[c],content=message.get('content','') if k==0 else '')
                reasoning=message.get('reasoning_content','') if k==0 else ''
                row.pop('reasoning_content',None)
                if reasoning:
                    row['thinking']=reasoning+('\n'+row['content'] if row['content'] else '')
                    row['content']=''
                rows.extend([row,dict(results[c['id']],name=c['function']['name'])])
        else:
            rows.append(message)
            rows.extend(dict(results[c['id']],name=c['function']['name']) for c in calls)
        i=j
    return rows
