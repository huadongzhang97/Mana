"""Qwen tool protocol, validated completely before any tool is executed."""
import json
import math
import re
import uuid


def function(name, description, properties, required):
    return dict(type='function', function=dict(name=name, description=description,
        parameters=dict(type='object', properties=properties, required=required, additionalProperties=False)))


STRING = dict(type='string')
INTEGER = dict(type='integer')
BOOLEAN = dict(type='boolean')
TOOLS = [
    function('list_files', 'List a workspace directory. Paths are relative to the workspace.',
             dict(path=STRING), []),
    function('read_file', 'Read UTF-8 file text without inserted line numbers (CRLF normalized to LF). start_line is 1-based; max_lines must be 1..400.',
             dict(path=STRING, start_line=INTEGER, max_lines=INTEGER), ['path']),
    function('search_files', 'Find literal text in workspace text files; no regex. Results are bounded.',
             dict(query=STRING, path=STRING), ['query']),
    function('replace_text', 'Replace exactly one occurrence in an existing UTF-8 file. Read it first. '
             'old_text must match exactly, including whitespace; no line-number prefixes.',
             dict(path=STRING, old_text=STRING, new_text=STRING), ['path', 'old_text', 'new_text']),
    function('create_file', 'Create a new UTF-8 file; refuses to overwrite an existing file.',
             dict(path=STRING, content=STRING), ['path', 'content']),
    function('create_sqlite_database', 'Build a new SQLite file atomically. Import each named UTF-8 CSV (up to 1 MiB each) as a table named after its file with the original header. Supply all requested views as SELECT queries. In a view, calendar_days(table.column) is the inclusive date span of the entire source table. Use it for a confirmed whole-period daily denominator. Returns stored schema, counts and view samples.',
             dict(path=STRING, files=dict(type='array',items=STRING), decimal_places=INTEGER,
                  views=dict(type='array',items=dict(type='object',properties=dict(name=STRING,query=STRING),
                             required=['name','query'],additionalProperties=False))), ['path','files']),
    function('run_command', 'Run a named, preconfigured command. No shell strings or extra arguments.',
             dict(name=STRING), ['name']),
    function('update_plan', 'Create or update task steps. Status: pending, in_progress, completed.',
             dict(steps=dict(type='array',items=dict(type='object',properties=dict(step=STRING,status=dict(type='string',enum=['pending','in_progress','completed'])),required=['step','status'],additionalProperties=False))), ['steps']),
    function('ask_user', 'Ask for missing information; the task pauses until the user replies.', dict(question=STRING), ['question']),
    function('remember', 'Save concise notes for later turns in this session, replacing earlier notes.',dict(text=STRING),['text']),
    function('exec_command', 'Run an executable with arguments after approval. When correcting a failed ad hoc command, pass its returned retry_of ID after inspecting the failure and current state.',
             dict(argv=dict(type='array',items=STRING),cwd=STRING,retry_of=STRING),['argv']),
    function('delete_file', 'Delete one previously read file; original contents are backed up. Never recursive.',dict(path=STRING),['path']),
    function('fetch_url', 'Read a public HTTPS text page from an explicitly configured domain.',dict(url=STRING),['url']),

]


def tool_definitions(read_only=False, commands=None, extended=False, allow_exec=False, network_domains=None):
    return [t for t in TOOLS if (extended or t['function']['name'] in ('list_files','read_file','search_files','replace_text','create_file','run_command'))
            and (allow_exec or t['function']['name'] != 'exec_command')
            and (network_domains or t['function']['name'] != 'fetch_url')
            and not (read_only and t['function']['name'] in ('replace_text', 'create_file', 'create_sqlite_database', 'delete_file', 'exec_command', 'run_command'))
            and not (not commands and t['function']['name'] == 'run_command')]


def validate_call(name, arguments, definitions):
    schema = next((t['function']['parameters'] for t in definitions if t['function']['name'] == name), None)
    if schema is None:
        raise ValueError('unknown or disabled tool: ' + str(name))
    if not isinstance(arguments, dict) or set(arguments) - set(schema.get('properties',{})):
        raise ValueError('unknown tool arguments')
    if set(schema.get('required',[])) - set(arguments):
        raise ValueError('missing required tool arguments')
    validate_value(arguments, schema)
    return dict(id='call_' + uuid.uuid4().hex, type='function', function=dict(name=name, arguments=arguments))


def validate_value(value,schema,depth=0):
    if depth>12:raise ValueError('arguments too deeply nested')
    kind=schema.get('type','object')
    types={'string':str,'integer':int,'boolean':bool,'array':list,'object':dict,'number':(int,float)}
    expected=types.get(kind)
    if expected is None or type(value) not in (expected if isinstance(expected,tuple) else (expected,)):
        raise ValueError('invalid argument type: '+kind)
    if kind=='number' and not math.isfinite(value):raise ValueError('number must be finite')
    if 'enum' in schema and value not in schema['enum']:raise ValueError('invalid enum argument')
    if isinstance(value,str) and len(value)>1024*1024:raise ValueError('argument too large')
    if kind=='array':
        if len(value)>100:raise ValueError('too many items')
        for x in value:validate_value(x,schema.get('items',dict(type='string')),depth+1)
    if kind=='object':
        props=schema.get('properties',{})
        if set(schema.get('required',[]))-set(value):raise ValueError('missing required arguments')
        if set(value)-set(props):raise ValueError('unknown arguments')
        for k,v in value.items():validate_value(v,props[k],depth+1)


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError('duplicate key: ' + key)
        value[key] = item
    return value


def parse_calls(text, definitions, *, framing_newlines=True):
    """Accept published Qwen XML or JSON tool blocks; reject incomplete/ambiguous calls."""
    if '<tool_call' not in text and '</tool_call' not in text and '<function=' not in text:
        return text.strip(), []
    blocks = list(re.finditer(r'<tool_call>\s*(.*?)\s*</tool_call>', text, re.S))
    if not blocks or len(blocks) > 8:
        raise ValueError('incomplete or excessive tool calls')
    content = text[:blocks[0].start()].strip()
    remainder = text[blocks[0].start():]
    remainder = re.sub(r'<tool_call>\s*.*?\s*</tool_call>', '', remainder, flags=re.S)
    if remainder.strip() or '<tool_call' in content or '<function=' in content:
        raise ValueError('malformed tool block or text after tool calls')
    calls = []
    for block in blocks:
        body = block.group(1)
        if body.startswith('{'):
            value = json.loads(body, object_pairs_hook=_unique)
            if not isinstance(value, dict) or set(value) != {'name', 'arguments'}:
                raise ValueError('tool JSON requires name and arguments')
            calls.append(validate_call(value['name'], value['arguments'], definitions))
            continue
        match = re.fullmatch(r'<function=([A-Za-z_][A-Za-z_0-9]*)>\s*(.*?)\s*</function>', body, re.S)
        if not match:
            raise ValueError('invalid function block')
        name, parameters = match.groups()
        schema = next((t['function']['parameters'] for t in definitions if t['function']['name'] == name), None)
        if schema is None:
            raise ValueError('unknown or disabled tool: ' + name)
        arguments = {}
        cursor = 0
        pattern = r'<parameter=([A-Za-z_][A-Za-z_0-9]*)>(.*?)</parameter>'
        for parameter in re.finditer(pattern, parameters, re.S):
            if parameters[cursor:parameter.start()].strip():
                raise ValueError('invalid parameter framing')
            key, value = parameter.groups()
            if key in arguments:
                raise ValueError(f'duplicate parameter {key} for {name}')
            if key not in schema['properties']:
                raise ValueError(f'unknown parameter {key} for {name}; allowed: {", ".join(schema["properties"]) or "(none)"}')
            # Qwen frames parameter values with newlines. MiMo uses the same
            # tag names inline, so its boundary newlines are literal file text.
            if framing_newlines:
                if value.startswith('\r\n'): value = value[2:]
                elif value.startswith('\n'): value = value[1:]
                if value.endswith('\r\n'): value = value[:-2]
                elif value.endswith('\n'): value = value[:-1]
            kind = schema['properties'][key]['type']
            if kind == 'boolean' and value.strip().lower() in ('true', 'false'):
                # Qwen may emit Python-style booleans inside its XML envelope.
                value = value.strip().lower() == 'true'
            elif kind != 'string':
                value = json.loads(value,object_pairs_hook=_unique)
            arguments[key] = value
            cursor = parameter.end()
        if parameters[cursor:].strip():
            raise ValueError('incomplete parameter')
        calls.append(validate_call(name, arguments, definitions))
    return content, calls
