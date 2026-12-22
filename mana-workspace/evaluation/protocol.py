"""Strict v1 protocol; paths resolve relative to the protocol, never cwd."""
import copy
import hashlib
import json
import math
from pathlib import Path
from mana_engine.api import resolve_spec


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def fields(value, allowed, label):
    if not isinstance(value, dict) or set(value)-set(allowed):
        raise ValueError('unknown or invalid fields in ' + label)


def integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('invalid ' + label)
    return value


def validate_case(row):
    fields(row, ('id', 'category', 'kind', 'messages', 'max_tokens', 'metric', 'reference',
                 'text', 'target_input_tokens', 'padding_text', 'performance'), 'case')
    if not isinstance(row.get('id'), str) or not row['id'] or not isinstance(row.get('category'), str):
        raise ValueError('case requires id and category')
    row = copy.deepcopy(row)
    row.setdefault('kind', 'generate')
    if row['kind'] == 'likelihood':
        if not isinstance(row.get('text'), str) or not row['text']:
            raise ValueError('likelihood requires nonempty raw text')
        if set(row)-{'id','category','kind','text'}:
            raise ValueError('likelihood uses raw text, without chat or generation fields')
        return row
    if row['kind'] != 'generate':
        raise ValueError('unsupported case kind')
    from mana.serving.service import validate_messages
    row['messages'] = validate_messages(row.get('messages'))
    row['max_tokens'] = integer(row.get('max_tokens', 128), 1, 131072, 'max_tokens')
    if 'target_input_tokens' in row:
        integer(row['target_input_tokens'], 64, 1048576, 'target_input_tokens')
        row.setdefault('padding_text', 'This is background material about storage, scheduling and memory.\n')
        if not isinstance(row['padding_text'], str) or not row['padding_text']:
            raise ValueError('padding_text must be nonempty text')
    if 'performance' in row and type(row['performance']) is not bool:raise ValueError('performance must be boolean')
    metric, ref = row.get('metric'), row.get('reference')
    if metric is None:
        if 'reference' in row:
            raise ValueError('reference requires a metric')
    elif metric == 'exact':
        if not (isinstance(ref,str) and ref.strip() or isinstance(ref,list) and ref and all(isinstance(x,str) and x.strip() for x in ref)):
            raise ValueError('exact reference must be a string or nonempty string list')
    elif metric == 'contains_all':
        if not isinstance(ref,list) or not ref or not all(isinstance(x,str) and x for x in ref):
            raise ValueError('contains_all requires nonempty strings')
    elif metric == 'number':
        fields(ref, ('value','rtol','atol'), 'numeric reference')
        if 'value' not in ref or any(type(v) not in (int,float) or not math.isfinite(v) for v in ref.values()):
            raise ValueError('numeric reference must be finite')
        if ref.get('rtol',0)<0 or ref.get('atol',0)<0:
            raise ValueError('negative tolerance')
    elif metric == 'json':
        if 'reference' not in row:raise ValueError('JSON reference required')
        digest(ref)
    else:
        raise ValueError('unknown quality metric')
    return row


def load_protocol(path, check_files=True):
    path = Path(path).resolve()
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    fields(raw, ('schema_version','name','model','execution','suite','cases','measurement','gates'), 'protocol')
    if type(raw.get('schema_version')) is not int or raw['schema_version'] != 1:
        raise ValueError('unsupported protocol schema_version')
    if not isinstance(raw.get('name'),str) or not raw['name']:
        raise ValueError('protocol name required')
    fields(raw.get('model'), ('family','format','path','draft_path','checkpoint_id'), 'model')
    if not isinstance(raw.get('execution',{}),dict):raise ValueError('execution must be an object')
    if 'checkpoint_id' in raw['model'] and (not isinstance(raw['model']['checkpoint_id'],str) or not raw['model']['checkpoint_id'].strip()):raise ValueError('checkpoint_id must be nonempty text')
    settings = dict(raw.get('execution', {}))
    settings.setdefault('prefix_cache', False)
    model = resolve_spec({**raw['model'], 'settings':settings}, path.parent, check_files)
    measurement = dict(warmups=1, repeats=3, timeout_seconds=7200, process_limit_gib=None)
    fields(raw.get('measurement',{}), measurement, 'measurement')
    measurement.update(raw.get('measurement',{}))
    for k,lo,hi in [('warmups',0,20),('repeats',1,100),('timeout_seconds',1,172800)]:
        integer(measurement[k],lo,hi,k)
    cap = measurement['process_limit_gib']
    if cap is not None:
        integer(cap,1,4096,'process_limit_gib')
        import sys
        if sys.platform != 'win32' and not sys.platform.startswith('linux'):
            raise ValueError('process memory limits require Windows jobs or Linux cgroup v2')
    gates = dict(min_repeats=3,max_cv=.15,decode_drop=.10,ttft_increase=.15,
                 read_increase=.10,read_floor_bytes=1048576,memory_increase=.10,
                 quality_drop=0.0,ppl_increase=.02,nll_abs_tolerance=.001,require_token_match=True,
                 max_idle_gpu_utilization=20,max_idle_gpu_memory_difference_mib=256,
                 max_available_ram_difference_gib=2,require_same_model_path=True)
    fields(raw.get('gates',{}),gates,'gates')
    gates.update(raw.get('gates',{}))
    for k in ('require_token_match','require_same_model_path'):
        if type(gates[k]) is not bool:raise ValueError('invalid '+k)
    integer(gates['min_repeats'],2,100,'min_repeats')
    for k,v in gates.items():
        if k in ('min_repeats','require_token_match','require_same_model_path'):continue
        if type(v) not in (int,float) or not math.isfinite(v) or v<0:raise ValueError('invalid gate '+k)
    if ('suite' in raw) == ('cases' in raw):
        raise ValueError('provide exactly one of suite or cases')
    if 'suite' in raw:
        suite_path = (path.parent/raw['suite']).resolve()
        rows = [json.loads(line) for line in suite_path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    else:
        rows = raw['cases']
    if not isinstance(rows,list) or not rows:raise ValueError('empty suite')
    cases = [validate_case(r) for r in rows]
    if len({r['id'] for r in cases})!=len(cases):raise ValueError('duplicate case IDs')
    return dict(schema_version=1,name=raw['name'],model=model,cases=cases,measurement=measurement,
                gates=gates,suite_sha256=digest(cases),protocol_path=str(path),
                cache_scope='KV reuse as configured; expert cache warmups retained; OS file cache not flushed',
                protocol_sha256=digest(raw))
