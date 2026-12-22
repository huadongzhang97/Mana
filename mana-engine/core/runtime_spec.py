"""Shared, lightweight execution contract for Studio, CLI and experiments."""
import math
from pathlib import Path
from mana_engine.layout import _platform_path
from mana_engine.protocols import native_protocol


def validate_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError('settings must be an object')
    result = dict(context=8192, cpu_threads=16, ram_gib=None, gpu_gib=None,
                  prefix_cache=True, speculative=False, reproducible=False, gpu_mode='single')
    if set(settings) - set(result):
        raise ValueError('unknown resource settings: ' + ', '.join(sorted(set(settings)-set(result))))
    result.update(settings)
    if result['gpu_mode'] not in ('single','layer'):
        raise ValueError('GPU mode must be single or layer.')
    if result['gpu_mode']=='layer' and (result['speculative'] or result['reproducible']):
        raise ValueError('Layer splitting requires standard, non-speculative generation.')
    for key, lo, hi in [('context', 128, 1048576), ('cpu_threads', 1, 256)]:
        if type(result[key]) is not int or not lo <= result[key] <= hi:
            raise ValueError('invalid ' + key)
    for key in ('ram_gib', 'gpu_gib'):
        value = result[key]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError('invalid ' + key)
    for key in ('prefix_cache', 'speculative', 'reproducible'):
        if type(result[key]) is not bool:
            raise ValueError('invalid ' + key)
    return result


def capabilities(spec):
    """Implementation capabilities, NOT claims of checkpoint quality validation."""
    family, fmt = spec['family'], spec['format']
    if family == 'reference' and fmt == 'reference':
        backend = 'reference'
    elif family == 'qwen' and fmt in ('native-pack','gguf','safetensors'):
        backend = 'qwen-gguf'
    elif family == 'deepseek' and fmt == 'safetensors':
        from mana_engine.backends.shared.native_import import resolve_import
        backend = 'shared-gguf' if resolve_import(spec['path']) is not None else 'deepseek-native'
    elif family == 'deepseek41' and fmt == 'gguf':
        backend = 'deepseek41-native'
    elif family in ('gpt-oss', 'minimax', 'mimo', 'glm') and fmt == 'safetensors':
        backend = 'hf-native'
    elif family in ('deepseek', 'gpt-oss', 'minimax', 'mimo', 'glm') and fmt == 'gguf':
        backend = 'shared-gguf'
    else:
        raise ValueError('unsupported model family or checkpoint format')
    agent_timeout=7200 if family=='glm' and fmt=='safetensors' else 3600 if backend=='minimax-native' or family in ('minimax','mimo') and fmt=='safetensors' else 900
    mtp = (backend == "qwen-gguf" or
           (backend == "shared-gguf" and family in ("deepseek", "mimo", "glm"))) and bool(spec.get("draft_path"))
    external = external_draft(spec)
    return dict(backend=backend, generation=True, agent_timeout_seconds=agent_timeout, agent_tools=backend!='reference', agent_protocol=native_protocol(family), max_output_tokens=4096 if backend in ('qwen-gguf','deepseek41-native','shared-gguf') else 8192, sampling=['greedy'], reproducible=False,
                likelihood=backend in ('reference', 'hf-native'),
                likelihood_mode='teacher-forced single-token forward; separate from generation timing',
                cpu_gpu_split=backend in ('qwen-gguf','deepseek-native', 'deepseek41-native', 'minimax-native', 'hf-native','shared-gguf'),
                device_routing=backend not in ('reference',),
                ssd_paging=True,
                speculative=backend=='deepseek41-native' or mtp or bool(external and spec.get('draft_path')),
                prefix_cache=backend not in ('reference','deepseek-native'),
                validation_scope='adapter capability only; checkpoint results belong to experiment receipts')


def external_draft(spec):
    return {("gpt-oss","safetensors"): "EAGLE3", ("minimax","gguf"): "DFlash"}.get(
        (spec.get("family"), spec.get("format")))


def resolve_spec(spec, base=None, check_files=True):
    if isinstance(spec, dict) and 'path' in spec and 'auto' in (spec.get('family'), spec.get('format')):
        from .recognition import detect_model
        path = _platform_path(spec['path'])
        identity = detect_model(path if path.is_absolute() else Path(base or '.')/path)
        for key in ('family', 'format'):
            if spec.get(key, 'auto') not in ('auto', identity[key]):
                raise ValueError("Selected model does not match its metadata")
        spec = dict(spec, family=identity['family'], format=identity['format'],
                    native_profile=identity['native_profile'])
    if not isinstance(spec, dict) or not {'family', 'format', 'path'} <= spec.keys():
        raise ValueError('model requires family, format and path')
    if not all(isinstance(spec[k], str) and spec[k] for k in ('family', 'format', 'path')):
        raise ValueError('model identifiers must be nonempty strings')
    out = dict(spec)
    path = _platform_path(out['path'])
    out['path'] = str((path if path.is_absolute() else Path(base or '.')/path).resolve())
    if out.get('draft_path'):
        draft=_platform_path(out['draft_path'])
        out['draft_path']=str((draft if draft.is_absolute() else Path(base or '.')/draft).resolve())
    out['settings'] = validate_settings(out.get('settings', {}))
    caps = capabilities(out)
    if out['settings']['gpu_mode']=='layer' and out['format']!='gguf':
        raise ValueError('Layer splitting requires a local GGUF model.')
    if out['settings']['reproducible']:
        if not caps['reproducible']:
            raise ValueError('deterministic placement is not yet qualified for this independent execution path')
        if out['settings']['ram_gib'] is None or out['settings']['gpu_gib'] is None:
            raise ValueError('reproducible execution requires explicit RAM/GPU expert budgets')
        if out['settings']['speculative'] or out['settings']['prefix_cache']:
            raise ValueError('reproducible execution requires speculative=false and prefix_cache=false')

    if check_files and not Path(out['path']).is_dir():
        raise ValueError('model directory does not exist: ' + out['path'])
    if out['settings']['speculative'] and not caps['speculative']:
        raise ValueError('speculative decoding is not supported by this execution path')
    if caps['backend'] == 'deepseek41-native' and out['settings']['speculative']:
        if not out.get('draft_path') or (check_files and not Path(out['draft_path']).is_file()):
            raise ValueError('DSpark requires an existing draft_path')
    draft = external_draft(out) if out["settings"]["speculative"] else None
    if draft:
        if draft == "DFlash":
            if "context" not in spec.get("settings", {}):
                out["settings"]["context"] = 2048
            if out["settings"]["context"] > 2048:
                raise ValueError("DFlash supports up to 2048 tokens including output.")
            out["settings"]["prefix_cache"] = False
            caps["prefix_cache"] = False
        if check_files:
            from mana_engine.api import validate_draft
            validate_draft(out["path"],out["family"],out["draft_path"])
    elif caps['backend'] in ('qwen-gguf','shared-gguf') and out['settings']['speculative'] and check_files and not Path(out['draft_path']).is_file():
        raise ValueError('MTP requires an existing draft_path')
    if caps['backend'] == 'deepseek-native' and out['settings']['context'] > 8192:
        raise ValueError('Independent DeepSeek V4 safetensors currently supports up to 8192; use the project GGUF path for larger contexts')
    if not caps['prefix_cache'] and caps['backend']!='reference':
        if draft != 'DFlash' and spec.get('settings',{}).get('prefix_cache',False):raise ValueError('prefix reuse is not supported by this execution path')
        out['settings']['prefix_cache']=False
    if caps['backend'] == 'reference' and out['settings']['prefix_cache']:
        raise ValueError('reference engine has no prefix reuse; set prefix_cache=false')
    out['capabilities'] = caps
    return out
