"""Local weight discovery; payloads and remote checkpoint code are never loaded."""
import hashlib,json,os
from functools import lru_cache
from pathlib import Path
from mana.layout import model_roots


INVALID_GGUF = "GGUF weights are incomplete, mixed, or unsupported. Select a complete checkpoint."
MISSING_EXPERTS = "This GGUF has no routed expert weights. Select a complete MoE checkpoint."


@lru_cache(maxsize=256)
def _gguf_status(root, family, file_revisions):
    # Cache the verdict and context length. Discard the index and tensor metadata.
    from mana_engine.api import select_profile, gguf_index
    try:
        index = gguf_index(root, family)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, MISSING_EXPERTS if str(exc) == 'no routed expert weights' else INVALID_GGUF, None, None
    try:
        profile = select_profile(index, family)
    except ValueError as exc:
        return None, str(exc), None, None
    # Use the actual GGUF revision for DSpark, even if the folder was renamed.
    checkpoint = None
    if family == 'deepseek41' and index.meta.get('general.version'):
        checkpoint = f"{index.meta.get('general.basename', '')}-{index.meta['general.version']}"
    return index.config.get('context_length'), '', profile, checkpoint


def inspect_gguf(folder, family):
    from mana_engine.api import locate_shards

    try:
        root, shards = locate_shards(folder)
        file_revisions = []
        for shard in shards:
            stat = shard.stat()
            file_revisions.append((shard.name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    except (OSError, ValueError):
        return None, INVALID_GGUF, None, None
    return _gguf_status(root, family, tuple(file_revisions))


def context_ceiling(model):
    limits=[1048576]
    if model.get('capabilities',{}).get('backend')=='deepseek-native':limits.append(8192)
    if type(model.get('context_limit')) is int and model['context_limit']>0:limits.append(model['context_limit'])
    return min(limits)

def target_gguf(path):
    return not path.name.lower().startswith(('mtp-', 'dspark-', 'mmproj-'))

def weight_folder(folder, *, targets_only=False):
    return ((folder/'qwen.json').is_file() or any(not targets_only or target_gguf(p) for p in folder.glob('*.gguf'))
            or next(folder.glob('*.safetensors'),None) is not None)

def quant_folder(folder):
    return folder.name.upper().startswith(('UD-', 'IQ', 'Q2_', 'Q3_', 'Q4_', 'Q5_', 'Q6_', 'Q8_', 'MXFP', 'BF16', 'FP8', 'F16'))

def model_candidates(parent):
    if weight_folder(parent, targets_only=True):
        label=parent.parent.name+'/'+parent.name if quant_folder(parent) else parent.name
        return [(parent,label)]
    children=sorted(p for p in parent.iterdir() if not p.name.startswith('.') and p.is_dir())
    if any(quant_folder(p) and weight_folder(p, targets_only=True) for p in children):
        containers=[parent]
    else:
        containers=children
    candidates=[]
    for container in containers:
        variants=sorted({p.parent for p in container.glob('*/*.gguf') if
            target_gguf(p) and not p.parent.name.startswith('.') and p.parent.name.lower() not in ('mtp','mmproj','dspark')})
        if len(variants)>1 and not any(target_gguf(p) for p in container.glob('*.gguf')):
            candidates.extend((v,container.name+'/'+v.name) for v in variants)
        else:candidates.append((container,container.name))
    return candidates

def local_bytes(folder):
    total=0
    for root,dirs,files in os.walk(folder):
        dirs[:]=[d for d in dirs if not d.startswith('.') and not (Path(root)/d).is_symlink()]
        for name in files:
            p=Path(root)/name
            if not p.is_symlink():total+=p.stat().st_size
    return total

def discover(roots=None):
    result=[];seen=set()
    search_roots=[Path(p) for p in (model_roots() if roots is None else roots)]
    if not search_roots:return []
    for root in search_roots:
        parent=Path(root)
        if not parent.is_dir():continue
        try:candidates=model_candidates(parent)
        except OSError:continue
        for folder,name in candidates:
            low=name.lower()
            if any(marker in low for marker in ('kimi','engram','exl3','dspark','eagle','dflash')):continue
            families=(('deepseek-v4.1','deepseek41'),('deepseek-v4','deepseek'),
                ('gpt-oss','gpt-oss'),('minimax','minimax'),('mimo','mimo'),('glm','glm'),('qwen','qwen'))
            family=next((family for marker,family in families if marker in low),None)
            if not family:
                weights=' '.join(p.name.lower() for p in folder.glob('*.gguf') if target_gguf(p))
                family=next((family for marker,family in families if marker in weights),None)
            if not family:continue
            path=str(folder.resolve())
            # Preserve Windows IDs. Linux paths can differ by case.
            ident=hashlib.sha256((path.lower() if os.name == "nt" else path).encode()).hexdigest()[:16]
            gguf=[p for pattern in ('*.gguf','*/*.gguf') for p in folder.glob(pattern)
                  if p.parent.name.lower() not in ('mtp','mmproj','dspark') and not p.parent.name.startswith('.')
                  and target_gguf(p)]
            safe=list(folder.glob('*.safetensors'));packed=(folder/'qwen.json').is_file()
            if not (gguf or safe or packed):continue
            configs=[]
            try:
                for cfg in ('config.json','original-config.json'):
                    if (folder/cfg).is_file():
                        configs.append(json.loads((folder/cfg).read_text(encoding='utf-8-sig')))
                if any(not isinstance(c,dict) for c in configs):continue
            except (OSError,UnicodeError,json.JSONDecodeError):continue
            # A single-variant model can also be selected by its quantization directory.
            weight_dirs={p.parent.resolve() for p in gguf}
            key=next(iter(weight_dirs)) if len(weight_dirs)==1 and not safe and not packed else folder.resolve()
            if key in seen:continue
            seen.add(key)
            fmt='gguf' if gguf else 'native-pack' if packed else 'safetensors'
            available=True;note='';profile=None
            from mana_engine.api import preparation_kind, resolve_import
            kind = preparation_kind(configs[0]) if fmt == 'safetensors' and configs else None
            prepared = None
            if kind:
                try:
                    prepared = resolve_import(folder)
                except (ValueError, OSError, KeyError) as exc:
                    note = str(exc)
                if prepared:
                    _, issue, profile, _ = inspect_gguf(Path(prepared['output']), family)
                    if issue:
                        available, note = False, issue
            if family == 'qwen' and not gguf and not prepared:
                available = False
                note = note or ('Preparation required' if kind else 'Unsupported Qwen checkpoint')
            library=folder.parents[1] if '/' in name else folder.parent
            draft_file=None
            limit=None
            for c in configs:
                text_config=c.get('text_config') or c
                if isinstance(text_config,dict):
                    length=text_config.get('max_position_embeddings')
                    if type(length) is int and length>0:
                        limit=length
                        break
            checkpoint = None
            if gguf:
                gguf_limit, issue, profile, checkpoint = inspect_gguf(folder, family)
                limit = gguf_limit or limit
                if issue:
                    available, note = False, issue
            if limit is None and (folder/'tokenizer_config.json').is_file():
                try:
                    length=json.loads((folder/'tokenizer_config.json').read_text(encoding='utf-8-sig')).get('model_max_length')
                    if type(length) is int and 128<=length<2**31:limit=length
                except (AttributeError,OSError,ValueError):pass
            from .auxiliary import discover_draft
            target = Path(prepared['output']) if prepared else (folder if gguf or family == 'gpt-oss' else None)
            auxiliary, draft_file = discover_draft(checkpoint or name, family, fmt, target, library, search_roots)
            speculative=draft_file is not None
            result.append(dict(id=ident,name=name,family=family,path=path,format=fmt,bytes=local_bytes(folder),
                drive=folder.drive,available=available,note=note,native_profile=profile,
                prepare_kind=kind,prepared=bool(prepared),auxiliary=auxiliary,
                speculative=speculative,speculative_default=False,draft_path=str(draft_file) if draft_file else None,
                context_limit=limit,sampling=['greedy']))
    from mana_engine.api import capabilities
    from mana_engine.dependencies import check_entry, missing, model_target
    old_ids = [hashlib.sha256(row["path"].lower().encode()).hexdigest()[:16] for row in result]
    for entry, old_id in zip(result, old_ids):
        if entry["id"] != old_id and old_ids.count(old_id) == 1:
            entry["legacy_id"] = old_id
        try:
            entry['capabilities']=capabilities(entry)
            check_entry(entry)
            aux = entry.get("auxiliary") or {}
            if entry.get("speculative") and aux.get("kind") in ("EAGLE3", "DFlash"):
                parts = model_target(dict(entry, settings={"speculative":True}))
                missing_parts = list(missing(parts))
                if missing_parts:
                    aux["missing_dependencies"] = missing_parts
                    entry["speculative"] = False
        except (ValueError, OSError, KeyError, TypeError) as exc:
            entry.update(available=False,note=str(exc))
    return result
