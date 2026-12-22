"""Local weight discovery; payloads and remote checkpoint code are never loaded."""
import hashlib,json,os
import re
from urllib.parse import unquote
from pathlib import Path
from mana.layout import model_roots


INVALID_GGUF = "GGUF weights are incomplete, mixed, or unsupported. Select a complete checkpoint."
MISSING_EXPERTS = "This GGUF has no routed expert weights. Select a complete MoE checkpoint."


def _draft_key(identity):
    family = identity["family"]
    if family == "deepseek41":
        version = identity["version"]
        return "DeepSeek-V4.1-Flash-" + version if version in ("1017", "1214") else None
    if family == "qwen":
        return {8: "Qwen4-35B-A3B", 10: "Qwen3.8-Flash-Next"}.get(identity["route_width"])
    if family == "gpt-oss":
        return "gpt-oss-120b" if identity.get("eagle_target") else None
    return {"glm": "GLM-5.3-Flash", "mimo": "MiMo-V2.6-Flash-RL", "deepseek": "DeepSeek-V4-Flash",
            "minimax": "MiniMax-M2.7"}.get(family)


def inspect_gguf(folder, family):
    from mana_engine.api import detect_model
    try:
        result = detect_model(folder)
        if result['format'] != 'gguf' or result['family'] != family:
            raise ValueError("Unexpected model family")
        return result['context_limit'], '', result['native_profile'], _draft_key(result)
    except (ValueError, OSError, RuntimeError) as exc:
        note = MISSING_EXPERTS if str(exc) == 'no routed expert weights' else INVALID_GGUF
        return None, note, None, None


def _source(files):
    """Display download provenance only when all weight receipts agree."""
    from .library import CATALOG
    origin = None
    for path in files:
        receipt = path.with_name(path.name+".verified.json")
        try:
            if receipt.stat().st_size > 65536:
                return {}
            row = json.loads(receipt.read_text("utf8"))
            stat = path.stat()
            if (row["size"] != stat.st_size or row["mtime_ns"] != stat.st_mtime_ns or
                    not re.fullmatch("[a-f0-9]{64}", row["sha256"]) or row["expected_sha256"] != row["sha256"]):
                return {}
            match = re.fullmatch(r"https://huggingface[.]co/([\w.-]+/[\w.-]+)/resolve/([0-9a-f]{40})/(.+)", row["url"])
            if not match or unquote(match[3]).split("/")[-1] != path.name:
                return {}
            if origin and origin != match.groups()[:2]:
                return {}
            origin = match.groups()[:2]
        except (KeyError, ValueError, OSError, TypeError):
            return {}
    if not origin:
        return {}
    repo, revision = origin
    return dict(repo=repo, revision=revision, catalog=any(
        m["repo"] == repo and m.get("revision", revision) == revision for m in CATALOG))


def context_ceiling(model):
    limits=[1048576]
    if model.get('capabilities',{}).get('backend')=='deepseek-native':limits.append(8192)
    if type(model.get('context_limit')) is int and model['context_limit']>0:limits.append(model['context_limit'])
    return min(limits)

def target_gguf(path):
    return not path.name.lower().startswith(('mtp-', 'dspark-', 'mmproj-', 'eagle3-', 'dflash-'))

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
    candidates=[]
    for container in children:
        if container.name.lower() in ('mtp','mmproj','dspark','eagle3','dflash'):
            continue
        if weight_folder(container, targets_only=True):
            label = parent.name+'/'+container.name if quant_folder(container) else container.name
            candidates.append((container,label))
            continue
        try:
            variants=sorted(p for p in container.iterdir() if not p.name.startswith('.') and p.is_dir()
                            and p.name.lower() not in ('mtp','mmproj','dspark','eagle3','dflash')
                            and weight_folder(p, targets_only=True))
        except OSError:
            continue
        if len(variants)==1 and not any(variants[0].glob('*.safetensors')) and not (variants[0]/'qwen.json').exists():
            # Retain stable IDs for existing library/model/quant GGUF installations.
            candidates.append((container,container.name))
        else:
            candidates.extend((v,container.name+'/'+v.name) for v in variants)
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
            from mana_engine.api import GGUF_FAMILIES, HF_FAMILIES, gguf_architecture, detect_model
            families=(('deepseek-v4.1','deepseek41'),('deepseek-v4','deepseek'),
                ('gpt-oss','gpt-oss'),('minimax','minimax'),('mimo','mimo'),('glm','glm'),('qwen','qwen'))
            family=next((family for marker,family in families if marker in low),None)
            if not family:
                weights=' '.join(p.name.lower() for p in folder.glob('*.gguf') if target_gguf(p))
                family=next((family for marker,family in families if marker in weights),None)
            path=str(folder.resolve())
            # Preserve Windows IDs. Linux paths can differ by case.
            ident=hashlib.sha256((path.lower() if os.name == "nt" else path).encode()).hexdigest()[:16]
            gguf=[p for pattern in ('*.gguf','*/*.gguf') for p in folder.glob(pattern)
                  if p.parent.name.lower() not in ('mtp','mmproj','dspark','eagle3','dflash') and not p.parent.name.startswith('.')
                  and target_gguf(p)]
            safe=list(folder.glob('*.safetensors'));packed=(folder/'qwen.json').is_file()
            if not (gguf or safe or packed):continue
            configs=[]
            if not gguf:
                try:
                    for cfg in ('config.json','original-config.json'):
                        if (folder/cfg).is_file():
                            if (folder/cfg).stat().st_size > 16 << 20:continue
                            c=json.loads((folder/cfg).read_text(encoding='utf-8-sig'))
                            if isinstance(c,dict):configs.append(c)
                except (OSError,ValueError,RecursionError):
                    configs=[]
            architecture=None
            if gguf:
                try:
                    architecture=gguf_architecture(folder)
                except (OSError,ValueError,RuntimeError,RecursionError):
                    pass
                if architecture:
                    family=GGUF_FAMILIES.get(architecture,'unknown')
            elif configs:
                architecture=configs[0].get('model_type')
                if isinstance(architecture,str):
                    family=HF_FAMILIES.get(architecture,'unknown')
                else:
                    architecture=None
            if (folder.name.lower() in ('mtp','mmproj','dspark','eagle3','dflash') or
                    architecture == 'dflash' or (not architecture or family=='unknown') and
                    any(low.startswith(k) for k in ('eagle3-', 'dflash-', 'dspark-', 'mtp-', 'mmproj-'))):
                continue
            family=family or 'unknown'
            # A single-variant model can also be selected by its quantization directory.
            weight_dirs={p.parent.resolve() for p in gguf}
            key=next(iter(weight_dirs)) if len(weight_dirs)==1 and not safe and not packed else folder.resolve()
            if key in seen:continue
            seen.add(key)
            fmt='gguf' if gguf else 'native-pack' if packed else 'safetensors'
            available=fmt!='native-pack';note='';profile=None;identity={};checkpoint=None
            from mana_engine.api import resolve_import
            kind=prepared=None
            if fmt=='safetensors':
                try:
                    identity=detect_model(folder)
                    kind=identity['prepare_kind']
                    checkpoint=_draft_key(identity)
                except (ValueError,OSError,RuntimeError):
                    available=False
                    note='Incomplete or unsupported Safetensors checkpoint'
            if kind:
                try:
                    prepared = resolve_import(folder)
                except (ValueError, OSError, KeyError) as exc:
                    note = str(exc)
                if prepared:
                    _, issue, profile, prepared_key = inspect_gguf(Path(prepared['output']), family)
                    if issue or prepared_key != checkpoint:
                        available, note = False, issue or 'Prepared model architecture mismatch'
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
            if family=='unknown':
                available=False
                note='Unsupported model architecture'
            compatible=available or bool(kind and not prepared)
            key=checkpoint if compatible else None
            auxiliary, draft_file = discover_draft(key or '', family, fmt, target, library, search_roots)
            source=_source(gguf or safe) if compatible else {}
            status=('unsupported' if not compatible else
                    'catalog' if source.get('catalog') else 'compatible')
            speculative=draft_file is not None
            result.append(dict(id=ident,name=name,family=family,path=path,format=fmt,bytes=local_bytes(folder),
                drive=folder.drive,architecture=architecture,checkpoint=checkpoint,compatibility=status,
                source=source,available=available,note=note,native_profile=profile,
                prepare_kind=kind,prepared=bool(prepared),auxiliary=auxiliary,
                speculative=speculative,speculative_default=False,draft_path=str(draft_file) if draft_file else None,
                context_limit=limit,sampling=['greedy']))
    from mana_engine.api import capabilities
    from mana_engine.dependencies import check_entry, missing, model_target
    old_ids = [hashlib.sha256(row["path"].lower().encode()).hexdigest()[:16] for row in result]
    for entry, old_id in zip(result, old_ids):
        if entry["id"] != old_id and old_ids.count(old_id) == 1:
            entry["legacy_id"] = old_id
        if entry['family']=='unknown':
            entry['capabilities']={}
            continue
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
        except (ValueError, OSError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
            entry.update(available=False,note=str(exc))
    return result
