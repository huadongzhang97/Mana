"""Identify native paths by model metadata. Never execute repository code."""
import json
import math
import struct
from functools import lru_cache
from pathlib import Path

GGUF_FAMILIES = {"qwen4exp": "qwen", "deepseek4": "deepseek", "deepseek41": "deepseek41",
                 "gpt-oss": "gpt-oss", "minimax-m2": "minimax", "mimo2": "mimo", "glm5-next": "glm"}
HF_FAMILIES = {"qwen4_exp": "qwen", "qwen4_moe": "qwen", "deepseek_v4": "deepseek",
               "gpt_oss": "gpt-oss", "minimax_m2": "minimax", "mimo_v2": "mimo", "glm5_next": "glm"}


def _stamp(path):
    s = path.stat()
    return path.name, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@lru_cache(maxsize=256)
def _tag(path, stamp):
    from mana_engine.adapters.minimax.gguf_weights import architecture_tag
    tag = architecture_tag(path)
    if not isinstance(tag, str) or not tag or len(tag) > 96:
        raise ValueError("Missing GGUF architecture")
    return tag


def gguf_architecture(root):
    from mana_engine.adapters.deepseek41.weights import locate_shards
    first = locate_shards(root)[1][0]
    return _tag(first, _stamp(first))


def _qwen_headers(root, mapping, text, kind):
    # The conversion path uses original tensors, not the HF inference backend.
    from mana_engine.backends.shared.hf_runtime import WIDTHS
    if text["num_experts_per_tok"] not in (8, 10) or text["num_experts"] < text["num_experts_per_tok"]:
        raise ValueError("Unsupported Qwen expert routing")
    found = set()
    expert_types = set()
    for file in sorted(set(mapping.values())):
        path = root / file
        size = path.stat().st_size
        with path.open("rb") as stream:
            length, = struct.unpack("<Q", stream.read(8))
            if not 2 <= length <= min(size-8, 64 << 20):
                raise ValueError("Invalid Safetensors header")
            tensors = json.loads(stream.read(length))
        ranges = []
        for name, t in tensors.items():
            if name == "__metadata__":
                continue
            a, b = t["data_offsets"]
            shape, dtype = t["shape"], t["dtype"]
            if (type(a) is not int or type(b) is not int or b <= a or len(shape) > 8
                    or any(type(n) is not int or not 0 < n <= 2**40 for n in shape)
                    or b-a != math.prod(shape)*WIDTHS[dtype]):
                raise ValueError("Invalid Safetensors tensor")
            ranges.append((a, b))
            if name in mapping:
                if mapping[name] != file:
                    raise ValueError("Incorrect shard for indexed tensor")
                found.add(name)
                if ".mlp.experts." in name and "scale" not in name:
                    expert_types.add(dtype)
        end = 0
        for a, b in sorted(ranges):
            if a != end:
                raise ValueError("Noncontiguous tensor ranges")
            end = b
        if end + length + 8 != size:
            raise ValueError("Truncated or mixed weights")
    expected = "F8_E4M3" if kind == "qwen-fp8" else "BF16"
    if found != set(mapping) or expert_types != {expected}:
        raise ValueError("Missing or incompatible Qwen experts")


@lru_cache(maxsize=256)
def _inspect(root, fmt, stamps):
    from mana_engine.api import gguf_index, select_profile, preparation_kind
    profile = kind = version = width = None
    eagle_target = False
    if fmt == "gguf":
        arch = gguf_architecture(root)
        family = GGUF_FAMILIES.get(arch)
        if not family:
            raise ValueError("Unsupported GGUF architecture: " + arch)
        index = gguf_index(root, family)
        profile = select_profile(index, family)
        config = index.config
        context = config.get("context_length")
        version = str(index.meta.get("general.version", ""))
        width = config["expert_used_count"]
        if index.meta.get("general.type", "model") != "model":
            raise ValueError("Expected complete model weights")
        if family != "deepseek41":
            if not 1 <= config["expert_count"] <= 4096:
                raise ValueError("Unsupported expert count")
            # A lone next-token prediction head is not a target checkpoint.
            if all(".nextn." in t.name for t in index.experts):
                raise ValueError("Draft-only GGUF")
            roles = {}
            for tensor in index.experts:
                layer = int(tensor.name.split(".")[1])
                roles.setdefault(layer, set()).add(tensor.name.split(".")[2])
            for names in roles.values():
                if "ffn_down_exps" not in names or not ("ffn_gate_up_exps" in names or
                        {"ffn_gate_exps", "ffn_up_exps"} <= names):
                    raise ValueError("Incomplete expert projections")
            layers = set(roles)
            if "block_count" in config and not all(0 <= i < config["block_count"] for i in layers):
                raise ValueError("Expert outside model layers")
    else:
        config = json.loads((root/"config.json").read_text("utf8"))
        arch = config["model_type"]
        family = HF_FAMILIES.get(arch)
        if not family:
            raise ValueError("Unsupported Safetensors model_type")
        text = config.get("text_config", config)
        width = text.get("num_experts_per_tok")
        context = text.get("max_position_embeddings")
        kind = preparation_kind(config)
        mapping = json.loads((root/"model.safetensors.index.json").read_text("utf8"))["weight_map"]
        if (not isinstance(mapping, dict) or not mapping or any(
                not isinstance(f, str) or "/" in f or "\\" in f or ":" in f or not f.endswith(".safetensors")
                or Path(f).name != f for f in mapping.values())):
            raise ValueError("Invalid shard index")
        if set(mapping.values()) != {f.name for f in root.glob("*.safetensors")}:
            raise ValueError("Missing or mixed Safetensors shards")
        if not 1 <= text["num_hidden_layers"] <= 1024:
            raise ValueError("Invalid layer count")
        if family == "qwen":
            if not kind:
                raise ValueError("Unsupported Qwen quantization")
            _qwen_headers(root, mapping, text, kind)
        elif family == "deepseek":
            if not 1 <= text["n_routed_experts"] <= 4096:
                raise ValueError("Invalid routed expert count")
            from mana_engine.adapters.deepseek.deepseek_weights import DeepSeekIndex
            DeepSeekIndex(root)
        else:
            from mana_engine.backends.shared.hf_runtime import HFIndex
            if family == "gpt-oss" and not 1 <= text["num_local_experts"] <= 4096:
                raise ValueError("Invalid local expert count")
            HFIndex(root)
            if family == "gpt-oss":
                from .external_drafts import eagle_target_matches
                eagle_target = eagle_target_matches(config)
    if width is not None and (type(width) is not int or width <= 0):
        raise ValueError("Invalid expert routing width")
    if context is not None and (type(context) is not int or context <= 0):
        raise ValueError("Invalid context length")
    return dict(family=family, format=fmt, architecture=arch, native_profile=profile,
                context_limit=context, prepare_kind=kind, route_width=width, version=version, eagle_target=eagle_target)


def detect_model(path):
    """Return a compact, header-checked identity. Cache no tensor payloads."""
    from mana_engine.adapters.deepseek41.weights import locate_shards
    root = Path(path).resolve(strict=True)
    try:
        safe = sorted(root.glob("*.safetensors")) if root.is_dir() else []
        if safe:
            if any(not p.name.lower().startswith(("mtp-", "mmproj-", "dspark-", "dflash-", "eagle3-"))
                   for p in root.glob("*.gguf")):
                raise ValueError("Separate GGUF and Safetensors variants")
            files = [root/"config.json", root/"model.safetensors.index.json", *safe]
            if files[0].stat().st_size > 16 << 20 or files[1].stat().st_size > 128 << 20:
                raise ValueError("Checkpoint metadata exceeds size limit")
            fmt = "safetensors"
        else:
            root, files = locate_shards(root)
            fmt = "gguf"
        return dict(_inspect(root, fmt, tuple(map(_stamp, files))))
    except (IndexError, KeyError, TypeError, AttributeError, OverflowError, RecursionError,
            ZeroDivisionError, struct.error) as exc:
        raise ValueError("Invalid or incomplete checkpoint metadata") from exc
