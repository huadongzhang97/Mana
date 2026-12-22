"""Opt-in draft downloads. The client never supplies URLs, revisions or paths."""
import hashlib
import struct
from functools import lru_cache
from pathlib import Path

# model -> (kind, repository, immutable revision, (remote file, bytes, SHA256)...)
DRAFTS = {
    "GLM-5.3-Flash": ("MTP", "ggml-org/GLM-5.3-Flash-GGUF", "93ae818df1f051c6ae901ca798baf5e13be654b3", (
        ("mtp-GLM-5.3-Flash-Q8_0.gguf", 9284197312, "d494f0d51ccab2199c2f3484e9a0743998083ebf32569aea0580a57946eefc86"),)),
    "DeepSeek-V4-Flash": ("MTP", "ggml-org/DeepSeek-V4-Flash-GGUF", "88782195bf893ff2d6a28902ea36a96ba708e2fb", (
        ("mtp-DeepSeek-V4-Flash-BF16.gguf", 5727568448, "245ad97fb0170d1e1ee167bc8ba083e6a776f55e2034020084783d1ba183d1df"),)),
    "Qwen4-35B-A3B": ("MTP", "unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c", (
        ("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", 2006805984, "397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89"),)),
    "Qwen3.8-Flash-Next": ("MTP", "unsloth/Qwen3.8-Flash-Next-GGUF", "f5d175de2cf7f720d45d6064019a81fcf056e986", (
        ("MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf", 4137429120, "58a47d6a216307e9b97172d5bfdc3436a8994b632f5e436b9bb6edf8951da8d1"),)),
    "MiMo-V2.6-Flash-RL": ("MTP", "ggml-org/MiMo-V2.6-Flash-RL-GGUF", "1220766716ad53d4121358d60c878fe30cd9c94c", (
        ("mtp-MiMo-V2.6-Flash-RL-Q8_0.gguf", 2383728960, "9da4e358a72704c0cff58db3d22910acab8a316bcc3ffc1ab2176a791e44b81b"),)),
    "DeepSeek-V4.1-Flash-1214": ("DSpark", "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "d84dcdef7b153330554f89c54070152486b12b8f", (
        ("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", 7976914912, "adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887"),)),
    "DeepSeek-V4.1-Flash-1017": ("DSpark", "unsloth/DeepSeek-V4.1-Flash-1017-GGUF", "60ad3651641b5c97679c807e064ab1d7a3ca1455", (
        ("dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf", 7976914240, "6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a"),)),
    "gpt-oss-120b": ("EAGLE3", "lmsys/EAGLE3-gpt-oss-120b-bf16", "21e624039fdac60defaaa74344e03da5627a8678", (
        ("config.json", 845, "053e564556198d021cdbaa05e0536367230dcec583ba7eb9244d86b4ea8b48f5"),
        ("model.safetensors", 1770322408, "4e1ed4c9b6a86b6dd908f21bb2f1b667b1c61327254d33f1fb23cbfa9617c9ea"))),
    "MiniMax-M2.7": ("DFlash", "nvidia/MiniMax-M2.7-DFlash", "506ca1e2662a58808f673a8c96c3cc1c65bd1e73", (
        ("config.json", 1028, "0cc0b646441c3327a3b29f8860043338da18e1b0071904d5ac821206ca708bbc"),
        ("model.safetensors", 2626765392, "be8f6aaae00b6e08d815cd1d5a1d5ddbf376e7099cffaa918c96024e94617e8a"))),
}


def checkpoint(name):
    base = name.split("/")[0].lower()
    return next((key for key in DRAFTS
                 if base == key.lower() or base.startswith(key.lower() + "-")), None)


def revision(path):
    st = path.stat()
    return (str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@lru_cache(maxsize=64)
def _validate(folder, family, draft, stamp):
    from mana_engine.api import validate_draft
    validate_draft(folder, family, draft)
    return True


@lru_cache(maxsize=32)
def _digest(path, stamp):
    result = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2 << 20), b""):
            result.update(block)
    return result.hexdigest()


@lru_cache(maxsize=16)
def _minimax_target(folder, stamp):
    from mana_engine.api import validate_minimax_target
    return validate_minimax_target(folder)


def draft_present(entry):
    path = Path(entry.get("draft_path") or "")
    if not entry.get("draft_path"):
        return False
    if entry["auxiliary"]["kind"] in ("EAGLE3", "DFlash"):
        return all((path / name).is_file() for name in ("config.json", "model.safetensors"))
    return path.is_file()


def valid_draft(folder, family, path):
    if not folder or not path:
        return False
    try:
        from mana_engine.api import locate_shards
        if family in ("gpt-oss", "minimax"):
            if not path.is_dir() or path.is_symlink():
                return False
            key = "gpt-oss-120b" if family == "gpt-oss" else "MiniMax-M2.7"
            stamps = []
            for name, size, digest in DRAFTS[key][3]:
                file = path / name
                if not file.is_file() or file.is_symlink() or file.stat().st_size != size:
                    return False
                stamps.append(revision(file))
                if _digest(file, stamps[-1]) != digest:
                    return False
            shards = [Path(folder) / "config.json"] if family == "gpt-oss" else locate_shards(folder)[1]
            return _validate(folder, family, path, (*stamps, *map(revision, shards)))
        _, shards = locate_shards(folder)
        if not path.is_file() or not path.stat().st_size or path.is_symlink():
            return False
        return _validate(folder, family, path, (revision(path), *map(revision, shards)))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError, OverflowError, EOFError, struct.error):
        return False


def discover_draft(name, family, fmt, target, library, roots):
    key = checkpoint(name)
    if not key or (family in ("mimo", "glm", "deepseek41") and fmt != "gguf"):
        return {}, None
    kind, repo, _, files = DRAFTS.get(key, ("MTP", "", "", ()))
    if kind == "EAGLE3" and (family, fmt) != ("gpt-oss", "safetensors"):
        return {}, None
    info = dict(model=key, kind=kind, repo=repo, size=sum(f[1] for f in files), state="missing")
    if kind == "DFlash":
        if (family, fmt) != ("minimax", "gguf") or not target:
            return {}, None
        from mana_engine.api import locate_shards
        try:
            _minimax_target(target, tuple(map(revision, locate_shards(target)[1])))
        except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, struct.error):
            return {}, None
        info["context_limit"] = 2048
    from mana_engine.api import runtime_path
    # Search the configured libraries first, followed by Mana Engine's local draft caches.
    from mana.layout import RUNTIME_ROOT
    caches = (runtime_path("build", "prepared-models").resolve(), RUNTIME_ROOT / "build" / "prepared-models")
    legacy = {"DeepSeek-V4-Flash": "deepseek4-mtp", "Qwen3.8-Flash-Next": "qwen-mtp"}
    for root in dict.fromkeys([library, *roots, runtime_path("models"), RUNTIME_ROOT / "models", *caches]):
        root = Path(root).resolve()
        folder = root / ".drafts" / key / kind
        if not folder.resolve().is_relative_to(root):
            continue
        if kind in ("EAGLE3", "DFlash"):
            for candidate in (folder, root / repo.split("/")[-1], root / repo.split("/")[-1].lower()):
                if not candidate.exists() or not candidate.resolve().is_relative_to(root):
                    continue
                if valid_draft(target, family, candidate):
                    info.update(state="ready")
                    return info, candidate
                info.update(state="invalid")
            continue
        candidates = list(folder.glob("*.gguf"))
        if root in caches and key in legacy:
            candidates.extend((root / legacy[key]).glob("mtp-*.gguf"))
        if kind == "DSpark":
            candidates.extend((root / (key + "-DSpark-Q8_0")).glob("*.gguf"))
            if target:
                # A manual checkout can put the draft beside a quantization
                # or at the repository root, one level above its shards.
                model = Path(target).resolve()
                for directory in (model, model.parent):
                    if directory.is_relative_to(root):
                        candidates.extend(directory.glob("dspark-*.gguf"))
                        candidates.extend((directory / "dspark").glob("dspark-*.gguf"))
        elif target and Path(target).resolve().is_relative_to(root):
            # Also accept a sidecar in the model's own MTP subdirectory.
            for directory in (Path(target), Path(target) / "MTP", Path(target) / "mtp", Path(target).parent / "MTP"):
                if directory.resolve().is_relative_to(root):
                    candidates.extend(directory.glob("mtp-*.gguf"))
        for path in candidates:
            if not path.resolve().is_relative_to(root):
                continue
            if not target:
                info.update(state="pending" if path.is_file() and path.stat().st_size else "invalid")
            elif valid_draft(target, family, path):
                info.update(state="ready")
                return info, path
            else:
                info.update(state="invalid")
    return info, None
