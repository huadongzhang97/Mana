"""Public integration surface for session hosts, catalogues and evaluation tools.

Resolve optional model families on demand. Importing the public API must not
load Torch or initialize a CUDA context on a catalogue-only process.
"""
from importlib import import_module
import os

from .core.recognition import GGUF_FAMILIES, HF_FAMILIES, detect_model, gguf_architecture


def gguf_index(root, family):
    """Parse shard headers and validate the routed expert layout."""
    if family == "deepseek41":
        from .adapters.deepseek41.weights import DeepSeek41Index
        return DeepSeek41Index(root)
    from .core.gguf_index import NativeGGUFIndex
    index = NativeGGUFIndex(root)
    if GGUF_FAMILIES.get(index.architecture) != family:
        raise ValueError("GGUF architecture does not match the selected family")
    return index


def validate_draft(model, family, draft):
    """Validate the same header, geometry and vocabulary as the native worker."""
    if family in ("gpt-oss", "minimax"):
        from .core.external_drafts import validate
        return validate(model, family, draft)
    from .backends.deepseek41.runtime import validate_dspark, validate_mtp
    index = gguf_index(model, family)
    if family == "deepseek41":
        return validate_dspark(draft, index)
    if index.meta["general.architecture"] not in ("deepseek4", "qwen4exp", "mimo2", "glm5-next"):
        raise ValueError("Unsupported MTP target architecture")
    return validate_mtp(draft, index)


def select_profile(index, family, environment=None):
    """Return the executable profile required by this GGUF index."""
    if family == "deepseek41":
        return "shared"
    from .backends.shared.native_build import model_profile
    return model_profile(index, os.environ if environment is None else environment)


_EXPORTS = {
    "validate_minimax_target": ".core.external_drafts",
    "runtime_path": ".layout",
    "locate_shards": ".adapters.deepseek41.weights",
    "render_prompt": ".adapters.hf.hf_cli",
    "native_build": ".backends.shared.native_build",
    "preparation_kind": ".prepare",
    "preparation_plan": ".prepare",
    "prepare_model": ".prepare",
    "resolve_import": ".backends.shared.native_import",
    "download": ".core.download",
    "sha256_file": ".core.download",
    "receipt_path": ".backends.shared.native_import",
    "private_address": ".core.lan",
    "LinuxBoundedProcess": ".core.linux_bounded_process",
    "available_memory": ".core.memory",
    "process_memory": ".core.memory",
    "physical_memory_status": ".core.memory",
    "resolve_spec": ".core.runtime_spec",
    "validate_settings": ".core.runtime_spec",
    "capabilities": ".core.runtime_spec",
    "count_prompt": ".serving.engines",
    "ReferenceChat": ".serving.engines",
    "ChatEngine": ".serving.engines",
    "with_engine": ".serving.engines",
    "effort_options": ".serving.reasoning",
    "LEVELS": ".serving.reasoning",
    "HarmonyStream": ".serving.text",
    "ThinkStream": ".serving.text",
    "think_text": ".serving.text",
    "ToolCompletionStream": ".serving.text",
}
__all__ = ("GGUF_FAMILIES", "HF_FAMILIES", "detect_model", "gguf_architecture", "gguf_index", "validate_draft", "select_profile", *_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_EXPORTS[name], __package__), name)


def __dir__():
    return sorted(set(globals()).union(__all__))
