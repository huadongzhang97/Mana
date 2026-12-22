"""Locations for portable source code, installed assets and local runtime data."""
import json
import os
import re
from pathlib import Path

from mana_engine import layout as engine
from mana_engine.layout import (
    activate_packages, native_artifact_path, native_library_name, python_packages,
)

PACKAGE_ROOT = Path(__file__).resolve().parent
IS_SOURCE_CHECKOUT = (PACKAGE_ROOT.name == "launcher"
                      and (PACKAGE_ROOT.parents[1] / "mana.py").is_file())
SOURCE_ROOT = PACKAGE_ROOT.parents[1] if IS_SOURCE_CHECKOUT else PACKAGE_ROOT.parent
PROJECT_ROOT = SOURCE_ROOT if IS_SOURCE_CHECKOUT else PACKAGE_ROOT / "_assets"
MODULE_DIRS = {"agent": "agent", "evaluation": "evaluation", "platform": "platform",
               "serving": "platform/serving"}


LOCAL_CONFIG = SOURCE_ROOT / ".mana-local.json" if IS_SOURCE_CHECKOUT else None


def _platform_path(value):
    value = str(value)
    if os.name != "nt" and re.match(r"^[A-Za-z]:[/\\]", value):
        return Path("/mnt/" + value[0].lower() + "/" + value[3:].replace("\\", "/"))
    return Path(value).expanduser()

def local_settings():
    if LOCAL_CONFIG is None:
        return {}
    config = LOCAL_CONFIG
    if not config.is_file():
        return {}
    value = json.loads(config.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or set(value) - {"runtime_root", "model_roots"}:
        raise ValueError(f"Invalid {config.name}; expected runtime_root and/or model_roots")
    return value

def _runtime_root():
    explicit = os.environ.get("MANA_RUNTIME_ROOT")
    value = explicit or local_settings().get("runtime_root")
    shared_checkout = os.environ.get("WSL_DISTRO_NAME") and re.match(r"^/mnt/[a-z]/", str(SOURCE_ROOT))
    if shared_checkout and not explicit and value is None:
        return Path.home() / "mana-linux"
    if value is not None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("runtime_root must be a nonempty path")
        path = _platform_path(value)
        resolved = (path if path.is_absolute() else SOURCE_ROOT / path).resolve()
        if shared_checkout and not explicit and re.match(r"^/mnt/[a-z](?:/|$)", str(resolved)):
            return Path.home() / "mana-linux"
        return resolved
    if IS_SOURCE_CHECKOUT:
        return SOURCE_ROOT
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share"))
    return base / "Mana"

RUNTIME_ROOT = _runtime_root()

def model_roots():
    override = os.environ.get("MANA_MODEL_ROOTS")
    values = override.split(os.pathsep) if override else local_settings().get("model_roots", [])
    if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("model_roots must be a list of nonempty paths")
    roots = []
    for value in values:
        path = _platform_path(value)
        roots.append((path if path.is_absolute() else RUNTIME_ROOT / path).resolve())
    return roots

def model_path(name):
    roots = model_roots()
    if not roots:
        return None
    return next((root / name for root in roots if (root / name).exists()), roots[0] / name)


def python_path(*parts):
    if IS_SOURCE_CHECKOUT and parts and parts[0] in MODULE_DIRS:
        return SOURCE_ROOT.joinpath(MODULE_DIRS[parts[0]], *parts[1:])
    return PACKAGE_ROOT.joinpath(*parts)


def runtime_path(*parts):
    return RUNTIME_ROOT.joinpath(*parts)

def config_path(name):
    """Use explicit local runtime configuration when present, else shipped defaults."""
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Configuration name must be relative to configs")
    if relative.as_posix() in ("prompts.json", "qwen-prompts.json"):
        return engine.config_path(relative)
    local = RUNTIME_ROOT / "configs" / relative
    return local if local.exists() else PROJECT_ROOT / "configs" / relative

def project_path(name):
    """Resolve logical repository paths without linking source and runtime folders."""
    path = Path(name)
    if path.is_absolute():
        return path
    parts = path.parts
    if not parts:
        return PROJECT_ROOT
    if parts[0] in engine.RUNTIME_NAMES or parts[0] in {".venv-agent-tools", ".agent-models", ".agent-private"}:
        local = runtime_path(path)
        if not IS_SOURCE_CHECKOUT and parts[0] == ".agent-models" and not local.exists():
            bundled = PROJECT_ROOT / path
            if bundled.exists():
                return bundled
        if parts[0] == "build" and not engine.IS_SOURCE_CHECKOUT and not local.exists():
            bundled = engine.PROJECT_ROOT / path
            if bundled.is_file():
                return bundled
        return local
    if parts[0] in ("native", "mana_engine"):
        return engine.project_path(path)
    if parts[0] == "mana":
        return python_path(*parts[1:])
    if parts[0] == "configs":
        return config_path(Path(*parts[1:]))
    return PROJECT_ROOT / path

def location_key(path):
    """Stable logical names for source and binary provenance records."""
    path = Path(path).resolve()
    if path.is_relative_to(engine.PROJECT_ROOT) or path.is_relative_to(engine.PACKAGE_ROOT):
        return engine.location_key(path)
    if IS_SOURCE_CHECKOUT:
        for name in ("serving", "agent", "evaluation", "platform"):
            folder = python_path(name)
            if folder != PACKAGE_ROOT and path.is_relative_to(folder) and not path.is_relative_to(PACKAGE_ROOT):
                return "mana/" + name + "/" + path.relative_to(folder).as_posix()
    # Source packages sit below the project. Wheels place _assets below the package.
    # Normalize both sides before comparing depth or computing a relative key.
    # Windows can expose TEMP under a short (8.3) alias of the user directory.
    roots = [(PACKAGE_ROOT.resolve(), "mana/"), (PROJECT_ROOT.resolve(), ""),
             (RUNTIME_ROOT.resolve(), "")]
    for root, prefix in sorted(roots, key=lambda item: len(item[0].parts), reverse=True):
        try:
            return prefix + path.relative_to(root).as_posix()
        except ValueError:
            pass
    return str(path)
