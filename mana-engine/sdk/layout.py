"""Locations for portable source code, installed assets and local runtime data."""
import json
import os
import re
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PACKAGE_ROOT.parent
IS_SOURCE_CHECKOUT = (PACKAGE_ROOT.name == "sdk" and (SOURCE_ROOT / "mana_engine.py").is_file()
                      and (SOURCE_ROOT / "pyproject.toml").is_file())
PROJECT_ROOT = SOURCE_ROOT if IS_SOURCE_CHECKOUT else PACKAGE_ROOT / "_assets"
LOCAL_CONFIG = SOURCE_ROOT / ".mana-engine-local.json" if IS_SOURCE_CHECKOUT else None
RUNTIME_NAMES = frozenset(("build", "runs", "models", ".torch-deps", ".reference_deps",
    ".hf-cache", ".tmp", ".research"))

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
    explicit = os.environ.get("MANA_ENGINE_RUNTIME_ROOT")
    value = explicit or local_settings().get("runtime_root")
    shared_checkout = os.environ.get("WSL_DISTRO_NAME") and re.match(r"^/mnt/[a-z]/", str(SOURCE_ROOT))
    if shared_checkout and not explicit and value is None:
        return Path.home() / "mana-engine-linux"
    if value is not None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("runtime_root must be a nonempty path")
        path = _platform_path(value)
        resolved = (path if path.is_absolute() else SOURCE_ROOT / path).resolve()
        if shared_checkout and not explicit and re.match(r"^/mnt/[a-z](?:/|$)", str(resolved)):
            return Path.home() / "mana-engine-linux"
        return resolved
    if IS_SOURCE_CHECKOUT:
        return SOURCE_ROOT
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share"))
    return base / "mana-engine"

RUNTIME_ROOT = _runtime_root()

def python_packages():
    import sys
    return RUNTIME_ROOT / ".mana_engine" / "packages" / sys.implementation.cache_tag


def activate_packages():
    import sys
    directory = python_packages()
    if directory.is_dir() and str(directory) not in sys.path:
        sys.path.append(str(directory))


activate_packages()

def runtime_path(*parts):
    return RUNTIME_ROOT.joinpath(*parts)

def config_path(name):
    """Use explicit local runtime configuration when present, else shipped defaults."""
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Configuration name must be relative to configs")
    local = RUNTIME_ROOT / "configs" / relative
    return local if local.exists() else PROJECT_ROOT / "configs" / relative

def native_library_name(stem):
    """Filename of a product shared library on the host platform."""
    return stem + ".dll" if os.name == "nt" else "lib" + stem + ".so"


def native_artifact_path(name):
    """Resolve a logical build or source entry from a native component's manifest."""
    path = Path(name)
    if path.parts[:1] == ("build",) and path.suffix == ".dll":
        path = path.with_name(native_library_name(path.stem))
    return project_path(path)


MODULE_DIRS = ("core", "adapters", "backends", "reference", "serving")


def python_path(*parts):
    if IS_SOURCE_CHECKOUT and parts and parts[0] in MODULE_DIRS:
        return SOURCE_ROOT.joinpath(*parts)
    return PACKAGE_ROOT.joinpath(*parts)


def python_roots():
    """Each Python subtree exactly once in a checkout or a wheel."""
    yield "mana_engine", PACKAGE_ROOT
    if IS_SOURCE_CHECKOUT:
        for name in MODULE_DIRS:
            yield "mana_engine/" + name, python_path(name)


def project_path(name):
    """Resolve logical repository paths without linking source and runtime folders."""
    path = Path(name)
    if path.is_absolute():
        return path
    parts = path.parts
    if not parts:
        return PROJECT_ROOT
    if parts[0] in RUNTIME_NAMES:
        local=runtime_path(path)
        if not IS_SOURCE_CHECKOUT and parts[0] == 'build' and not local.exists():
            bundled=PROJECT_ROOT/path
            if bundled.is_file():
                return bundled
        return local
    if parts[0] == "mana_engine":
        return python_path(*parts[1:])
    if parts[0] == "configs":
        return config_path(Path(*parts[1:]))
    return PROJECT_ROOT / path

def location_key(path):
    """Stable logical names for source and binary provenance records."""
    path = Path(path).resolve()
    if IS_SOURCE_CHECKOUT and path.is_relative_to(SOURCE_ROOT):
        relative = path.relative_to(SOURCE_ROOT)
        if relative.parts and relative.parts[0] in MODULE_DIRS:
            return "mana_engine/" + relative.as_posix()
    # Source packages sit below the project. Wheels place _assets below the package.
    roots = [(PACKAGE_ROOT, "mana_engine/"), (PROJECT_ROOT, ""), (RUNTIME_ROOT, "")]
    for root, prefix in sorted(roots, key=lambda item: len(item[0].parts), reverse=True):
        try:
            return prefix + path.relative_to(root).as_posix()
        except ValueError:
            pass
    return str(path)

def model_roots():
    override = os.environ.get("MANA_ENGINE_MODEL_ROOTS")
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
