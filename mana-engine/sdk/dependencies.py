"""One allowlist for the installer, release payload, CLI and local model library.

Discovery only inspects files. Executable checks run in a child, never in the
HTTP server. The web client supplies a catalog ID, never a package or command.
"""
import argparse
import hashlib
import importlib.util
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager

from mana_engine import hardware, layout

PROFILES = {"shared": "deepseek41", "qwen": "qwen-gguf", "qwen8": "gguf-qwen8",
            "route4": "gguf-route4", "route8": "gguf-route8"}
GGUF = {"qwen": ("qwen", "qwen8"), "qwen38": ("qwen",), "qwen4": ("qwen8",),
        "deepseek41": ("shared",), "deepseek": ("shared",), "glm": ("route8",),
        "minimax": ("route8",), "mimo": ("route8",), "gpt-oss": ("route4",)}
# Values are build_<component>.py products. DLL is a logical suffix resolved
# by native_artifact_path on both platforms. Include runtime-read manifests.
PRODUCTS = {
    "hf": ("hf/quant_cuda.dll",),
    "hf_cpu": ("hf/hf_cpu.dll",),
    "hf_cpu_team": ("hf/hf_cpu_team.dll",),
    "decode_runtime": ("hf/decode_device.dll", "hf/decode_runtime.dll",
                       "hf/decode_runtime_manifest.json"),
    "glm": ("hf/glm_latent.dll", "hf/glm_latent_manifest.json"),
    "hf_native": ("hf/gpt_native.dll",),
    "hf_decoder": ("hf/gpt_decoder.dll",),
    "hf_prefill": ("hf/gpt_prefill.dll",),
    "gpt_graph_kernels": ("hf/gpt_graph_kernels.dll",),
    "gpt_eagle": ("hf/gpt_eagle_cpu.dll", "hf/gpt_eagle_kernels.dll",
                  "hf/gpt_eagle.dll", "hf/gpt_eagle_manifest.json"),
    "deepseek": ("deepseek/quant_cuda.dll", "deepseek/device_cuda.dll"),
    "minimax": ("minimax/quant_cpu.dll", "minimax/quant_cuda.dll"),
    "minimax_cpu": ("minimax/cpu_ffn.dll", "minimax/cpu_ffn_manifest.json"),
    "cuda": ("mana_engine_cuda.dll",),
}
COMMON = ("hf", "hf_cpu_team", "decode_runtime")
SAFETENSORS = {
    "mimo": COMMON, "minimax": COMMON, "glm": COMMON + ("glm",),
    "gpt-oss": ("hf", "hf_cpu_team", "hf_native", "hf_decoder", "hf_prefill", "gpt_graph_kernels"),
    "deepseek": ("deepseek",),
}
BASIC = {"jinja2": "jinja2>=3.1,<4", "regex": "regex>=2024.9", "safetensors": "safetensors>=0.4,<1"}
ENV_PACKAGES = ["numpy>=1.24,<3", "tokenizers>=0.20,<1", "threadpoolctl>=3,<4", *BASIC.values()]
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
TORCH = "torch==2.8.0+cu126"


def target(model=None, fmt=None, everything=False):
    if everything:
        return (*PROFILES, *PRODUCTS)
    if not model:
        if fmt:
            raise ValueError("--format requires --model")
        return ()
    if model not in GGUF:
        raise ValueError("Unknown model family")
    if fmt == "gguf" or model not in SAFETENSORS:
        if fmt == "safetensors" and model == "deepseek41":
            raise ValueError("DeepSeek V4.1 requires GGUF")
        return GGUF[model]
    return SAFETENSORS[model]


def model_target(entry):
    family = entry["family"]
    if family == "reference":
        return ()
    if entry.get("settings", {}).get("speculative"):
        from .core.runtime_spec import external_draft
        draft = external_draft(entry)
        if draft == "EAGLE3":
            return (*SAFETENSORS[family], "gpt_eagle")
        if draft == "DFlash":
            return ("minimax",)
    backend = entry["capabilities"]["backend"]
    if backend in ("hf-native", "deepseek-native"):
        return SAFETENSORS[family]
    profile = entry.get("native_profile")
    if profile in PROFILES:
        return (profile,)
    return GGUF[family]


def needs_torch(parts):
    return any(k in PRODUCTS and k != "cuda" for k in parts)


def env_python():
    explicit = os.environ.get("MANA_ENGINE_INFERENCE_PYTHON")
    if explicit:
        path = Path(explicit)
        if not path.is_absolute() or not path.is_file():
            raise ValueError("MANA_ENGINE_INFERENCE_PYTHON must name an existing absolute Python executable.")
        return path
    return layout.runtime_path(".mana_engine", "inference-v1",
                               "Scripts/python.exe" if os.name == "nt" else "bin/python")


def frozen():
    return bool(getattr(sys, "frozen", False))


def has_managed():
    return env_python().is_file() and (bool(os.environ.get("MANA_ENGINE_INFERENCE_PYTHON"))
           or env_python().parents[1].joinpath("ready.json").is_file())


def managed_worker(parts):
    return needs_torch(parts) and has_managed() and Path(sys.executable) != env_python()


def child_env():
    env = dict(os.environ, MANA_ENGINE_RUNTIME_ROOT=str(layout.RUNTIME_ROOT),
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    if frozen():
        bundle = str(sys._MEIPASS)
        for key in ("PATH", "LD_LIBRARY_PATH"):
            env[key] = os.pathsep.join(x for x in env.get(key+"_ORIG", env.get(key, "")).split(os.pathsep)
                                      if x and not x.startswith(bundle))
    return env


def isolated(python, code, *args):
    # Import only Mana Engine from the launcher. Leaving its site-packages on the
    # worker path shadows NumPy/Torch wheels built for the worker's Python ABI.
    return [str(python), "-I", "-B", "-u", "-X", "utf8", "-c",
            "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));import mana_engine;sys.path.pop(0);" + code,
            str(layout.PACKAGE_ROOT.parent), *map(str, args)]


def run_module(module, *args, import_root=None):
    code = "sys.argv.pop(0);runpy.run_module(sys.argv[0],run_name='__main__')"
    if import_root is not None:
        return isolated(env_python(), "import importlib;sys.path.insert(0,sys.argv.pop(1));"
                        "importlib.import_module(sys.argv[1].split('.')[0]);sys.path.pop(0);" + code,
                        import_root, module, *args)
    return isolated(env_python(), code, module, *args)


def _python():
    if not frozen():
        return sys.executable
    override = os.environ.get("MANA_ENGINE_SETUP_PYTHON")
    if override:
        if not Path(override).is_absolute() or not Path(override).is_file():
            raise RuntimeError("MANA_ENGINE_SETUP_PYTHON must point to a Python executable")
        return override
    for name in ("python3", "python") if os.name != "nt" else ("python", "py"):
        path = shutil.which(name, path=child_env()["PATH"])
        if path and "WindowsApps" not in path:
            return path
    raise RuntimeError("Install Python with venv, or set MANA_ENGINE_SETUP_PYTHON to its full path.")


def files(component):
    return [layout.native_artifact_path("build/" + file) for file in PRODUCTS[component]]


def product_error(component, paths):
    """Match the decoder and GLM loaders' manifest checks before advertising them."""
    if component not in ("decode_runtime", "glm", "minimax_cpu", "gpt_eagle"):
        return ""
    try:
        manifest = json.loads(paths[-1].read_text(encoding="utf-8"))
        if component == "glm":
            checks = [(paths[0], manifest["build/hf/glm_latent.dll"])]
            checks.extend((layout.project_path(p), manifest[p]) for p in
                          ("native/hf/glm_latent.cu", "scripts/build_glm.py"))
        elif component == "gpt_eagle":
            libs = {Path(k).name: v for k, v in manifest["libraries"].items()}
            checks = [(p, libs[p.name]) for p in paths[:-1]]
            checks.extend((layout.project_path(k), v) for k,v in manifest["sources"].items())
        elif component == "minimax_cpu":
            checks = [(paths[0], manifest["library_sha256"]),
                      (layout.project_path("native/expert_simd.h"), manifest["simd_sha256"]),
                      (layout.project_path("native/minimax/cpu_ffn.cpp"), manifest["source_sha256"])]
        else:
            checks = [(paths[0], manifest["device_dll_sha256"]), (paths[1], manifest["dll_sha256"]),
                      (layout.project_path("native/hf/decode_runtime.cpp"), manifest["source_sha256"])]
            checks.extend((layout.project_path(k), v) for k,v in manifest["dependencies"].items())
        for path, digest in checks:
            if path not in paths and not path.resolve().is_relative_to(layout.PROJECT_ROOT.resolve()):
                return "invalid build manifest"
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                return "changed " + path.name
    except (KeyError, TypeError, ValueError, AttributeError, OSError):
        return "invalid build manifest"
    return ""


def _worker_error(profile, verify):
    from mana_engine.backends.shared.native_build import native_build
    record = layout.project_path("build/" + PROFILES[profile] + "/engine.json")
    if not record.is_file():
        return "missing worker"
    try:
        if verify:
            native_build(profile)
        else:
            info = json.loads(record.read_text(encoding="utf-8"))
            exe = (record.parent / info["engine"]).resolve()
            if info["profile"] != profile or not exe.is_relative_to(record.parent.resolve()):
                return "invalid worker receipt"
            if not exe.is_file() and not (frozen() and record.with_name(record.parent.name+".zip").is_file()):
                return "missing executable"
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        return str(error)
    return ""


def build_torch():
    """Link native ATen extensions only against the supported CUDA ABI."""
    from mana_engine.core.weight_runtime import load_torch
    torch = load_torch()
    if not torch.__version__.startswith("2.8.") or not torch.version.cuda:
        raise RuntimeError("Building Mana Engine extensions requires a CUDA build of PyTorch 2.8.x, "
                           f"found {torch.__version__}. Run mana-engine setup --model glm.")
    return torch


def _torch_present():
    if has_managed():
        return True
    if frozen():
        return False
    local = layout.runtime_path(".torch-deps", "torch")
    if (local / "__init__.py").is_file():
        root = local
    else:
        spec = importlib.util.find_spec("torch")
        if not spec or not spec.origin:
            return False
        root = Path(spec.origin).parent
    # Reading version.py keeps the library view cheap, including on CPU hosts.
    try:
        text = (root / "version.py").read_text(encoding="utf-8")
        return bool(re.search(r"""__version__.*?=\s*['"]2\.8\.""", text) and
                    re.search(r"""(?m)^cuda\b.*?=\s*['"]\d""", text))
    except OSError:
        return False


def missing(parts, verify=False):
    errors = {}
    if needs_torch(parts) and not _torch_present():
        errors["torch"] = "CUDA PyTorch runtime required"
    if not (needs_torch(parts) and has_managed()) or set(PROFILES).intersection(parts):
        for name in BASIC:
            if name == "safetensors" and parts and not needs_torch(parts):
                continue
            if importlib.util.find_spec(name) is None:
                errors[name] = "Python package missing"
    for part in parts:
        if part in PROFILES:
            problem = _worker_error(part, verify)
            if problem:
                errors[part] = problem
        else:
            absent = [p.name for p in files(part) if not p.is_file() or not p.stat().st_size]
            if absent:
                errors[part] = "missing " + ", ".join(absent)
            elif verify:
                error = product_error(part, files(part))
                if error:
                    errors[part] = error
    return errors


def check_entry(entry):
    if not entry.get("available") and not entry.get("missing_dependencies"):
        return
    problems = missing(model_target(entry))
    if problems:
        entry.update(available=False, missing_dependencies=list(problems),
                     note="Missing dependencies: " + ", ".join(problems))
    elif entry.pop("missing_dependencies", None):
        entry.update(available=True, note="")


def check_load(entry):
    check_entry(entry)
    if not entry.get("available"):
        return
    parts = model_target(entry)
    if parts:
        result = doctor(parts)
        if not result["ready"]:
            entry.update(available=False, missing_dependencies=list(result["missing"]),
                         note="Run mana-engine doctor --model " + entry["family"] + " to check the native runtime.")


def _run(args, log=None, capture=False, overrides=None):
    try:
        result = subprocess.run(args, env={**child_env(), **(overrides or {})}, cwd=layout.PACKAGE_ROOT.parent,
                                timeout=120 if capture else None,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE if capture else log,
                                stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise RuntimeError("The CUDA runtime check timed out.") from None
    output = result.stdout.decode("utf-8", "replace").strip() if capture else ""
    if result.returncode:
        if output and log:
            log.write((output + "\n").encode("utf-8"))
        raise RuntimeError(output.splitlines()[-1][:220] if output else
                           "Command failed (exit %d). See the local dependency log." % result.returncode)
    return output


def probe(parts, python=None, log=None):
    """Import and link inside the actual inference interpreter, without weights."""
    libs = [p for part in parts if part in PRODUCTS for p in files(part)
            if p.suffix in (".dll", ".so")]
    code = """
import ctypes, json, numpy, tokenizers, jinja2, safetensors, regex, threadpoolctl
from mana_engine.core.weight_runtime import load_torch
torch = load_torch()
if not torch.version.cuda or not torch.cuda.is_available():
    raise RuntimeError('A CUDA-enabled PyTorch and working NVIDIA driver are required')
if not torch.__version__.startswith('2.8.'):
    raise RuntimeError('The inference extensions require PyTorch 2.8.x')
for path in sys.argv[1:]:
    ctypes.CDLL(path)
print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, extensions=len(sys.argv)-1)))
"""
    python = python or (env_python() if has_managed() else sys.executable)
    return json.loads(_run(isolated(python, code, *libs), log, capture=True).splitlines()[-1])


def doctor(parts, host=None):
    errors = missing(parts, verify=True)
    info = {}
    if parts:
        host = host or hardware.inspect()
        info["hardware"] = host
        errors.update(hardware.incompatible(parts, host))
        if not host["gpu"]:
            errors["gpu"] = "No visible NVIDIA GPU. Check the driver and CUDA_VISIBLE_DEVICES."
        for part in parts:
            if part in errors:
                continue
            if part in PROFILES:
                record = _worker_record(part)
                arch = record.get("cuda_architectures")
                features = record.get("cpu_features", ())
                if not set(features).issubset(host["features"]) or record.get("cpu_target") != host.get("cpu_target"):
                    errors[part] = "CPU target changed; run setup."
            else:
                record = _read_cache(part)
                arch = record.get("arch")
                if record and not _cache_matches(part, record, host):
                    errors[part] = "Native component is stale; run setup."
            if arch and str(arch) != host["gpu"].get("arch"):
                errors[part] = "GPU target changed; run setup."
    if needs_torch(parts) and "torch" not in errors:
        try:
            info.update(probe([p for p in parts if p not in errors]))
        except (OSError, RuntimeError, ValueError) as exc:
            errors["torch-runtime"] = str(exc)
    return dict(ready=not errors, components=list(parts), missing=errors, **info)


@contextmanager
def _exclusive():
    """The OS releases this lock even if the installer is interrupted."""
    root = layout.runtime_path(".mana_engine")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "install.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("Another dependency installation is already running.") from None
        yield root


def _prepare_python(log, progress, arch=None):
    if os.environ.get("MANA_ENGINE_INFERENCE_PYTHON"):
        # Explicitly selected environments are read only, even on probe failure.
        probe((), env_python(), log)
        return env_python()
    if not frozen() and not has_managed() and _torch_present():
        try:
            probe((), sys.executable, log)
            return sys.executable
        except (OSError, RuntimeError, ValueError):
            pass
    if has_managed():
        try:
            probe((), env_python(), log)
            return env_python()
        except (OSError, RuntimeError, ValueError):
            pass
    progress("python")
    python = env_python()
    if not python.is_file():
        _run([_python(), "-I", "-m", "venv", str(python.parents[1])], log)
    progress("torch")
    pip = [str(python), "-I", "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
           "--only-binary=:all:"]
    _run([*pip, *ENV_PACKAGES], log)
    index, package = TORCH_INDEX, TORCH
    if arch and int(arch) >= 100:
        index, package = index.replace("cu126","cu128"), package.replace("cu126","cu128")
    _run([*pip, "--index-url", index, package], log)
    report = probe((), python, log)
    python.parents[1].joinpath("ready.json").write_text(json.dumps(report), encoding="utf-8")
    return python


def _build(part, python, arch, log, overrides=None):
    script = "deepseek41" if part in PROFILES else part
    options = ["--profile", part, "--arch", arch] if part in PROFILES else []
    if part == "deepseek":
        options.append("--device-cache")
    path = layout.project_path("scripts/build_" + script + ".py")
    if not path.is_file():
        raise RuntimeError("Missing builder: " + path.name)
    code = ("sys.argv.pop(0);import os;sys.path.insert(0,os.path.dirname(sys.argv[0]));"
            "runpy.run_path(sys.argv[0],run_name='__main__')")
    _run(isolated(python, code, path, *options), log, overrides=overrides)


def _worker_record(part):
    return json.loads(layout.project_path("build/" + PROFILES[part] + "/engine.json").read_text(encoding="utf8"))


def _read_cache(part):
    try:
        value = json.loads(layout.runtime_path(".mana_engine", "builds", part + ".json").read_text(encoding="utf8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _digest(paths):
    hasher = hashlib.sha256()
    for path in sorted(paths):
        hasher.update(path.name.encode())
        hasher.update(hashlib.sha256(path.read_bytes()).digest())
    return hasher.hexdigest()


def _inputs(part):
    family = PRODUCTS[part][0].split("/")[0]
    sources = [layout.project_path("scripts/build_" + part + ".py"), Path(hardware.__file__)]
    if part in hardware.EXPERT_KERNELS:
        sources.append(layout.project_path("native/expert_simd.h"))
    if os.name != "nt":
        sources.append(layout.project_path("scripts/linux_native.py"))
    if part == "cuda":
        sources.append(layout.project_path("native/expert.cu"))
    else:
        sources.extend(p for p in layout.project_path("native/" + family).rglob("*")
                       if p.suffix in (".cu", ".cpp", ".cuh", ".h", ".hpp", ".inl", ".inc"))
    return _digest(sources)


def _cache_matches(part, record, host):
    return (record.get("arch") == host["arch"] and record.get("features") == host["features"]
            and record.get("cpu_target") == host.get("cpu_target")
            and record.get("platform") == host["platform"] and record.get("sources") == _inputs(part)
            and record.get("outputs") == _digest(files(part)))


def _save_cache(part, host, signature, inputs):
    if inputs != _inputs(part):
        raise RuntimeError("Build inputs changed during compilation: " + part)
    error = product_error(part, files(part))
    if error:
        raise RuntimeError(part + ": " + error)
    data = dict(arch=host["arch"], features=host["features"], platform=host["platform"], cpu_target=host.get("cpu_target"),
                sources=inputs, outputs=_digest(files(part)), signature=signature)
    cache = layout.runtime_path(".mana_engine", "builds", part + ".json")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf8")
    tmp.replace(cache)


def _install_build_tools(packages, log, progress):
    """Keep pip-installed build tools separate from both launcher and inference Python."""
    progress("build-tools")
    directory = hardware.build_tool_bin()
    python = directory / ("python.exe" if os.name == "nt" else "python")
    try:
        if not (directory / ("pip.exe" if os.name == "nt" else "pip")).is_file():
            _run([_python(), "-I", "-m", "venv", str(directory.parent)], log)
        _run([str(python), "-I", "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
              "--only-binary=:all:", "--force-reinstall", *packages], log)
    except (OSError, RuntimeError) as exc:
        command = "python -m pip install " + " ".join(f'"{p}"' for p in packages)
        raise RuntimeError(f"Could not install build tools. Check Python venv and network access, "
                           f"or run {command} in your active environment. {exc}") from exc


def _plan(parts, host, required, python, *, install_tools=None):
    """Revalidate source-built components. Bundled workers don't require a compiler."""
    errors = {p: required[p] for p in parts if p in required}
    if not parts:
        return {}, {}, {}
    packaged = frozen() or layout.runtime_path("bin", "cudart64_12.dll" if os.name=="nt" else "libcudart.so.12").exists()
    if packaged and not errors:
        return {}, {}, {}
    options = {}
    signatures = {}
    for profile in (True, False):
        subset = [p for p in parts if (p in PROFILES) == profile]
        if not subset:
            continue
        tools, env = hardware.toolchain(host, profile or "minimax" in subset, install_tools=install_tools,
                                        extensions=not profile, handoff="decode_runtime" in subset)
        if not profile and needs_torch(subset):
            versions = probe((), python)
            tools["torch"] = [str(python), versions["torch"], versions["cuda"]]
        for part in subset:
            options[part] = env
            used = dict(tools)
            if not profile and part != "minimax":
                used.pop("cmake", None)
                used.pop("ninja", None)
            if part == "cuda":
                used.pop("torch", None)
            signatures[part] = hardware.fingerprint(host, used)
            if part in errors:
                continue
            if profile:
                if _worker_record(part).get("build_target") != signatures[part]:
                    errors[part] = "target changed"
            else:
                record = _read_cache(part)
                if record.get("signature") != signatures[part] or not _cache_matches(part, record, host):
                    errors[part] = "source, target or output changed"
    return errors, options, signatures


def _enable_local_tools():
    """Make installer-provided tools visible when a venv CLI is run by path."""
    if frozen() or sys.prefix == sys.base_prefix:
        return
    directory = str(Path(sys.executable).parent)
    if not any(shutil.which(tool, path=directory) for tool in ("cmake", "ninja")):
        return
    path = os.environ.get("PATH", "")
    if directory != path.split(os.pathsep, 1)[0]:
        os.environ["PATH"] = directory + os.pathsep + path


def preflight(parts, *, applicable=False):
    """Check build prerequisites without installing anything or loading model weights."""
    _enable_local_tools()
    host = hardware.inspect()
    skipped = hardware.incompatible(parts, host)
    errors = {} if applicable else dict(skipped)
    selected = [p for p in parts if p not in skipped]
    if not host["gpu"]:
        errors["gpu"] = "No visible NVIDIA GPU. Check the driver and CUDA_VISIBLE_DEVICES."
    elif host["arch"] != host["gpu"]["arch"]:
        errors["gpu"] = "MANA_ENGINE_CUDA_ARCH does not match the first visible GPU."
    if not selected:
        errors.update(skipped)
    tools = {}
    for name, group in (("gguf", PROFILES), ("extensions", PRODUCTS)):
        if not set(selected).intersection(group):
            continue
        try:
            tools[name], _ = hardware.toolchain(host, name == "gguf" or "minimax" in selected,
                                                extensions=name == "extensions",
                                                handoff=name == "extensions" and "decode_runtime" in selected)
        except (ValueError, RuntimeError, OSError) as exc:
            errors[name] = str(exc)
    return dict(ready=not errors, hardware=host, tools=tools, components=selected,
                skipped=skipped if applicable else {}, missing=errors)


def setup(parts, progress=lambda stage: None, arch=None, *, applicable=False):
    if parts:
        _enable_local_tools()
    host = hardware.inspect(arch=arch) if parts else {}
    skipped = hardware.incompatible(parts, host)
    if skipped and (not applicable or len(parts)==len(skipped)):
        raise RuntimeError(str(skipped))
    parts = tuple(p for p in parts if p not in skipped)
    arch = host.get("arch")
    if parts and host["gpu"] and arch != host["gpu"]["arch"]:
        raise RuntimeError("MANA_ENGINE_CUDA_ARCH does not match the first visible GPU. "
                           "Remove the override or select the target with CUDA_VISIBLE_DEVICES.")
    with _exclusive() as root, (root / "setup.log").open("ab") as log:
        def install_tools(packages):
            _install_build_tools(packages, log, progress)

        progress("checking")
        required = missing(parts, verify=True)
        if parts and not host["gpu"] and not arch:
            hardware.cuda_arch(gpu={})
        if set(parts) & set(required) & set(PROFILES):
            hardware.toolchain(host, True, install_tools=install_tools)
        if set(parts) & set(required) & set(PRODUCTS):
            hardware.toolchain(host, "minimax" in parts, extensions=True, handoff="decode_runtime" in parts,
                               install_tools=install_tools)
        if not needs_torch(parts) or set(PROFILES).intersection(parts) or (not frozen() and not has_managed()):
            packages = [BASIC[name] for name in BASIC if name in required]
            if packages:
                if frozen():
                    raise RuntimeError("Missing built-in package. Reinstall the workspace release.")
                progress("python")
                target_dir = layout.python_packages()
                target_dir.mkdir(parents=True, exist_ok=True)
                _run([sys.executable, "-I", "-m", "pip", "--isolated", "install",
                      "--only-binary=:all:", "--target", str(target_dir), "--upgrade", *packages], log)
                layout.activate_packages()
                importlib.invalidate_caches()
        python = _prepare_python(log, progress, arch) if needs_torch(parts) else None
        pending, options, signatures = _plan(parts, host, required, python, install_tools=install_tools)
        todo = [p for p in parts if p in pending]
        for part in todo:
            progress(part)
            inputs = _inputs(part) if part in PRODUCTS else None
            _build(part, python or _python(), arch, log, options[part])
            if inputs:
                _save_cache(part, host, signatures[part], inputs)
        progress("verifying")
        result = doctor(parts, host)
        result.update(built=todo, reused=[p for p in parts if p not in todo], skipped=skipped)
        if not result["ready"]:
            raise RuntimeError(str(result["missing"]))
        return result


def main(argv, *, prog="mana-engine"):
    parser = argparse.ArgumentParser(prog=prog + " " + argv[0])
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--model", choices=sorted(GGUF), help="select a model family")
    choice.add_argument("--all", action="store_true", help="include all native profiles and optional extensions")
    parser.add_argument("--format", choices=("gguf", "safetensors"),
                        help="defaults to safetensors for HF families, GGUF for Qwen and DeepSeek V4.1")
    parser.add_argument("--json", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Inspect files only. Do not install or load CUDA.")
    mode.add_argument("--check", action="store_true", help="Probe hardware and build tools without installing.")
    args = parser.parse_args(argv[1:])
    try:
        if args.format and not args.model:
            parser.error("--format requires --model")
        parts = target(args.model, args.format, args.all or
                       ((argv[0] == "doctor" or args.check) and not args.model))
        if args.check:
            result = preflight(parts, applicable=not args.model)
        elif args.dry_run:
            errors = missing(parts)
            result = dict(ready=not errors, missing=errors, components=list(parts), check="files only")
        elif argv[0] == "doctor":
            host = hardware.inspect()
            skip = hardware.incompatible(parts, host) if args.all or not args.model else {}
            result = doctor([p for p in parts if p not in skip], host)
            result["skipped"] = skip
            if parts and not result["components"]:
                result["ready"] = False
                result["missing"].update(skip)
        else:
            def progress(stage):
                if not args.json:
                    print("Mana Engine:", stage, flush=True)
            result = setup(parts, progress, applicable=args.all)
        print(json.dumps(result, indent=None if args.json else 2))
        return 0 if result["ready"] or (argv[0] == "setup" and args.dry_run) else 1
    except (OSError, ValueError, RuntimeError) as exc:
        if args.json:
            print(json.dumps({"ready": False, "error": str(exc)}))
            return 1
        parser.exit(1, prog + ": %s\nLog: %s\n" % (exc, layout.runtime_path(".mana_engine/setup.log")))
