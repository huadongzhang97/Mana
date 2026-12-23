"""Native build target discovery. Never import Torch or initialize CUDA in the UI."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


def _output(args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True,
                                       errors="replace", timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_features():
    # NumPy checks OS-enabled vector state, not just CPUID flags.
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        from numpy.core._multiarray_umath import __cpu_features__ as features
    return sorted(k for k, v in features.items() if v)


def cpu_level(features):
    f = set(features)
    if {"AVX2", "FMA3", "AVX512F", "AVX512BW", "AVX512DQ", "AVX512VL"} <= f:
        return "avx512-vnni" if "AVX512VNNI" in f else "avx512"
    return "avx2" if {"AVX2", "FMA3"} <= f else "baseline"


EXPERT_KERNELS = frozenset(("hf_cpu", "hf_cpu_team", "gpt_eagle", "minimax_cpu"))


def cpu_target(features=None):
    level = cpu_level(cpu_features() if features is None else features)
    limit = os.getenv("MANA_ENGINE_CPU_ISA", "auto").strip().lower()
    if limit not in ("auto", "avx2"):
        raise ValueError("MANA_ENGINE_CPU_ISA must be auto or avx2.")
    if level == "baseline":
        return level
    return "avx2" if limit == "avx2" or level == "avx2" else "avx512"


def expert_flags():
    target = cpu_target()
    if target == "baseline":
        raise RuntimeError("CPU experts require AVX2, FMA and enabled OS vector state.")
    if os.name == "nt":
        return ["/arch:" + target.upper(), "/DMANA_ENGINE_AVX512=" + str(int(target == "avx512"))]
    flags = ["-mavx2", "-mfma", "-mxsave"]
    if target == "avx512":
        return flags + ["-mavx512f", "-mavx512bw", "-DMANA_ENGINE_AVX512=1"]
    return flags + ["-mno-avx512f", "-DMANA_ENGINE_AVX512=0"]


def incompatible(parts, info):
    problems = {}
    for part in parts:
        if info["machine"] not in ("x86_64", "amd64"):
            problems[part] = "Native backends require x86-64."
        elif info["cpu"] == "baseline" and (part in EXPERT_KERNELS or
                part in ("shared", "qwen", "qwen8", "route4", "route8", "minimax")):
            problems[part] = "Requires AVX2 and FMA."
    return problems


def fingerprint(info, tools, vnni="auto"):
    values = [info["features"], tools, vnni]
    if info.get("cpu_target") == "avx2":
        values.append("avx2")
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


# Use the driver ordinal visible to the actual worker, including remapped devices.
_GPU = """
import ctypes as c, json, os
lib = c.WinDLL('nvcuda.dll') if os.name == 'nt' else c.CDLL('libcuda.so.1')
def check(rc):
    if rc: raise RuntimeError(rc)
check(lib.cuInit(0))
d, major, minor, driver = (c.c_int() for i in range(4))
name = c.create_string_buffer(256)
check(lib.cuDeviceGet(c.byref(d), 0))
check(lib.cuDeviceGetName(name, len(name), d))
check(lib.cuDeviceComputeCapability(c.byref(major), c.byref(minor), d))
check(lib.cuDriverGetVersion(c.byref(driver)))
print(json.dumps(dict(name=name.value.decode(errors='replace'), arch=str(major.value)+str(minor.value), driver=driver.value)))
"""


def gpu_info(python=None):
    raw = _output([python or sys.executable, "-I", "-c", _GPU]) if python or not getattr(sys, "frozen", False) else ""
    if raw:
        return json.loads(raw)
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        result = _output(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"])
        if result:
            name, _, cc = result.splitlines()[0].rpartition(",")
            if re.fullmatch(r"\d{1,2}\.\d", cc.strip()):
                return dict(name=name.strip(), arch=cc.strip().replace(".", ""))
    return {}


def cuda_arch(override=None, gpu=None):
    arch = override or os.getenv("MANA_ENGINE_CUDA_ARCH") or (gpu_info() if gpu is None else gpu).get("arch")
    if not arch:
        raise RuntimeError("No visible NVIDIA GPU. Check nvidia-smi, the driver and CUDA_VISIBLE_DEVICES. "
                           "For a build target set MANA_ENGINE_CUDA_ARCH, e.g. 89 for compute capability 8.9.")
    if not re.fullmatch(r"[1-9][0-9]{1,2}", str(arch)):
        raise ValueError("Expected a numeric CUDA architecture such as 86 or 120.")
    return str(arch)


def nvcc():
    explicit = os.getenv("CUDACXX")
    if explicit:
        return shutil.which(explicit)
    found = shutil.which("nvcc")
    if found:
        return found
    for key in ("CUDA_PATH", "CUDA_HOME"):
        if os.environ.get(key):
            found = shutil.which("nvcc", path=str(Path(os.environ[key]) / "bin"))
            if found:
                return found
    return None


def vcvars():
    override = os.getenv("MANA_ENGINE_VCVARS64")
    if override:
        path = Path(override)
        if not path.is_absolute() or not path.is_file() or path.name.lower() != "vcvars64.bat":
            raise RuntimeError("Set MANA_ENGINE_VCVARS64 to the absolute path of vcvars64.bat.")
        return path
    pf = Path(os.getenv("ProgramFiles", "C:/Program Files"))
    pf86 = Path(os.getenv("ProgramFiles(x86)", "C:/Program Files (x86)"))
    finder = pf86 / "Microsoft Visual Studio/Installer/vswhere.exe"
    roots = [root / "Microsoft Visual Studio/2022" / edition
             for root in (pf, pf86) for edition in ("Community", "BuildTools", "Professional", "Enterprise")]
    if finder.exists():
        found = _output([str(finder), "-products", "*", "-version", "[17,18)",
                         "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"])
        if found:
            roots.extend(map(Path, found.splitlines()))
    for root in roots:
        vc = root / "VC/Auxiliary/Build/vcvars64.bat"
        if vc.is_file() and any((root / "VC/Tools/MSVC").glob("*/bin/Hostx64/x64/cl.exe")):
            return vc
    raise RuntimeError("Install Visual Studio 2022 Build Tools with Desktop development with C++ and Windows SDK.")


def linux_compilers(cuda):
    """Follow explicit compiler choices, otherwise respect nvcc's host_config limit."""
    cc, cxx = os.getenv("CC"), os.getenv("CXX")
    host = os.getenv("CUDAHOSTCXX")
    if not (cc or cxx or host) and cuda:
        root = Path(cuda).resolve().parents[1]
        for header in (root / "include/crt/host_config.h", root / "targets/x86_64-linux/include/crt/host_config.h"):
            if header.is_file():
                m = re.search(r"#if\s+__GNUC__\s*>\s*(\d+)", header.read_text(errors="replace"))
                version = _output(["g++", "-dumpversion"]).split(".")[0]
                if m and version.isdigit() and int(version) > int(m[1]):
                    for n in range(int(m[1]), 8, -1):
                        if shutil.which(f"gcc-{n}") and shutil.which(f"g++-{n}"):
                            return f"gcc-{n}", f"g++-{n}", f"g++-{n}"
                    raise RuntimeError(f"Install gcc-{m[1]} and g++-{m[1]} or select a compatible CUDAHOSTCXX.")
                break
    return cc or "gcc", cxx or "g++", host or cxx or "g++"


def inspect(python=None, arch=None):
    gpu = gpu_info(python)
    flags = cpu_features()
    return {"platform": sys.platform, "machine": platform.machine().lower(),
            "gpu": gpu, "arch": cuda_arch(arch, gpu) if arch or gpu or os.getenv("MANA_ENGINE_CUDA_ARCH") else None,
            "cpu": cpu_level(flags), "cpu_target": cpu_target(flags), "features": flags}


def build_tool_bin():
    from mana_engine import layout
    return layout.runtime_path(".mana_engine", "build-tools", sys.platform + "-" + sys.implementation.cache_tag,
                               "Scripts" if os.name == "nt" else "bin")


def _build_tools(path):
    tools, missing = {}, []
    for name, package in (("cmake", "cmake>=3.24,<4"), ("ninja", "ninja>=1.11")):
        exe = shutil.which(name, path=path)
        line = _output([exe, "--version"]).splitlines()[:1] if exe else []
        version = re.match(r"(?:cmake version )?(\d+)\.(\d+)", line[0]) if line else None
        if not version or (name == "cmake" and tuple(map(int, version.groups())) < (3, 24)):
            missing.append(package)
        else:
            tools[name] = [exe, line]
    return tools, missing


def toolchain(info, need_cmake, need_cuda=True, *, extensions=False, handoff=False, install_tools=None):
    """Return a signature for cache reuse and a child-only environment override."""
    signature, env = {}, {}
    if need_cuda:
        home = os.getenv("MANA_ENGINE_TORCH_CUDA_HOME") if extensions else None
        cuda = shutil.which("nvcc", path=str(Path(home)/"bin")) if home else nvcc()
        if not cuda:
            raise RuntimeError("Install the NVIDIA CUDA Toolkit and add nvcc to PATH, or set CUDACXX.")
        if extensions:
            root = Path(cuda).resolve().parents[1]
            if handoff:
                header = root / "include/cuda_runtime_api.h"
                if not header.is_file() or "cudaGetDriverEntryPointByVersion" not in header.read_text(errors="replace"):
                    raise RuntimeError("Persistent decoder requires cudaGetDriverEntryPointByVersion. "
                                       "Set MANA_ENGINE_TORCH_CUDA_HOME to a compatible toolkit, e.g. CUDA 12.6.")
            env.update(CUDA_HOME=str(root), CUDA_PATH=str(root))
        arch = cuda_arch(info["arch"], info["gpu"])
        supported = re.findall(r"^sm_([0-9]+)$", _output([cuda, "--list-gpu-code"]), re.M)
        if arch not in supported:
            raise RuntimeError(f"nvcc cannot target sm_{arch}. Install a compatible CUDA toolkit. "
                               f"Compiler targets: {', '.join(supported) or 'unavailable'}.")
        signature.update(nvcc=cuda, cuda=_output([cuda, "--version"]), arch=arch)
        env.update(MANA_ENGINE_CUDA_ARCH=arch, CUDACXX=cuda, PATH=str(Path(cuda).parent)+os.pathsep+os.environ.get("PATH",""))
    if os.name == "nt":
        vc = vcvars()
        # An installed default version file can differ from what vcvars actually
        # selects. Key on the active toolset, including any side-by-side installs.
        output = _output([os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c",
                          "call", str(vc), ">nul", "&&", "set", "VCToolsInstallDir"])
        path = next((line.split("=",1)[1] for line in output.splitlines()
                     if line.lower().startswith("vctoolsinstalldir=")), "")
        if not path or not (Path(path)/"bin/Hostx64/x64/cl.exe").is_file():
            raise RuntimeError("Cannot activate the Visual Studio x64 compiler. Check MANA_ENGINE_VCVARS64.")
        signature.update(msvc=str(vc), toolset=path)
        env["MANA_ENGINE_VCVARS64"] = str(vc)
    else:
        cc, cxx, host = linux_compilers(signature.get("nvcc"))
        env.update(CC=cc, CXX=cxx)
        if need_cuda:
            env["CUDAHOSTCXX"] = host
        for name in dict.fromkeys((cc, cxx, host)):
            path = shutil.which(name)
            if not path:
                raise RuntimeError(f"Missing {name}. Install build-essential or set CC, CXX and CUDAHOSTCXX.")
            signature[name] = [path, _output([path,"--version"]).splitlines()[:1]]
    if need_cmake:
        path = env.get("PATH", os.environ.get("PATH", ""))
        tools, missing = _build_tools(path)
        if missing:
            # The managed Python must only be on PATH for native build children.
            path = str(build_tool_bin()) + os.pathsep + path
            tools, missing = _build_tools(path)
            if missing and install_tools:
                install_tools(missing)
                tools, missing = _build_tools(path)
            if missing:
                raise RuntimeError("Missing or unusable build tools: " + ", ".join(missing) +
                                   ". Run setup with the model selected and without --check to install them.")
            env["PATH"] = path
        signature.update(tools)
    return signature, env
