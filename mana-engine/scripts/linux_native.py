"""Linux compiler and linker settings for Mana Engine's native libraries."""
import os
from pathlib import Path
import subprocess
import tempfile
from mana_engine import hardware


def _build(command, output):
    """Publish the library only after the linker finishes successfully."""
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        result = Path(tmp) / output.name
        subprocess.run([*command, "-o", str(result)], check=True)
        result.replace(output)


def cuda_library(source, output, *flags):
    arch = hardware.cuda_arch()
    args = [hardware.nvcc() or "nvcc", "--shared", "-O3", "-std=c++17",
            "-Xcompiler=-fPIC", f"-gencode=arch=compute_{arch},code=sm_{arch}",
            f"-gencode=arch=compute_{arch},code=compute_{arch}"]
    if os.environ.get("CUDAHOSTCXX"):
        args.extend(["-ccbin", os.environ["CUDAHOSTCXX"]])
    if Path(source).suffix == ".cpp":
        args.extend(["-x", "cu"])
    _build([*args, str(source), *flags], output)


def cpu_library(source, output, *flags):
    _build([os.environ.get("CXX", "c++"), "-shared", "-fPIC", "-O3", "-std=c++17",
            "-pthread", "-fopenmp", "-ffp-contract=off", str(source), *flags], output)


def torch_library(torch, source, output):
    from torch.utils.cpp_extension import include_paths, library_paths
    includes = include_paths(device_type="cuda")
    libraries = library_paths(device_type="cuda")
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    flags = [f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *(["-mavx2", "-mfma", "-mno-avx512f"] if hardware.cpu_target()=="avx2" else ["-march=native"]),
             *["-I" + path for path in includes], *["-L" + path for path in libraries],
             *["-Wl,-rpath," + path for path in libraries],
             "-ltorch", "-ltorch_cpu", "-ltorch_cuda", "-lc10", "-lc10_cuda", "-lcudart"]
    cpu_library(source, output, *flags)
