"""Build a small cuBLAS expert backend using the installed CUDA toolkit."""
import sys as _mana_engine_sys
from pathlib import Path as _ManaEnginePath
_mana_engine_assets = _ManaEnginePath(__file__).resolve().parents[1]
_mana_engine_import_root = (_mana_engine_assets if (_mana_engine_assets / 'mana_engine.py').is_file()
                        else _mana_engine_assets.parent.parent)
if 'mana_engine' not in _mana_engine_sys.modules:
    _mana_engine_sys.path.insert(0, str(_mana_engine_import_root))
from mana_engine import hardware
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import os
import shutil
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
build = project_path("build")
build.mkdir(exist_ok=True)
nvcc = hardware.nvcc()
if not nvcc:
    raise SystemExit("nvcc unavailable; install a CUDA toolkit or use --device cpu")
source = project_path("native") / "expert.cu"
if os.name == "nt":
    arch = hardware.cuda_arch()
    vcvars = hardware.vcvars()
    if vcvars is None:
        raise SystemExit("MSVC vcvars64.bat not found")
    command = build / "compile_cuda.cmd"
    command.write_text(f'@echo off\ncall "%s"\nif errorlevel 1 exit /b 1\n"%s" --shared -O3 -std=c++17 -gencode arch=compute_{arch},code=sm_{arch} -gencode arch=compute_{arch},code=compute_{arch} "%s" -o "%s" -lcublas\n' %
                       (vcvars, nvcc, source, build / "mana_engine_cuda.dll"), encoding="utf-8")
    subprocess.run([os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", str(command)], cwd=build, check=True)
else:
    from linux_native import cuda_library
    cuda_library(source, build / "libmana_engine_cuda.so", "-lcublas")
