"""Build native original-encoding FP4/FP8 operators for the HF adapters."""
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

ROOT = Path(__file__).resolve().parents[1]


def main():
    build = project_path('build/hf')
    build.mkdir(parents=True,exist_ok=True)
    if _mana_engine_sys.platform.startswith("linux"):
        from linux_native import cuda_library
        cuda_library(project_path('native/hf/quant.cu'), build/'libquant_cuda.so')
        return
    arch = hardware.cuda_arch()
    vc = hardware.vcvars()
    nvcc = hardware.nvcc()
    if not vc or not nvcc:
        raise SystemExit('MSVC and CUDA nvcc are required')
    script = build/'compile.cmd'
    script.write_text('@echo off\ncall "%s"\nif errorlevel 1 exit /b 1\n'%vc+
                      f'"%s" --shared -O3 -std=c++17 -gencode arch=compute_{arch},code=sm_{arch} -gencode arch=compute_{arch},code=compute_{arch} "%s" -o "%s"\n'%
                      (nvcc,project_path('native/hf/quant.cu'),build/'quant_cuda.dll'),encoding='utf-8')
    subprocess.run([os.environ.get('COMSPEC','cmd.exe'),'/d','/c',str(script)],cwd=build,check=True)


if __name__ == '__main__':
    main()
