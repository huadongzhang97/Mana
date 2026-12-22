"""Build the standalone CUDA DeepSeek FP4/FP8 kernels."""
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
import argparse
import shutil
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device-cache',action='store_true',help='also build the experimental GPU-owned cache')
    args=p.parse_args()
    build=project_path('build/deepseek');build.mkdir(parents=True,exist_ok=True)
    if _mana_engine_sys.platform.startswith("linux"):
        from linux_native import cuda_library
        cuda_library(project_path('native/deepseek/quant.cu'), build/'libquant_cuda.so', '--fmad=false')
        if args.device_cache:
            cuda_library(project_path('native/deepseek/device.cu'), build/'libdevice_cuda.so', '--fmad=false')
        return
    arch = hardware.cuda_arch()
    vc = hardware.vcvars()
    nvcc=hardware.nvcc()
    if not vc or not nvcc: raise SystemExit('MSVC and CUDA nvcc are required')
    script=build/'compile.cmd'
    body='@echo off\ncall "%s"\nif errorlevel 1 exit /b 1\n'%vc+(
        f'"%s" --shared -O3 --fmad=false -std=c++17 -gencode arch=compute_{arch},code=sm_{arch} -gencode arch=compute_{arch},code=compute_{arch} "%s" -o "%s"\n'%
        (nvcc,project_path('native/deepseek/quant.cu'),build/'quant_cuda.dll'))
    if args.device_cache:
        body+='if errorlevel 1 exit /b 1\n'
        body+=f'"%s" --shared -O3 --fmad=false -std=c++17 -gencode arch=compute_{arch},code=sm_{arch} -gencode arch=compute_{arch},code=compute_{arch} "%s" -o "%s"\n'%(
            nvcc,project_path('native/deepseek/device.cu'),build/'device_cuda.dll')
    script.write_text(body,encoding='utf-8')
    subprocess.run([os.environ.get('COMSPEC','cmd.exe'),'/d','/c',str(script)],cwd=build,check=True)


if __name__=='__main__':main()
