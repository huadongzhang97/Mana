"""Build the GPT-OSS C++/ATen full decoder against the installed Torch runtime."""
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
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT))
    from mana_engine.dependencies import build_torch
    torch = build_torch()
    build = project_path('build/hf')
    build.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("linux"):
        from linux_native import torch_library
        torch_library(torch, project_path('native/hf/gpt_decoder.cpp'), build/'libgpt_decoder.so')
        return
    vc = hardware.vcvars()
    nvcc = hardware.nvcc()
    if not vc or not nvcc:
        raise SystemExit('MSVC and CUDA toolkit are required')
    torch_root = Path(torch.__file__).resolve().parent
    cuda_root = Path(nvcc).resolve().parent.parent
    source = project_path('native/hf/gpt_decoder.cpp')
    includes = [torch_root / 'include', torch_root / 'include/torch/csrc/api/include', cuda_root / 'include']
    libs = [torch_root / 'lib', cuda_root / 'lib/x64']
    command = ['cl', '/nologo', '/LD', '/O2', '/MD', '/EHsc', '/std:c++17',
               '/DNOMINMAX', '/DWIN32_LEAN_AND_MEAN', '/utf-8', '/wd4251', '/wd4275']
    command += ['/I'+str(path) for path in includes]
    command += [str(source), '/link', '/OUT:'+str(build / 'gpt_decoder.dll')]
    command += ['/LIBPATH:'+str(path) for path in libs]
    command += ['torch.lib', 'torch_cpu.lib', 'torch_cuda.lib', 'c10.lib', 'c10_cuda.lib', 'cudart.lib']
    script = build / 'compile_gpt_decoder.cmd'
    script.write_text('@echo off\ncall "'+str(vc)+'"\nif errorlevel 1 exit /b 1\n'
                      +subprocess.list2cmdline(command)+'\n', encoding='utf-8')
    subprocess.run([os.environ.get('COMSPEC', 'cmd.exe'), '/d', '/c', str(script)], cwd=build, check=True)


if __name__ == '__main__':
    main()
