"""Build the separate GPT-OSS graph/native-service CUDA bridge."""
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
    build.mkdir(parents=True, exist_ok=True)
    if _mana_engine_sys.platform.startswith("linux"):
        from linux_native import cuda_library
        cuda_library(project_path('native/hf/gpt_native.cu'), build/'libgpt_native.so')
        return
    arch = hardware.cuda_arch()
    vc = hardware.vcvars()
    nvcc = hardware.nvcc()
    if not vc or not nvcc:
        raise SystemExit('MSVC and CUDA nvcc are required')
    source = project_path('native/hf/gpt_native.cu')
    required = (source, source.with_name('gpt_service.cpp'),
                source.with_name('gpt_service.h'), source.with_name('quant.cu'))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit('Missing native sources: ' + ', '.join(missing))
    # The bridge includes gpt_service.cpp in one translation unit. The service
    # calls the existing CPU DLL by function pointer; no AVX or OpenMP compiler
    # option is needed here. Keep the same CUDA arithmetic flags as build_hf.py.
    script = build / 'compile_gpt_native.cmd'
    script.write_text(
        '@echo off\ncall "%s"\nif errorlevel 1 exit /b 1\n' % vc
        + '"%s" --shared -O3 -std=c++17 -Xcompiler /EHsc '
        f'-gencode arch=compute_{arch},code=sm_{arch} '
        f'-gencode arch=compute_{arch},code=compute_{arch} "%s" -o "%s"\n'
        % (nvcc, source, build / 'gpt_native.dll'), encoding='utf-8')
    subprocess.run(
        [os.environ.get('COMSPEC', 'cmd.exe'), '/d', '/c', str(script)],
        cwd=build, check=True)


if __name__ == '__main__':
    main()
