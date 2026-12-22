"""Build only the experimental runtime-only CUDA helper; never runs a GPU test."""
import sys as _mana_engine_sys
from pathlib import Path as _ManaEnginePath
_mana_engine_assets = _ManaEnginePath(__file__).resolve().parents[1]
_mana_engine_import_root = (_mana_engine_assets if (_mana_engine_assets / 'mana_engine.py').is_file()
                        else _mana_engine_assets.parent.parent)
if 'mana_engine' not in _mana_engine_sys.modules:
    _mana_engine_sys.path.insert(0, str(_mana_engine_import_root))
from mana_engine import hardware
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import argparse
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', default=None)
    parser.add_argument('--nvcc', default=hardware.nvcc())
    args = parser.parse_args()
    if args.arch is None:
        args.arch = 'sm_' + hardware.cuda_arch()
    if not args.nvcc:
        raise SystemExit('CUDA nvcc is required')
    if not args.arch.startswith('sm_') or not args.arch[3:].isdigit():
        raise SystemExit('--arch must be a concrete sm_XX target')
    candidate = Path(__file__).resolve().parents[1]
    build = project_path('build/hf')
    build.mkdir(parents=True, exist_ok=True)
    source = project_path('native/hf/gpt_graph_kernels.cu')
    library = build / ('gpt_graph_kernels.dll' if os.name == 'nt' else 'libgpt_graph_kernels.so')
    # Deliberately no --use_fast_math: attention math remains FP32 exp/log,
    # and numerical comparison reports the changed reduction order explicitly.
    command = [args.nvcc, '-O3', '-std=c++17', '-lineinfo', '-arch='+args.arch,
               '--shared', str(source), '-o', str(library)]
    if os.name == 'nt':
        command += ['-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN', '-Xcompiler=/MD,/EHsc']
        vc = hardware.vcvars()
        if vc is None:
            raise SystemExit('MSVC vcvars64.bat was not found')
        script = build / 'compile_gpt_graph_kernels.cmd'
        script.write_text('@echo off\ncall "'+str(vc)+'"\nif errorlevel 1 exit /b 1\n'
                          +subprocess.list2cmdline(command)+'\n', encoding='utf-8')
        command = [os.environ.get('COMSPEC', 'cmd.exe'), '/d', '/c', str(script)]
    else:
        command += ['-Xcompiler=-fPIC']
        if os.environ.get('CUDAHOSTCXX'):
            command.extend(['-ccbin', os.environ['CUDAHOSTCXX']])
    subprocess.run(command, cwd=build, check=True)
    print(library)


if __name__ == '__main__':
    main()
