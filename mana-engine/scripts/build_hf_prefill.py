"""Build the independent bounded original-MXFP4 GPU prefill pipeline."""
import sys as _mana_engine_sys
from pathlib import Path as _ManaEnginePath
_mana_engine_assets = _ManaEnginePath(__file__).resolve().parents[1]
_mana_engine_import_root = (_mana_engine_assets if (_mana_engine_assets / 'mana_engine.py').is_file()
                        else _mana_engine_assets.parent.parent)
if 'mana_engine' not in _mana_engine_sys.modules:
    _mana_engine_sys.path.insert(0, str(_mana_engine_import_root))
from mana_engine import hardware
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=native_artifact_path('build/hf/gpt_prefill.dll'))
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    source = project_path('native/hf/gpt_prefill_pipeline.cu')
    if os.name == "nt":
        arch = hardware.cuda_arch()
        vc = hardware.vcvars()
        nvcc = hardware.nvcc()
        if not vc or not nvcc:
            raise SystemExit('MSVC and CUDA nvcc are required')
        script = output.parent / 'compile_gpt_prefill.cmd'
        script.write_text('@echo off\ncall "%s"\nif errorlevel 1 exit /b 1\n' % vc +
            f'"%s" --shared -O3 -std=c++17 -gencode arch=compute_{arch},code=sm_{arch} '
            f'-gencode arch=compute_{arch},code=compute_{arch} "%s" -lcublas -o "%s"\n' %
            (nvcc, source, output), encoding='utf-8')
        subprocess.run([os.environ.get('COMSPEC', 'cmd.exe'), '/d', '/c', str(script)],
                       cwd=output.parent, check=True)
    else:
        from linux_native import cuda_library
        cuda_library(source, output, '-lcublas')
    paths = [source, source.with_suffix('.h'), Path(__file__).resolve(), output]
    output.with_suffix('.build.json').write_text(json.dumps(dict(
        abi=1, files={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}),
        indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
