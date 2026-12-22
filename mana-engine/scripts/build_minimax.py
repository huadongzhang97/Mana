"""Build MiniMax GGUF kernels against the project's pinned GGML dependency."""
import sys as _mana_engine_sys
from pathlib import Path as _ManaEnginePath
_mana_engine_assets = _ManaEnginePath(__file__).resolve().parents[1]
_mana_engine_import_root = (_mana_engine_assets if (_mana_engine_assets / 'mana_engine.py').is_file()
                        else _mana_engine_assets.parent.parent)
if 'mana_engine' not in _mana_engine_sys.modules:
    _mana_engine_sys.path.insert(0, str(_mana_engine_import_root))
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request
import zipfile

from mana_engine import hardware
from mana_engine.layout import project_path

REVISION = '3cf03257f219afbe7334045ff7c6a06ac68c627d'
ARCHIVE_SHA256 = 'cbe23c594282ead2937abb3f008e51fcec4609d9256652fff42c7cc1c21ea47b'


def ggml_source(build):
    archive = build / (REVISION + '.zip')
    download = not archive.exists()
    candidate = archive.with_suffix('.part') if download else archive
    if download:
        urllib.request.urlretrieve('https://codeload.github.com/ggml-org/llama.cpp/zip/' + REVISION, candidate)
    if hashlib.sha256(candidate.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError('GGML source archive checksum mismatch')
    if download:
        candidate.replace(archive)
    source = build / ('llama.cpp-' + REVISION)
    if not (source / 'ggml/CMakeLists.txt').is_file():
        with zipfile.ZipFile(archive) as z:
            z.extractall(build)
    return source


def main():
    build = project_path('build/minimax')
    build.mkdir(parents=True, exist_ok=True)
    source = ggml_source(build)
    if os.name == 'posix':
        from linux_native import cpu_library, cuda_library

        avx2 = hardware.cpu_target()=='avx2'
        out = build/('ggml-build-avx2' if avx2 else 'ggml-build')
        subprocess.run(['cmake','-S',str(source),'-B',str(out),'-G','Ninja',
                        '-DCMAKE_BUILD_TYPE=Release','-DBUILD_SHARED_LIBS=ON',
                        *(['-DGGML_NATIVE=OFF','-DGGML_AVX2=ON','-DGGML_AVX512=OFF','-DGGML_BMI2=OFF'] if avx2 else []),
                        '-DGGML_CUDA=OFF','-DLLAMA_BUILD_TESTS=OFF','-DLLAMA_BUILD_EXAMPLES=OFF',
                        '-DLLAMA_CURL=OFF'],check=True)
        subprocess.run(['cmake','--build',str(out),'--target','ggml-cpu','-j','8'],check=True)
        cpu_lib = next(out.rglob('libggml-cpu.so')).parent
        cpu_library(project_path('native/minimax/quant.cpp'), build/'libquant_cpu.so',
                    '-I'+str(source/'ggml/include'), '-L'+str(cpu_lib),
                    '-Wl,-rpath,$ORIGIN/'+os.path.relpath(cpu_lib,build), '-lggml-cpu','-lggml-base')
        cuda_library(project_path('native/minimax/quant.cu'), build/'libquant_cuda.so','--fmad=false')
        return
    arch = hardware.cuda_arch()
    vc = hardware.vcvars()
    nvcc = hardware.nvcc()
    if not vc or not nvcc or not shutil.which('cmake') or not shutil.which('ninja'):
        raise SystemExit('Requires MSVC, CUDA nvcc, CMake and Ninja')
    out = build / 'ggml-build-msvc'
    lib = out / 'ggml/src'
    script = build / 'compile.cmd'
    script.write_text('@echo off\ncall "%s"\nif errorlevel 1 exit /b 1\n' % vc +
        'cmake -S "%s" -B "%s" -G Ninja -DCMAKE_BUILD_TYPE=Release '
        '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded -DBUILD_SHARED_LIBS=OFF '
        '-DGGML_STATIC=ON -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DGGML_OPENMP=OFF '
        '-DGGML_LLAMAFILE=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_TESTS=OFF '
        '-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF\n' % (source, out) +
        'if errorlevel 1 exit /b 1\ncmake --build "%s" --target ggml-cpu -j 8\n' % out +
        'if errorlevel 1 exit /b 1\n' +
        'cl /nologo /LD /MT /O2 /openmp /EHsc /std:c++17 /I"%s" "%s" "%s" "%s" advapi32.lib /link /OUT:"%s"\n' %
        (source/'ggml/include', project_path('native/minimax/quant.cpp'), lib/'ggml-cpu.lib', lib/'ggml-base.lib', build/'quant_cpu.dll') +
        'if errorlevel 1 exit /b 1\n' +
        f'"%s" --shared -O3 --fmad=false -std=c++17 -gencode arch=compute_{arch},code=sm_{arch} -gencode arch=compute_{arch},code=compute_{arch} "%s" -o "%s"\n' %
        (nvcc, project_path('native/minimax/quant.cu'), build/'quant_cuda.dll'), encoding='utf-8')
    subprocess.run([os.environ.get('COMSPEC','cmd.exe'), '/d','/c',str(script)],cwd=build,check=True)


if __name__ == '__main__':
    main()
