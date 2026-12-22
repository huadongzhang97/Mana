"""Build native operators used by the three compiled decode programs."""
import sys as _mana_engine_sys
from pathlib import Path as _ManaEnginePath
_mana_engine_assets = _ManaEnginePath(__file__).resolve().parents[1]
_mana_engine_import_root = (_mana_engine_assets if (_mana_engine_assets / 'mana_engine.py').is_file()
                        else _mana_engine_assets.parent.parent)
if 'mana_engine' not in _mana_engine_sys.modules:
    _mana_engine_sys.path.insert(0, str(_mana_engine_import_root))
from mana_engine import hardware
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import os
from pathlib import Path
import shutil
import subprocess
import sys
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0,str(ROOT))
    from mana_engine.dependencies import build_torch
    torch=build_torch()
    build=project_path('build/hf')
    build.mkdir(parents=True,exist_ok=True)
    source=project_path('native/hf/decode_runtime.cpp')
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    dependencies={location_key(p):hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (project_path('native/hf/decode_handoff.h'),project_path('native/hf/decode_handoff.inl'),project_path('native/hf/decode_device.cu'),project_path('native/hf/decode_attention.cuh'))}
    if os.name == "nt":
        arch = hardware.cuda_arch()
        vc = hardware.vcvars()
        cuda=Path(hardware.nvcc()).resolve().parent.parent
        tr=Path(torch.__file__).resolve().parent
        command=['cl','/nologo','/LD','/O2','/MD','/EHsc','/std:c++17','/DNOMINMAX',
                 '/DWIN32_LEAN_AND_MEAN','/utf-8','/wd4251','/wd4275']
        command+=['/I'+str(p) for p in (tr/'include',tr/'include/torch/csrc/api/include',cuda/'include')]
        command+=[str(source),'/link','/OUT:'+str(build/'decode_runtime.dll')]
        command+=['/LIBPATH:'+str(p) for p in (tr/'lib',cuda/'lib/x64')]
        command+=['torch.lib','torch_cpu.lib','torch_cuda.lib','c10.lib','c10_cuda.lib','cudart.lib']
        script=build/'compile_decode_runtime.cmd'
        device=[str(cuda/'bin/nvcc.exe'),'-shared','-O3','-std=c++17',
                f'-gencode=arch=compute_{arch},code=sm_{arch}',f'-gencode=arch=compute_{arch},code=compute_{arch}',
                str(project_path('native/hf/decode_device.cu')),'-o',str(build/'decode_device.dll')]
        script.write_text('@echo off\ncall "'+str(vc)+'"\nif errorlevel 1 exit /b 1\n'
                          +subprocess.list2cmdline(command)+'\nif errorlevel 1 exit /b 1\n'
                          +subprocess.list2cmdline(device)+'\n',encoding='utf-8')
        subprocess.run([os.environ.get('COMSPEC','cmd.exe'),'/d','/c',str(script)],cwd=build,check=True)
    else:
        from linux_native import cuda_library, torch_library
        torch_library(torch, source, build/'libdecode_runtime.so')
        cuda_library(project_path('native/hf/decode_device.cu'), build/'libdecode_device.so')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=source_hash:
        raise RuntimeError('native decoder source changed during compilation; rebuild required')
    if any(hashlib.sha256((project_path(p)).read_bytes()).hexdigest()!=h for p,h in dependencies.items()):
        raise RuntimeError('decoder dependencies changed during compilation')
    (build/'decode_runtime_manifest.json').write_text(json.dumps({
        'source_sha256':source_hash,
        'dll_sha256':hashlib.sha256(native_artifact_path('build/hf/decode_runtime.dll').read_bytes()).hexdigest(),
        'dependencies':dependencies,
        'device_dll_sha256':hashlib.sha256(native_artifact_path('build/hf/decode_device.dll').read_bytes()).hexdigest()
    },indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
