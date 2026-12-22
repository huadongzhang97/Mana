"""Build the F32-activation GGUF CPU expert kernel; no activation quantization."""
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
import subprocess
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    isa_flags = hardware.expert_flags()
    build=project_path('build/minimax')
    build.mkdir(parents=True,exist_ok=True)
    source=project_path('native/minimax/cpu_ffn.cpp')
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    if os.name == "nt":
        vc = hardware.vcvars()
        command=build/'compile_cpu_ffn.cmd'
        command.write_text('@echo off\ncall "%s"\nif errorlevel 1 exit /b 1\n'%vc+
            'cl /nologo /LD /MT /O2 %s /openmp /EHsc /std:c++17 /fp:precise "%s" /link /OUT:"%s"\n'%
            (' '.join(isa_flags),source,build/'cpu_ffn.dll'),encoding='utf-8')
        subprocess.run([os.environ.get('COMSPEC','cmd.exe'),'/d','/c',str(command)],cwd=build,check=True)
    else:
        from linux_native import cpu_library
        cpu_library(source, build/'libcpu_ffn.so', *isa_flags)
    assert before==hashlib.sha256(source.read_bytes()).hexdigest()
    (build/'cpu_ffn_manifest.json').write_text(json.dumps(dict(source_sha256=before,
        simd_sha256=hashlib.sha256(project_path("native/expert_simd.h").read_bytes()).hexdigest(),
        library_sha256=hashlib.sha256(native_artifact_path('build/minimax/cpu_ffn.dll').read_bytes()).hexdigest()),indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
