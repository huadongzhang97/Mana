"""Build original-math persistent HF CPU expert team (AVX2/AVX-512; GPT MXFP4)."""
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
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    isa_flags = hardware.expert_flags()
    root=Path(__file__).resolve().parents[1]
    build=project_path('build/hf')
    build.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    output=(args.output or build/('hf_cpu_team.dll' if os.name=='nt' else 'libhf_cpu_team.so')).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    source=project_path('native/hf/cpu_team.cpp')
    source_files=(source,source.with_name('cpu.cpp'),project_path('native/expert_simd.h'),Path(__file__).resolve())
    def source_hashes():
        return {location_key(path):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in source_files}
    before=source_hashes()
    if os.name=='nt':
        flags='/O2 %s /openmp /EHsc /std:c++17 /fp:precise' % ' '.join(isa_flags)
        vcvars = hardware.vcvars()
        if vcvars is None:
            raise SystemExit('MSVC vcvars64.bat not found')
        command=build/'compile_hf_cpu_team.cmd'
        command.write_text('@echo off\ncall "%s"\nif errorlevel 1 exit /b 1\n'%vcvars+
            'cl /nologo /LD /O2 %s /openmp /EHsc /std:c++17 /fp:precise "%s" /link /OUT:"%s"\n'%
            (' '.join(isa_flags),source,output),encoding='utf-8')
        subprocess.run([os.environ.get('COMSPEC','cmd.exe'),'/d','/c',str(command)],cwd=build,check=True)
    else:
        flags='-O3 -std=c++17 %s -fopenmp -pthread -ffp-contract=off' % ' '.join(isa_flags)
        subprocess.run([os.environ.get('CXX','c++'),'-shared','-fPIC','-O3','-std=c++17',*isa_flags,'-fopenmp','-pthread','-ffp-contract=off',str(source),'-o',str(output)],
                       cwd=build,check=True)
    after=source_hashes()
    if before!=after:
        raise RuntimeError('CPU team sources changed during compilation; provenance refused')
    manifest=output.parent/'cpu_team_manifest.json' if args.output else build/'cpu_team_manifest.json'
    manifest.write_text(json.dumps(dict(sources=after,
        library_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        library_path=str(output),flags=flags),indent=2),encoding='utf-8')
    print('CPU team manifest: '+str(manifest))


if __name__=='__main__':
    main()
