"""Build the pinned V4.1 executor and Mana Engine's native cache overlay."""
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
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))


def compiler_environment():
    if os.name!='nt':return os.environ.copy()
    env=os.environ.copy();env['VSLANG']='1033'
    vc = hardware.vcvars()
    if vc is None:raise RuntimeError('MSVC 2022 not found')
    batch=project_path('build/deepseek41/compiler-env.cmd')
    batch.write_text('@echo off\ncall "'+str(vc)+'" >nul\nif errorlevel 1 exit /b 1\nset\n',encoding='utf-8')
    output=subprocess.check_output([env.get('COMSPEC','cmd.exe'),'/d','/c',str(batch)],text=True,errors='replace',env=env)
    for line in output.splitlines():
        if '=' in line and not line.startswith('='):
            key,value=line.split('=',1);env[key]=value
    return env


def build(arch=None,jobs=8,cpu_vnni='auto',profile='shared'):
    arch = hardware.cuda_arch(arch)
    host = hardware.inspect(arch=arch)
    avx2 = host["cpu_target"] == "avx2"
    if avx2 and cpu_vnni == "on":
        raise RuntimeError("VNNI cannot be enabled on the AVX2 target")
    if host['cpu'] == 'baseline':
        raise RuntimeError("These GGUF workers require AVX2 and FMA.")
    tools, settings = hardware.toolchain(host, True)
    os.environ.update(settings)
    # GGML_NATIVE and the optional VNNI probe are cached by CMake. Never
    # reuse those probe results after moving to another CPU or compiler.
    target = hardware.fingerprint(host,tools,cpu_vnni)
    if profile not in ('shared','qwen','qwen8','route4','route8'):raise ValueError('unknown native profile')
    from mana_engine.backends.shared.native_build import source_fingerprint
    build_input_fingerprint=source_fingerprint(profile)
    specialize=os.name=='nt' or (sys.platform.startswith('linux') and os.environ.get('MANA_ENGINE_SHARE_NATIVE_OBJECTS','1')=='1')
    if profile!='shared' and specialize:
        from mana_engine.backends.shared.native_build import native_build
        try:parent=native_build('shared')
        except (RuntimeError,FileNotFoundError):parent=None
        if parent is None or parent.get('build_target')!=target or not (Path(parent['engine']).parents[1]/'build.ninja').exists():
            build(arch,jobs,cpu_vnni,profile='shared')
    base=project_path('build/deepseek41' if profile=='shared' else 'build/qwen-gguf' if profile=='qwen' else 'build/gguf-'+profile);base.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('mana_engine41_patch',project_path('native/deepseek41/patch.py'))
    patch=importlib.util.module_from_spec(spec);spec.loader.exec_module(patch)
    archive=base/(patch.REVISION+'.zip')
    cached=project_path('build/deepseek41')/(patch.REVISION+'.zip')
    if not archive.exists() and cached.exists():
        import shutil;shutil.copyfile(cached,archive)
    if not archive.exists():
        part=archive.with_suffix('.zip.part')
        urllib.request.urlretrieve('https://codeload.github.com/danielhanchen/llama.cpp/zip/'+patch.REVISION,part)
        part.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=patch.ARCHIVE_SHA256:
        raise RuntimeError('pinned V4.1 source archive checksum mismatch')
    source=base/('llama.cpp-'+patch.REVISION)
    if not (source/'CMakeLists.txt').exists():
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                resolved=(base/name).resolve()
                if base.resolve() not in resolved.parents:raise ValueError('archive path escapes build directory')
            z.extractall(base)
    # Preserve mtimes of unchanged generated files so fixing one overlay does
    # not recompile every CUDA arithmetic template.
    prior={p:(hashlib.sha256(p.read_bytes()).digest(),p.stat().st_atime_ns,p.stat().st_mtime_ns)
           for p in source.rglob('*') if p.is_file() and p.suffix in ('.h','.hpp','.cuh','.cpp','.cu','.c','.txt')}
    files=patch.apply(source,archive)
    group_spec=importlib.util.spec_from_file_location('mana_engine_grouped_patch',project_path('native/deepseek41/grouped_patch.py'))
    grouped=importlib.util.module_from_spec(group_spec);group_spec.loader.exec_module(grouped);grouped.apply(source,profile)
    overlay=project_path('native/qwen/gguf' if profile in ('qwen','qwen8') else 'native/deepseek41')
    for p,(digest,atime,mtime) in prior.items():
        if p.exists() and hashlib.sha256(p.read_bytes()).digest()==digest:
            os.utime(p,ns=(atime,mtime))
    env=compiler_environment();out=base/('cmake' if profile=='shared' else 'cmake-product');log=base/'build.log'
    # CMake caches absolute source paths. A reorganized checkout must not reuse
    # the old directory's build graph; preserve it for reproducibility instead.
    stamp=base/'build-target.txt'
    if stamp.is_file() and stamp.read_text().strip()!=target:
        out=base/('cmake-'+target[:12])
    cache_file=out/'CMakeCache.txt'
    if cache_file.exists():
        home=next((x.split('=',1)[1] for x in cache_file.read_text(encoding='utf8',errors='replace').splitlines()
                   if x.startswith('CMAKE_HOME_DIRECTORY:INTERNAL=')),None)
        expected=project_path('native/deepseek41').resolve()
        if home and Path(home).resolve()!=expected:
            out=base/('cmake-'+hashlib.sha256((str(expected)+target).encode()).hexdigest()[:12])

    commands=[['cmake','-S',str(project_path('native/deepseek41')),'-B',str(out),'-G','Ninja',
        '-DCMAKE_BUILD_TYPE=Release','-DMANA_ENGINE_ROUTED_EXPERTS='+str({'shared':6,'qwen':10,'qwen8':8,'route4':4,'route8':8}[profile]),'-DMANA_ENGINE_RUNTIME_DIR='+str(overlay),'-DMANA_ENGINE41_CPU_VNNI='+cpu_vnni.upper(),'-DMANA_ENGINE_DSV41_SOURCE='+str(source),'-DGGML_CUDA=ON',
        '-DGGML_CUDA_GRAPHS=ON','-DGGML_CCACHE=OFF',
        *(['-DGGML_NATIVE=OFF','-DGGML_AVX2=ON','-DGGML_FMA=ON','-DGGML_AVX512=OFF',
           '-DGGML_AVX512_VNNI=OFF','-DGGML_BMI2=OFF'] if avx2 else ['-DGGML_NATIVE=ON']),
        '-DCMAKE_CUDA_ARCHITECTURES='+arch,'-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared'],
        ['cmake','--build',str(out),'--target','mana_engine-deepseek41','mana_engine41-storage-test','mana_engine41-policy-test','mana_engine41-pressure-test','mana_engine41-hybrid-test','mana_engine41-row-team-test','mana_engine41-device-route-test','mana_engine41-device-split-test','mana_engine41-demand-route-test','mana_engine41-host-cache-test','mana_engine41-fp8-test','mana_engine41-joint-state-test','mana_engine41-storage-adaptive-test','-j',str(jobs)]]
    if profile == 'shared':
        commands[1].insert(-2, 'mana_engine41-prepared-test')
    print('Building native V4.1; log: '+str(log),flush=True)
    with log.open('w',encoding='utf-8') as f:
        for index,command in enumerate(commands):
            if profile!='shared' and index==1 and specialize:
                import native_specialize
                parent_record=project_path('build/deepseek41/engine.json')
                if os.name=='nt':
                    native_specialize.build(out,env,f,parent_record,jobs)
                else:
                    native_specialize.build_linux(out,env,f,parent_record,jobs)
                continue
            if index == 1 and profile != 'shared':
                # The storage/route fixtures use the shared profile's six-expert ABI.
                command = ['cmake','--build',str(out),'--target','mana_engine-deepseek41','-j',str(jobs)]
            if command[:2]==['cmake','--build']:
                import native_build_deps
                dependency_receipt=native_build_deps.prepare(out,env)
            result=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT);f.flush()
            if result.returncode:
                text=log.read_text(encoding='utf-8',errors='replace').splitlines()
                errors=[x for x in text if 'error' in x.lower() or 'FAILED:' in x]
                print('\n'.join(errors[-20:] or text[-20:]));raise RuntimeError('native V4.1 build failed')
    from mana_engine.backends.shared.native_build import source_fingerprint
    exe=out/'bin'/('mana_engine-deepseek41.exe' if os.name=='nt' else 'mana_engine-deepseek41')
    cache=(out/'CMakeCache.txt').read_text(encoding='utf-8',errors='replace')
    vnni_enabled=any(line.startswith('GGML_AVX512_VNNI:BOOL=') and line.split('=',1)[1].upper() in ('ON','TRUE','1','YES') for line in cache.splitlines())
    if source_fingerprint(profile)!=build_input_fingerprint:
        raise RuntimeError('Native sources changed during compilation; rebuild before issuing a receipt')
    record=dict(engine=str(exe),engine_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        source_revision=patch.REVISION,source_archive_sha256=patch.ARCHIVE_SHA256,
        source_url='https://github.com/ggml-org/llama.cpp/pull/30817',
        overlay_sha256=source_fingerprint(profile),profile=profile,cpu_vnni=cpu_vnni,cpu_vnni_enabled=vnni_enabled,patched_files=files,cuda_architectures=arch,build_log=str(log))
    record.update(build_target=target,cpu_features=host['features'],cpu_target=host['cpu_target'],
                  prepared_isa='avx512-vnni' if vnni_enabled else 'avx2')
    if not stamp.exists():
        stamp.write_text(target)
    receipt=base/'engine.json.tmp'
    receipt.write_text(json.dumps(record,indent=2),encoding='utf-8')
    receipt.replace(base/'engine.json')
    print('Built: '+str(exe))


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(errors='replace')
    p=argparse.ArgumentParser();p.add_argument('--arch',default=None);p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--profile',choices=['shared','qwen','qwen8','route4','route8'],default='shared')
    p.add_argument('--cpu-vnni',choices=['auto','on','off'],default='auto')
    a=p.parse_args();build(a.arch,a.jobs,a.cpu_vnni,a.profile)
