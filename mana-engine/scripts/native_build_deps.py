"""Reliable Ninja/MSVC header dependency detection with localized MSVC installs."""
from pathlib import Path
import hashlib,json,os,re,subprocess


def invalidate_changed_inputs(out, roots, env):
    """Catch content reversions even when restored mtimes predate object files."""
    out=Path(out).resolve();receipt=out/'native-input-content.json'
    previous=json.loads(receipt.read_text()).get('inputs',{}) if receipt.exists() else {}
    inputs={}
    for root in roots:
        for p in Path(root).rglob('*'):
            if p.is_file() and p.suffix in ('.h','.hpp','.cuh','.inc','.cpp','.cu','.c'):
                inputs[p.resolve().as_posix().casefold()]=hashlib.sha256(p.read_bytes()).hexdigest()
    changed={p for p in inputs.keys()|previous.keys() if inputs.get(p)!=previous.get(p)}
    invalidated=[]
    if changed:
        source_names={Path(p).name for p in changed if Path(p).suffix in ('.cpp','.cu','.c')}
        dependencies=subprocess.check_output(['ninja','-t','deps'],cwd=out,env=env,text=True,errors='replace')
        target=None;dirty=False
        def flush():
            if target is None or not dirty:return
            obj=(out/target).resolve()
            if not obj.is_relative_to(out):raise RuntimeError('Ninja object escapes build directory')
            if obj.is_file():os.utime(obj,(1,1));invalidated.append(str(obj.relative_to(out)))
        for line in dependencies.splitlines():
            match=re.match(r'^(.*\.obj): #deps ',line)
            if match:
                flush();target=match.group(1);dirty=Path(target).name.removesuffix('.obj').casefold() in source_names
            elif target is not None and line.startswith('    '):
                dep=(out/line.strip()).resolve().as_posix().casefold()
                dirty=dirty or dep in changed
        flush()
    result=dict(inputs=inputs,changed_inputs=sorted(changed),invalidated_objects=invalidated)
    receipt.write_text(json.dumps(result,indent=2),encoding='utf8')
    return dict(changed_inputs=len(changed),invalidated_objects=len(invalidated))

def prepare(out,env):
    if os.name!='nt':return {}
    out=Path(out);probe=out/'dependency-probe';probe.mkdir(exist_ok=True)
    header=probe/'mana_engine-dependency-probe.hpp';header.write_text('#pragma once\n',encoding='ascii')
    source=probe/'probe.cpp';source.write_text('#include "'+header.as_posix()+'"\n',encoding='ascii')
    configuration=next((out/'CMakeFiles').glob('*/CMakeCXXCompiler.cmake'))
    match=re.search(r'set\(CMAKE_CXX_COMPILER "([^"]+)"',configuration.read_text(encoding='utf8'))
    if not match:raise RuntimeError('Cannot find configured C++ compiler')
    # On Windows executable search can use the parent's PATH. Probe the exact
    # compiler cached by CMake, and use /c: /EP emits a different code page.
    run=subprocess.run([match.group(1),'/nologo','/showIncludes','/c',
        '/Fo'+str(probe/'probe.obj'),str(source)],env=env,capture_output=True,check=True)
    prefix=None
    for line in (run.stdout+b'\n'+run.stderr).splitlines():
        match=re.search(rb'[A-Za-z]:[\\/].*mana_engine-dependency-probe\.hpp',line)
        if match:prefix=line[:match.start()];break
    if not prefix or b'\n' in prefix:raise RuntimeError('Cannot detect MSVC include-dependency prefix')
    rules=out/'CMakeFiles/rules.ninja';data=rules.read_bytes()
    data,n=re.subn(rb'(?m)^msvc_deps_prefix = [^\r\n]*',lambda _:b'msvc_deps_prefix = '+prefix,data)
    if n!=1:raise RuntimeError('Ninja MSVC dependency rule not found')
    rules.write_bytes(data)
    receipt=out/'dependency-format.json';digest=hashlib.sha256(prefix).hexdigest()
    prior=json.loads(receipt.read_text()) if receipt.exists() else {}
    invalidated=0
    if prior.get('raw_prefix_sha256')!=digest:
        # Existing dependencies were parsed with the mojibake prefix. Rebuild
        # C/C++ objects once; CUDA uses NVCC depfiles and does not need this.
        for line in (out/'build.ninja').read_text(encoding='utf8').splitlines():
            match=re.match(r'build (.*\.obj): (?:CXX|C)_COMPILER__',line)
            if match:
                obj=out/match.group(1)
                if obj.is_file():os.utime(obj,(1,1));invalidated+=1
    cache=(out/'CMakeCache.txt').read_text(encoding='utf8',errors='replace')
    roots=[line.split('=',1)[1] for line in cache.splitlines() if line.startswith(('CMAKE_HOME_DIRECTORY:INTERNAL=','MANA_ENGINE_RUNTIME_DIR:PATH='))]
    if not roots:raise RuntimeError('Native input roots missing from CMake cache')
    content=invalidate_changed_inputs(out,roots,env)
    result=dict(schema=2,raw_prefix_sha256=digest,prefix_hex=prefix.hex(),invalidated_objects=invalidated,content_dependencies=content)
    receipt.write_text(json.dumps(result,indent=2));return result
