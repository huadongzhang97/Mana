"""Build a Qwen ABI from the canonical product libraries, never experiment binaries.
The same pinned GGML math objects are shared. All objects that own the top-k
mailbox, cache, context or runner are compiled for the selected project profile.
"""
from pathlib import Path
import subprocess,json,re,hashlib

def build(out, env, log, record, jobs=4):
    parent=json.loads(record.read_text(encoding='utf8'))
    parent_exe=Path(parent['engine'])
    if hashlib.sha256(parent_exe.read_bytes()).hexdigest()!=parent['engine_sha256']:
        raise RuntimeError('shared product executable changed')
    common=parent_exe.parent.parent
    lines=(out/'build.ninja').read_text(encoding='utf8').splitlines()
    names=['runner.cpp','pager.cpp','hybrid.cpp','hybrid.cu','device_route.cu','feedback.cu','llama-moe-cache.cpp','llama-context.cpp']
    commands=[];targets={}
    def command(t):return subprocess.check_output(['ninja','-C',str(out),'-t','commands',t],env=env,text=True).splitlines()[-1]
    for name in names:
        t=next(l.split(': ')[0][6:] for l in lines if l.startswith('build ') and '/'+name+'.obj: ' in l.replace('\\','/') and ('CXX_COMPILER__' in l or 'CUDA_COMPILER__' in l))
        targets[name]=t;(out/t).parent.mkdir(parents=True,exist_ok=True)
        cmd=command(t);commands.append(cmd)
        print('PRODUCT SPECIALIZE',name,flush=True)
    # Let Ninja own dependency tracking for these objects as it does for the
    # shared target. The linker below still consumes the product libraries.
    import native_build_deps
    native_build_deps.prepare(out,env)
    subprocess.run(['ninja','-j',str(jobs),*targets.values()],cwd=out,env=env,stdout=log,
                   stderr=subprocess.STDOUT,check=True)
    lib=Path(next(v for k,v in env.items() if k.upper()=='VCTOOLSINSTALLDIR'))/'bin/Hostx64/x64/lib.exe'
    paths={'llama':Path('engine/src/llama.lib'),'ggml-cuda':Path('engine/ggml/src/ggml-cuda/ggml-cuda.lib')}
    receipts={}
    for group,rel in paths.items():
        original=common/rel;final=out/rel;final.parent.mkdir(parents=True,exist_ok=True)
        selected=[n for n in names if n!='runner.cpp' and (n.endswith('.cu') if group=='ggml-cuda' else n.endswith('.cpp'))]
        members=subprocess.check_output([str(lib),'/NOLOGO','/LIST',str(original)],env=env,text=True).splitlines()
        remove=['/REMOVE:'+next(x.strip() for x in members if x.strip().replace(chr(92),'/').split('/')[-1].lower()==n+'.obj') for n in selected]
        stripped=out/(group+'-base.lib')
        subprocess.run([str(lib),'/NOLOGO','/OUT:'+str(stripped),*remove,str(original)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([str(lib),'/NOLOGO','/OUT:'+str(final),str(stripped),*[str(out/targets[n]) for n in selected]],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        receipts[group]={'path':str(original),'sha256':hashlib.sha256(original.read_bytes()).hexdigest()}
    cmd=command('bin/mana_engine-deepseek41.exe')
    (out/'bin').mkdir(exist_ok=True)
    def resolve(m):
        rel=Path(m.group())
        return str((out if rel in paths.values() else common)/rel)
    cmd=re.sub(r'(?<![\w\\])engine\\[^\s"]+\.lib',resolve,cmd);commands.append(cmd)
    subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    (out/'specialization.json').write_text(json.dumps(dict(parent=parent,product_libraries=receipts,commands=commands),indent=2),encoding='utf8')


def build_linux(out, env, log, record, jobs):
    """Rebuild the same ABI-sensitive objects as Windows, using ELF archives.

    Opt-in for same-toolchain builds on a single machine. Ordinary standalone
    Linux builds remain available. Never mutate shared libraries or overwrite
    Ninja's own archives with a variant built outside its dependency graph.
    """
    import shlex
    import shutil
    parent=json.loads(record.read_text(encoding='utf8'))
    exe=Path(parent['engine'])
    if hashlib.sha256(exe.read_bytes()).hexdigest()!=parent['engine_sha256']:
        raise RuntimeError('shared executable changed')
    common=exe.parent.parent
    def run(args):
        return subprocess.check_output(args,env=env,text=True,cwd=out)
    def cache(path):
        return {line.split(':',1)[0]:line.split('=',1)[1]
                for line in (path/'CMakeCache.txt').read_text().splitlines()
                if line.startswith(('CMAKE_CUDA_COMPILER:', 'CMAKE_CXX_COMPILER:', 'CMAKE_BUILD_TYPE:',
                                    'CMAKE_CUDA_ARCHITECTURES:', 'CMAKE_CXX_FLAGS:', 'MANA_ENGINE41_CPU_VNNI:'))}
    if cache(out)!=cache(common):
        raise RuntimeError('profile toolchain differs from shared build')
    names=['runner.cpp','pager.cpp','hybrid.cpp','hybrid.cu','device_route.cu','feedback.cu',
           'llama-moe-cache.cpp','llama-context.cpp']
    targets=run(['ninja','-t','targets','all']).splitlines()
    objects={}
    for name in names:
        matches=[line.split(': ',1)[0] for line in targets if '/'+name+'.o: ' in line]
        if len(matches)!=1:
            raise RuntimeError('ambiguous specialization object: '+name)
        objects[name]=matches[0]
    subprocess.run(['ninja','-j',str(jobs),*objects.values()],env=env,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    private=out/'profile-archives'
    private.mkdir(exist_ok=True)
    replacements={}
    hashes={}
    for rel,cuda in [('engine/src/libllama.a',False),('engine/ggml/src/ggml-cuda/libggml-cuda.a',True)]:
        src=common/rel
        dst=private/src.name
        members=run(['ar','t',str(src)]).splitlines()
        selected=[v for k,v in objects.items() if k!='runner.cpp' and k.endswith('.cu')==cuda]
        if any(members.count(Path(v).name)!=1 for v in selected):
            raise RuntimeError('ambiguous archive member')
        shutil.copyfile(src,dst)
        run(['ar','rs',str(dst),*selected])
        hashes[rel]=hashlib.sha256(src.read_bytes()).hexdigest()
        replacements[rel]=str(dst)
    link=shlex.split(run(['ninja','-t','commands','bin/mana_engine-deepseek41']).splitlines()[-1])
    if link[:2]!=[':', '&&'] or link[-2:]!=['&&',':'] or not set(replacements).issubset(link):
        raise RuntimeError('unexpected native linker command')
    cmd=[replacements.get(x,str(common/x)) if x.startswith('engine/') and x.endswith('.a') else x
         for x in link[2:-2]]
    (out/'bin').mkdir(exist_ok=True)
    subprocess.run(cmd,env=env,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    (out/'specialization.json').write_text(json.dumps(dict(parent=parent,objects=objects,
        product_libraries=hashes,link=cmd),indent=2),encoding='utf8')
