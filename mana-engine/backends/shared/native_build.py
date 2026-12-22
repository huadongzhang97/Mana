"""One provenance contract for CLI, serving, and experiment callers."""
from pathlib import Path
import hashlib,json
from mana_engine.layout import project_path

def model_profile(index,environment=None):
    arch = index.meta['general.architecture']
    if arch == 'qwen4exp':
        width = index.config['expert_used_count']
        if width not in (8, 10):
            raise ValueError(f'unsupported Qwen routed expert count: {width}')
        if width==8 and environment:
            # The width-8 shared pager owns the secondary GPU banks and the
            # host-presence bitmap. The Qwen pinned-arena pager does not.
            if (environment.get('MANA_ENGINE41_ELASTIC_VICTIM_MIB','0')!='0' or
                    environment.get('MANA_ENGINE41_PROGRESSIVE_GATHER')=='1'):
                return 'route8'
        return 'qwen8' if width == 8 else 'qwen'
    return {'gpt-oss':'route4', 'minimax-m2':'route8', 'mimo2':'route8',
            'glm5-next':'route8'}.get(arch, 'shared')

def source_fingerprint(profile='shared'):
    if profile not in ('shared','qwen','qwen8','route4','route8'):raise ValueError('unknown native profile')
    roots=[project_path('native/deepseek41')]
    if profile in ('qwen','qwen8'):roots.append(project_path('native/qwen/gguf'))
    h=hashlib.sha256()
    for root in roots:
        for p in sorted(root.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.h','.cpp','.py','.txt','.inc','.cu','.cuh','.c','.hpp','.json'):
                h.update((root.name+'/'+p.relative_to(root).as_posix()).encode()+p.read_bytes())
    for name in ('build_deepseek41.py','native_specialize.py','native_build_deps.py'):
        p=project_path('scripts')/name;h.update(name.encode()+p.read_bytes())
    return h.hexdigest()

def native_build(profile='shared'):
    record=project_path(('build/deepseek41' if profile=='shared' else 'build/qwen-gguf' if profile=='qwen' else 'build/gguf-'+profile)+'/engine.json')
    if not record.exists():raise RuntimeError('Build the project executor: python scripts/build_deepseek41.py --profile '+profile)
    data=json.loads(record.read_text(encoding='utf8'))
    if data.get('profile')!=profile:raise RuntimeError('Native build profile does not match the requested architecture')
    if data.get('overlay_sha256')!=source_fingerprint(profile):raise RuntimeError('Native project source changed; rebuild with --profile '+profile)
    exe=(record.parent / data['engine']).resolve()
    data['engine']=str(exe)
    if not exe.is_relative_to(record.parent.resolve()):raise RuntimeError('Executor must come from the canonical product build directory')
    if not exe.exists():
        import sys
        from zipfile import ZipFile
        import os, tempfile, shutil
        bundled = getattr(sys, '_MEIPASS', None)
        archive = record.with_name(record.parent.name + '.zip')
        if bundled and record.resolve().is_relative_to(Path(bundled) / 'mana_engine/_assets/build') and archive.is_file():
            with tempfile.NamedTemporaryFile(dir=record.parent, delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                with ZipFile(archive) as z, z.open(exe.name) as src, temp.open('wb') as out:
                    shutil.copyfileobj(src, out)
                if hashlib.sha256(temp.read_bytes()).hexdigest() != data['engine_sha256']:
                    raise RuntimeError('Packaged native worker digest mismatch')
                temp.chmod(0o700)
                try:
                    os.replace(temp, exe)
                except PermissionError:
                    if not exe.exists(): raise
            finally:
                temp.unlink(missing_ok=True)
    if not exe.is_file() or hashlib.sha256(exe.read_bytes()).hexdigest()!=data['engine_sha256']:raise RuntimeError('Native executable does not match build receipt')
    return data
