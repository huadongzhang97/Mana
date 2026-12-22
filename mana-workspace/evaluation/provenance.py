"""Reproducibility receipts without reading hundreds of GiB of payloads."""
from mana.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from mana.layout import PROJECT_ROOT
from mana_engine.api import available_memory,process_memory
from .protocol import digest


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


def source_manifest():
    from concurrent.futures import ThreadPoolExecutor
    suffixes = {'.py', '.cpp', '.cu', '.cuh', '.hpp', '.h', '.inl', '.inc', '.json'}
    entries = []
    from mana import layout
    from mana_engine.layout import python_roots
    roots = [("mana", layout.PACKAGE_ROOT), *python_roots(), ("native", project_path("native"))]
    if layout.IS_SOURCE_CHECKOUT:
        roots.extend(("mana/" + item, layout.python_path(item)) for item in layout.MODULE_DIRS)
    for folder, root in roots:
        for directory, subdirs, names in os.walk(root):
            subdirs[:] = [name for name in subdirs if name not in ('_assets', '__pycache__')]
            if folder == "mana/platform" and Path(directory) == root:
                subdirs[:] = [item for item in subdirs if item not in ("serving", "launcher")]
            for name in names:
                path = Path(directory) / name
                if path.suffix in suffixes:
                    entries.append((folder + '/' + path.relative_to(root).as_posix(), path))

    def measure(entry):
        key, path = entry
        if path.is_symlink():
            if not path.is_file():
                return None
            key = location_key(path)
        return key, file_hash(path)

    # DrvFS incurs a round trip per open. Hash independent files concurrently.
    with ThreadPoolExecutor(max_workers=8) as pool:
        files = dict(item for item in pool.map(measure, sorted(entries)) if item is not None)
    return dict(sha256=digest(files), files=files)


def weight_manifest(model):
    root=Path(model['path'])
    files=[]
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.is_symlink() or any(part.startswith('.') for part in p.relative_to(root).parts):continue
        if p.suffix.lower() not in ('.gguf','.safetensors','.bin','.json','.jinja','.txt','.model'):continue
        stat=p.stat()
        entry=dict(path=p.relative_to(root).as_posix(),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
        if stat.st_size<=8*1024*1024:
            entry['sha256']=file_hash(p)
        else:
            with p.open('rb') as f:
                head=f.read(65536);f.seek(max(0,stat.st_size-65536));tail=f.read(65536)
            entry['edge_sha256']=hashlib.sha256(head+tail).hexdigest()
        files.append(entry)
    tokenizer=[r for r in files if any(s in r['path'].lower() for s in ('tokenizer','vocab','merges','chat_template'))]
    return dict(sha256=digest(files),files=files,tokenizer_sha256=digest(tokenizer) if tokenizer else None,
                scope='metadata full hashes; payload size/mtime and first+last 64 KiB; not full payload integrity')


def system_snapshot():
    result=dict(available_memory=available_memory(),process=process_memory(),gpus=[])
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total,memory.used,utilization.gpu',
                          '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,
                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),check=True)
        for row in csv.reader(p.stdout.splitlines()):
            name,uuid,driver,total,used,util=[x.strip() for x in row]
            result['gpus'].append(dict(name=name,uuid=uuid,driver=driver,total_mib=float(total),
                                      used_mib=float(used),utilization=float(util)))
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        result['gpu_error']=str(exc)
    return result


def environment():
    return dict(os=platform.platform(),machine=platform.machine(),processor=platform.processor(),
                cpu_count=os.cpu_count(),python=sys.version,executable=sys.executable,
                thread_environment={k:os.environ.get(k) for k in
                    ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','CUDA_VISIBLE_DEVICES')},
                snapshot=system_snapshot())
