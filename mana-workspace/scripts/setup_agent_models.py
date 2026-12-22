"""Download pinned auxiliary models into the shared Mana runtime directory (no inference-time downloads)."""
import sys as _mana_sys
from pathlib import Path as _MANAPath
_mana_assets = _MANAPath(__file__).resolve().parents[1]
_mana_import_root = (_mana_assets if (_mana_assets / 'mana.py').is_file()
                        else _mana_assets.parent.parent)
_mana_sys.path.insert(0, str(_mana_import_root))
from mana.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import argparse
import hashlib
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
import requests

ROOT=Path(__file__).resolve().parents[1]
MODELS={
 'vision':('HuggingFaceTB/SmolVLM-256M-Instruct','7e3e67edbbed1bf9888184d9df282b700a323964',
           ['*.json','model.safetensors','merges.txt']),
 'embeddings':('Xenova/paraphrase-multilingual-MiniLM-L12-v2','2c4055b12046f11709e9df2c122e59ffbdc2f900',
               ['tokenizer.json','config.json','onnx/model_quantized.onnx']),
}

def download(name):
    import fnmatch
    repo,rev,patterns=MODELS[name];folder=project_path('.agent-models')/name
    meta=requests.get('https://huggingface.co/api/models/'+repo+'/revision/'+rev,params={'blobs':'true'},timeout=60)
    meta.raise_for_status();rows=meta.json()['siblings'];manifest=[]
    for row in rows:
        file=row['rfilename']
        if not any(fnmatch.fnmatch(file,p) for p in patterns) or ('/' in file and name=='vision'):continue
        if "/" in file and file!="onnx/model_quantized.onnx" or "\\" in file or ":" in file or file.startswith("."):
            raise ValueError("Invalid model file")
        target=folder/file;target.parent.mkdir(parents=True,exist_ok=True)
        expected=row.get('lfs',{}).get('sha256');size=row.get('size')
        def digest(path):
            h=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
            return h.hexdigest()
        if not target.is_file() or size and target.stat().st_size!=size or expected and digest(target)!=expected:
            print(name+': '+file,flush=True)
            part=target.with_name(target.name+'.part')
            with requests.get('https://huggingface.co/'+repo+'/resolve/'+rev+'/'+file,stream=True,timeout=(30,120)) as r:
                r.raise_for_status()
                with part.open('wb') as f:
                    for block in r.iter_content(1024*1024):f.write(block)
            if size and part.stat().st_size!=size:raise ValueError('download size mismatch')
            if expected and digest(part)!=expected:raise ValueError('download hash mismatch')
            part.replace(target)
        manifest.append(dict(file=file,bytes=target.stat().st_size,sha256=digest(target)))
    required = {"embeddings":{"onnx/model_quantized.onnx","tokenizer.json"},
                "vision":{"config.json","model.safetensors","tokenizer.json","preprocessor_config.json"}}
    if not required[name].issubset({r["file"] for r in manifest}):
        raise ValueError("Model snapshot is incomplete")
    (folder/'manifest.json').write_text(json.dumps(dict(repository=repo,revision=rev,files=manifest),indent=2),encoding='utf-8')
    print(name+': ready, '+str(sum(r['bytes'] for r in manifest))+' bytes',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--only',choices=list(MODELS));a=p.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(download,[a.only] if a.only else MODELS))
