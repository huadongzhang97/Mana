"""Download a pinned, replaceable starter image model into this project."""
import sys as _mana_sys
from pathlib import Path as _MANAPath
_mana_assets = _MANAPath(__file__).resolve().parents[1]
_mana_import_root = (_mana_assets if (_mana_assets / 'mana.py').is_file()
                        else _mana_assets.parent.parent)
_mana_sys.path.insert(0, str(_mana_import_root))
from mana.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import hashlib
import json
import os
from pathlib import Path
import shutil
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
ROOT=Path(__file__).resolve().parents[1]
REPO='segmind/tiny-sd'
REVISION='cad0bd7495fa6c4bcca01b19a723dc91627fe84f'
def main():
    target=project_path('.agent-models/image-generation')
    snapshot_download(REPO,revision=REVISION,local_dir=target,cache_dir=project_path('.hf-cache'),
        allow_patterns=['model_index.json','README.md','scheduler/*','tokenizer/*','text_encoder/*','unet/*','vae/*'],
        max_workers=3)
    # This pinned starter checkpoint predates safetensors. Convert tensor-only state
    # dictionaries once; the runtime accepts safetensors and disables remote code.
    for source in target.rglob('*.bin'):
        name='model.safetensors' if source.name=='pytorch_model.bin' else source.stem+'.safetensors'
        destination=source.with_name(name)
        if not destination.exists():
            state=torch.load(source,map_location='cpu',weights_only=True)
            if not isinstance(state,dict) or any(not isinstance(v,torch.Tensor) for v in state.values()):
                raise ValueError('Expected only tensor weights')
            save_file({k:v.contiguous() for k,v in state.items()},str(destination),metadata={'format':'pt'})
    files={str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in target.rglob('*') if p.is_file() and '.cache' not in p.parts}
    (target/'mana-model.json').write_text(json.dumps(dict(repo=REPO,revision=REVISION,license='creativeml-openrail-m',sha256=files),indent=2))
    print(json.dumps(dict(model=str(target),bytes=sum(p.stat().st_size for p in target.rglob('*') if p.is_file()))),flush=True)
if __name__=='__main__':main()
