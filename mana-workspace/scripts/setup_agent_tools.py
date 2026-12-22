"""Create a standalone per-user CPU tools environment, without system site-packages."""
import sys as _mana_sys
from pathlib import Path as _MANAPath
_mana_assets = _MANAPath(__file__).resolve().parents[1]
_mana_import_root = (_mana_assets if (_mana_assets / 'mana.py').is_file()
                        else _mana_assets.parent.parent)
_mana_sys.path.insert(0, str(_mana_import_root))
from mana.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import venv
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--skip-models',action='store_true');p.add_argument('--skip-image-model',action='store_true');a=p.parse_args()
    env=project_path('.venv-agent-tools');venv.EnvBuilder(with_pip=True,system_site_packages=False).create(env)
    python=env/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    settings=dict(os.environ,PYTHONNOUSERSITE='1')
    settings.pop('PYTHONPATH',None);settings.pop('PYTHONHOME',None)
    temp=project_path('build/agent-tools-temp');temp.mkdir(parents=True,exist_ok=True)
    settings.update(TEMP=str(temp),TMP=str(temp))
    def run(*args):subprocess.run([str(python),*args],cwd=ROOT,env=settings,check=True)
    run('-m','pip','install','--no-compile','torch==2.5.1+cpu','--index-url','https://download.pytorch.org/whl/cpu')
    run('-m','pip','install','--no-compile','-r',str(project_path('requirements-agent-tools.lock.txt')))
    run('-m','pip','check')
    # The main model process validates MCP schemas too; keep its fallback dependency local.
    run('-m','pip','install','--no-compile','--upgrade','--target',str(project_path('.reference_deps/agent')),'jsonschema==4.25.1')
    run('-c','import torch,transformers,rapidocr_onnxruntime,onnxruntime,pypdfium2,playwright;assert not torch.cuda.is_available();print("Independent CPU tool environment ready")')
    run('-m','pip','freeze','--all')
    (env/'mana-ready.json').write_text(json.dumps(dict(python=str(python),system_site_packages=False)),encoding='utf-8')
    if not a.skip_models:subprocess.run([sys.executable,str(project_path('scripts/setup_agent_models.py'))],check=True)
    if not a.skip_models and not a.skip_image_model:
        from mana.layout import SOURCE_ROOT
        from mana_engine.layout import SOURCE_ROOT as ENGINE_ROOT
        run('-c', 'import sys,runpy;sys.path.extend([sys.argv[1],sys.argv[2]]);runpy.run_path(sys.argv[3],run_name="__main__")',
            str(SOURCE_ROOT),str(ENGINE_ROOT),str(project_path('scripts/setup_agent_image_model.py')))
if __name__=='__main__':main()
