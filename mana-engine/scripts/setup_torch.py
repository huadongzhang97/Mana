"""Install the optional CUDA PyTorch runtime locally, without changing global Python."""
import sys as _mana_engine_sys
from pathlib import Path as _ManaEnginePath
_mana_engine_assets = _ManaEnginePath(__file__).resolve().parents[1]
_mana_engine_import_root = (_mana_engine_assets if (_mana_engine_assets / 'mana_engine.py').is_file()
                        else _mana_engine_assets.parent.parent)
_mana_engine_sys.path.insert(0, str(_mana_engine_import_root))
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
target = (project_path(".torch-deps")).resolve()
if RUNTIME_ROOT not in target.parents:
    raise ValueError("Torch dependency target escaped project")
temporary = project_path(".tmp/torch-install")
temporary.mkdir(parents=True, exist_ok=True)
environment = dict(os.environ, TEMP=str(temporary), TMP=str(temporary))
subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(target), "--upgrade", "--no-compile",
                "torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu126"],
               env=environment, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(target), "--upgrade", "--no-compile",
                "jinja2>=3.1"], env=environment, check=True)
subprocess.run([sys.executable, "-c", "from mana_engine.core.weight_runtime import load_torch; t=load_torch(); print(t.__version__, t.cuda.is_available())"],
               cwd=ROOT, check=True)
