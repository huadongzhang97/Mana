"""Build mapped-host GLM latent-KV operators; original BF16 bytes only."""
import sys as _mana_engine_sys
from pathlib import Path as _ManaEnginePath
_mana_engine_assets = _ManaEnginePath(__file__).resolve().parents[1]
_mana_engine_import_root = (_mana_engine_assets if (_mana_engine_assets / 'mana_engine.py').is_file()
                        else _mana_engine_assets.parent.parent)
if 'mana_engine' not in _mana_engine_sys.modules:
    _mana_engine_sys.path.insert(0, str(_mana_engine_import_root))
from mana_engine import hardware
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import os,shutil,subprocess,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    output=project_path('build/hf');output.mkdir(parents=True,exist_ok=True)
    if os.name == "nt":
        arch = hardware.cuda_arch()
        vc = hardware.vcvars()
        nvcc=hardware.nvcc()
        if not vc or not nvcc:raise RuntimeError('MSVC and CUDA nvcc are required')
        script=output/'compile_glm.cmd'
        script.write_text(f'@echo off\ncall "%s"\nif errorlevel 1 exit /b 1\n"%s" --shared -O3 -std=c++17 -gencode arch=compute_{arch},code=sm_{arch} -gencode arch=compute_{arch},code=compute_{arch} "%s" -o "%s"\n'%(vc,nvcc,project_path('native/hf/glm_latent.cu'),output/'glm_latent.dll'))
        subprocess.run([os.environ['COMSPEC'],'/d','/c',str(script)],cwd=output,check=True)
    else:
        from linux_native import cuda_library
        cuda_library(project_path('native/hf/glm_latent.cu'), output/'libglm_latent.so')
    paths=('native/hf/glm_latent.cu','scripts/build_glm.py','build/hf/glm_latent.dll')
    (output/'glm_latent_manifest.json').write_text(json.dumps(
        {name:hashlib.sha256(native_artifact_path(name).read_bytes()).hexdigest() for name in paths},indent=2))
if __name__=='__main__':main()
