"""Build the native GPT-OSS EAGLE driver, grouped CPU experts and CUDA kernels."""
import sys as _mana_engine_sys
from pathlib import Path as _ManaEnginePath
_mana_engine_assets = _ManaEnginePath(__file__).resolve().parents[1]
_mana_engine_import_root = (_mana_engine_assets if (_mana_engine_assets / 'mana_engine.py').is_file()
                        else _mana_engine_assets.parent.parent)
if 'mana_engine' not in _mana_engine_sys.modules:
    _mana_engine_sys.path.insert(0, str(_mana_engine_import_root))
from mana_engine import hardware
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true",
                        help="Build only the CPU test library, without a CUDA runtime or a full EAGLE receipt.")
    cpu_only = parser.parse_args().cpu_only
    isa_flags = hardware.expert_flags()
    root = Path(__file__).resolve().parents[1]
    build = project_path("build/hf")
    build.mkdir(parents=True, exist_ok=True)
    sources = [project_path("native/hf") / p for p in (
        "gpt_eagle.h", "gpt_eagle.cpp", "gpt_eagle_window.inl", "gpt_eagle_cpu.cpp",
        "gpt_eagle_kernels.cu", "cpu.cpp", "quant.cu")]
    sources.extend([project_path('native/expert_simd.h'),Path(__file__).resolve()])
    def hashes():
        return {location_key(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    before = hashes()
    if os.name == "nt":
        vc = hardware.vcvars()
        if vc is None:
            raise SystemExit("MSVC vcvars64.bat not found")
        common = ["cl", "/nologo", "/LD", "/O2", "/MD", "/EHsc", "/std:c++17",
                  "/DNOMINMAX", "/DWIN32_LEAN_AND_MEAN", "/fp:precise"]
        commands = [common + [*isa_flags, "/openmp", str(project_path("native/hf/gpt_eagle_cpu.cpp")),
                              "/link", "/OUT:" + str(build / "gpt_eagle_cpu.dll")]]
        if not cpu_only:
            arch = hardware.cuda_arch()
            nvcc = hardware.nvcc()
            if nvcc is None:
                raise SystemExit("CUDA toolkit required")
            commands.extend([
                [nvcc, "-shared", "-O3", "-std=c++17", f"-arch=sm_{arch}",
                 "-Xcompiler", "/MD,/EHsc", str(project_path("native/hf/gpt_eagle_kernels.cu")),
                 "-o", str(build / "gpt_eagle_kernels.dll")],
                [nvcc, "-shared", "-O3", "-std=c++17", f"-arch=sm_{arch}", "-x", "cu", "--cudart", "shared",
                 "-Xcompiler", "/MD,/EHsc,/DNOMINMAX,/DWIN32_LEAN_AND_MEAN",
                 str(project_path("native/hf/gpt_eagle.cpp")), "-o", str(build / "gpt_eagle.dll")],
            ])
        for index, command in enumerate(commands):
            script = build / ("compile_gpt_eagle_%d.cmd" % index)
            script.write_text('@echo off\ncall "' + str(vc) +
                              '"\nif errorlevel 1 exit /b 1\n' +
                              subprocess.list2cmdline(command) + "\n", encoding="utf-8")
            subprocess.run([os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", str(script)],
                           cwd=build, check=True)
    else:
        from linux_native import cpu_library, cuda_library
        cpu_library(project_path('native/hf/gpt_eagle_cpu.cpp'), build/'libgpt_eagle_cpu.so', *isa_flags)
        if not cpu_only:
            cuda_library(project_path('native/hf/gpt_eagle_kernels.cu'), build/'libgpt_eagle_kernels.so')
            cuda_library(project_path('native/hf/gpt_eagle.cpp'), build/'libgpt_eagle.so', '--cudart', 'shared')
    if hashes() != before:
        raise RuntimeError("Sources changed during build")
    if cpu_only:
        return
    outputs = [native_artifact_path("build/hf/" + name + ".dll") for name in ("gpt_eagle_cpu", "gpt_eagle_kernels", "gpt_eagle")]
    (build / "gpt_eagle_manifest.json").write_text(json.dumps({
        "sources": before, "libraries": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs}
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
