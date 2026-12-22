"""Build and verify the portable native runtime for this operating system."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import stat
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from . import __version__, layout, dependencies
from .backends.shared.native_build import source_fingerprint


def pack_extensions(extensions, folder, products, product_error, native_library_name, *, prefix="", require_all=True):
    for component in products:
        paths = []
        for name in products[component]:
            relative = Path(name)
            if relative.suffix == ".dll":
                relative = relative.with_name(native_library_name(relative.stem))
            paths.append(folder / relative)
        if not all(path.is_file() for path in paths):
            if require_all:
                raise FileNotFoundError(next(path for path in paths if not path.is_file()))
            continue
        if any(not path.stat().st_size for path in paths):
            raise ValueError("empty native component: " + component)
        problem = product_error(component, paths)
        if problem:
            raise ValueError(component + ": " + problem)
        if component == "minimax" and os.name != "nt":
            # Follow the built library's relative RUNPATH, even if packaging
            # on a different CPU or with a different ISA override.
            quant = (folder / "minimax/libquant_cpu.so").read_bytes()
            ggml = "ggml-build-avx2" if b"$ORIGIN/ggml-build-avx2/bin" in quant else "ggml-build"
            for lib in ("libggml-base.so.0", "libggml-cpu.so.0"):
                source = folder / "minimax" / ggml / "bin" / lib
                extensions.write(source, prefix + source.relative_to(folder).as_posix())
        for path in paths:
            dest = prefix + path.relative_to(folder).as_posix()
            if path.name == "gpt_eagle_manifest.json":
                manifest = json.loads(path.read_text(encoding="utf-8"))
                manifest["libraries"] = {Path(k).name: v for k, v in manifest["libraries"].items()}
                extensions.writestr(dest, json.dumps(manifest))
            else:
                extensions.write(path, dest)


def workers(runtime):
    """Check each worker before exporting a relocatable receipt."""
    for profile, directory in dependencies.PROFILES.items():
        root = (runtime / "build" / directory).resolve()
        record = json.loads((root / "engine.json").read_text(encoding="utf-8"))
        executable = (root / record["engine"]).resolve()
        if not executable.is_relative_to(root) or record["profile"] != profile:
            raise ValueError("unexpected native worker path or profile")
        if record["overlay_sha256"] != source_fingerprint(profile):
            raise ValueError("stale native worker: " + profile)
        if hashlib.sha256(executable.read_bytes()).hexdigest() != record["engine_sha256"]:
            raise ValueError("native worker hash mismatch: " + profile)
        record["engine"] = "mana_engine-inference" + executable.suffix
        record.pop("build_log", None)
        yield directory, executable, record


def runtime_libraries(cuda):
    if os.name == "nt":
        yield Path(os.environ["SystemRoot"]) / "System32/vcomp140.dll"
        names = ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
    else:
        names = ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12", "libgomp.so.1")
    for name in names:
        yield cuda / name


def launcher():
    if os.name == "nt":
        return "mana-engine.cmd", (
            "@echo off\r\nsetlocal\r\n"
            'set "MANA_ENGINE_RUNTIME_ROOT=%~dp0runtime"\r\n'
            'set "PATH=%~dp0runtime\\bin;%PATH%"\r\n'
            'python -I -B -m mana_engine %*\r\nexit /b %errorlevel%\r\n'
        )
    return "mana-engine", (
        '#!/bin/sh\nset -eu\n'
        'base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\n'
        'export MANA_ENGINE_RUNTIME_ROOT="$base/runtime"\n'
        'export LD_LIBRARY_PATH="$base/runtime/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
        'exec python -I -B -m mana_engine "$@"\n'
    )


def build(output, wheel, runtime, cuda):
    if platform.machine().lower() not in ("amd64", "x86_64") or sys.platform not in ("win32", "linux"):
        raise ValueError("expected a Windows or Linux x86-64 build host")
    if wheel.name != f"mana-engine-{__version__}-py3-none-any.whl":
        raise ValueError("wheel and engine versions differ")
    with ZipFile(wheel) as archive:
        for module, root in layout.python_roots():
            for src in root.rglob("*.py"):
                if "_assets" in src.relative_to(root).parts:
                    continue
                key = module + "/" + src.relative_to(root).as_posix()
                if archive.read(key).replace(b"\r\n", b"\n") != src.read_bytes().replace(b"\r\n", b"\n"):
                    raise ValueError("wheel source mismatch: " + key)
        for folder in ("native", "scripts"):
            for src in (layout.PROJECT_ROOT / folder).rglob("*"):
                if src.is_file() and "__pycache__" not in src.parts and src.suffix not in (".pyc", ".pyo"):
                    key = src.relative_to(layout.PROJECT_ROOT).as_posix()
                    if archive.read("mana_engine/_assets/" + key) != src.read_bytes():
                        raise ValueError("wheel asset mismatch: " + key)
    target = "windows" if os.name == "nt" else "linux"
    output.mkdir(exist_ok=True, parents=True)
    name = f"mana-engine-{__version__}-{target}-x64.zip"
    with TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp) / name
        with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
            z.write(wheel, wheel.name)
            # Keep the offline guides and their relative links together.
            for doc in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "README.md",
                        "README.zh-CN.md", "CONTRIBUTING.md",
                        "native/deepseek/THIRD_PARTY_LICENSE.txt",
                        "native/deepseek41/LICENSE.upstream.txt",
                        "native/minimax/THIRD_PARTY_LICENSE.txt"):
                z.write(layout.PROJECT_ROOT / doc, doc)
            with ZipFile(wheel) as archive:
                for member in sorted(archive.namelist()):
                    if member.startswith("mana_engine/_assets/docs/") and member.endswith((".md", ".svg")):
                        z.writestr(member[len("mana_engine/_assets/"):], archive.read(member))
            for directory, exe, record in workers(runtime):
                base = f"runtime/build/{directory}/"
                z.write(exe, base + record["engine"])
                z.writestr(base + "engine.json", json.dumps(record, indent=2))
            pack_extensions(z, runtime / "build", dependencies.PRODUCTS,
                            dependencies.product_error, layout.native_library_name, prefix="runtime/build/")
            for library in runtime_libraries(cuda):
                z.write(library, "runtime/bin/" + library.name)
            command, script = launcher()
            entry = ZipInfo(command)
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | 0o755) << 16
            z.writestr(entry, script)
        with ZipFile(path) as z:
            problem = z.testzip()
            if problem:
                raise ValueError("invalid archive member: " + problem)
        path.replace(output / name)
    return output / name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, default=layout.RUNTIME_ROOT)
    parser.add_argument("--cuda-libs", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.output, args.wheel, args.runtime_root, args.cuda_libs))
