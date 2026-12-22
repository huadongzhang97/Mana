"""Build the Windows or Linux one-file workspace HTTP service on its target OS."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# Validate worker receipts against the checkout being bundled, even if the
# packaging interpreter already has another Mana release installed.
sys.path.insert(0, str(ROOT))


def stage_packages(destination):
    """Materialize installed package names for PyInstaller and external workers."""
    from mana import layout
    from mana_engine import layout as engine

    roots = [("mana", layout.PACKAGE_ROOT), *engine.python_roots()]
    roots.extend(("mana/" + name, layout.python_path(name)) for name in layout.MODULE_DIRS)
    for name, root in roots:
        target = destination / name
        for source in root.rglob("*"):
            relative = source.relative_to(root)
            if relative.parts[0] == "_assets" or "__pycache__" in relative.parts or source.is_symlink() or not source.is_file():
                continue
            if name == "mana/platform" and relative.parts[0] in ("launcher", "serving"):
                continue
            if source.suffix not in {".py", ".ps1", ".css", ".html", ".js", ".svg", ".png", ".woff", ".json", ".jsonl"}:
                continue
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / relative)
    # Inside the bundle this package is nested and cannot shadow stdlib platform.
    (destination / "mana/platform/__init__.py").touch()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--runtime-root",
        type=Path,
        help="Bundle all five verified native GGUF workers from this build",
    )
    p.add_argument(
        "--cuda-libs", type=Path, help="CUDA redistributable library directory"
    )
    p.add_argument(
        "--embeddings", type=Path, help="Bundle the local ONNX embedding model"
    )
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp)
        stage = build / "packages"
        stage_packages(stage)
        entry = stage / "workspace_entry.py"
        entry.write_text(
            "from mana.platform.frozen_entry import main\nmain()\n", encoding="utf-8"
        )
        command = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--onefile",
            "--noconfirm",
            "--name",
            "mana-workspace",
            "--paths",
            str(stage),
            "--collect-data", "mana_engine",
            "--distpath",
            str(args.output.resolve()),
            "--workpath",
            str(build / "work"),
            "--specpath",
            str(build),
            "--collect-data",
            "mana",
            "--add-data",
            str(ROOT / "agent/desktop_atspi.py") + os.pathsep + "mana/agent",
            "--collect-all",
            "onnxruntime",
            "--collect-all",
            "tokenizers",
            "--collect-submodules",
            "uvicorn",
            "--collect-submodules",
            "authlib.integrations.starlette_client",
            "--hidden-import",
            "pypdf",
            "--copy-metadata",
            "pydantic",
            "--copy-metadata",
            "fastapi",
            "--copy-metadata",
            "starlette",
        ]
        from swagger_ui.utils import SWAGGER_UI_PY_ROOT
        from workspace_payload import add_payload

        # External tool Python cannot import modules from the frozen PYZ.
        # Place the same source modules beside the bundled package for it.
        for package in ("mana", "mana_engine"):
            command.extend(["--add-data", str(stage / package) + os.pathsep + package])

        for name in ("swagger-ui-bundle.js", "swagger-ui.css"):
            command.extend(["--add-data", str(SWAGGER_UI_PY_ROOT / "static" / name) + os.pathsep + "swagger_ui/static"])

        add_payload(
            command, ROOT, args.runtime_root, build, args.cuda_libs, args.embeddings
        )
        for module in ("mana.agent", "mana.serving", "mana_engine"):
            command.extend(["--collect-submodules", module])
        for module in (
            "docx",
            "pptx",
            "openpyxl",
            "pypdfium2",
            "playwright",
            "jsonschema",
            "PIL",
        ):
            command.extend(["--collect-all", module])
        for module in (
            "regex",
            "tqdm", "yaml", "requests",
            "threadpoolctl",
            "safetensors",
            "jinja2",
            "tokenizers",
            "onnxruntime",
            "numpy",
            "pypdf",
        ):
            command.extend(["--hidden-import", module])
        if sys.platform == "win32":
            command.extend(["--icon", str(ROOT / "platform/static/icon.png")])
            command.extend(["--collect-all", "winpty", "--hidden-import", "win32gui", "--hidden-import", "win32api", "--hidden-import", "win32process", "--hidden-import", "win32ui"])
        elif sys.platform.startswith("linux"):
            command.extend([
                "--collect-submodules", "Xlib",
                "--runtime-hook", str(ROOT / "scripts" / "frozen_linux_browser_cache.py"),
            ])
        import importlib.util

        if importlib.util.find_spec("onelogin"):
            command.extend(
                [
                    "--collect-all",
                    "onelogin",
                    "--collect-all",
                    "xmlsec",
                    "--collect-all",
                    "lxml",
                ]
            )
        # Web serving and CPU embeddings do not import training/plotting stacks.
        for name in [
            "torch",
            "tensorflow",
            "matplotlib",
            "scipy",
            "pandas",
            "sklearn",
            "IPython",
            "pytest",
            "PyQt5",
            "transformers",
            "numba",
            "jax",
            "notebook",
        ]:
            command.extend(["--exclude-module", name])
        subprocess.run(command + [str(entry)], check=True, cwd=stage,
                       env=dict(os.environ, PYTHONPATH=str(stage)))


if __name__ == "__main__":
    main()
