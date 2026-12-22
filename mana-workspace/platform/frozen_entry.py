"""One-file executable dispatch for the same supervised Python workers as the workspace."""

import multiprocessing
import runpy
import sys
from pathlib import Path
from zipfile import ZipFile


def _unpack_extensions(bundle):
    # Only the archive embedded by workspace_payload is used. Extraction is
    # confined to the ephemeral application tree, never the model/runtime root.
    assets = Path(bundle) / "mana_engine" / "_assets"
    archive = assets / "inference-libs.zip"
    if not archive.is_file():
        return
    root = (assets / "build").resolve()
    with ZipFile(archive) as z:
        for member in z.infolist():
            path = (root / member.filename).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Invalid extension path")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as handle:
                    handle.write(z.read(member))

WORKERS = (
    {"mana.serving.worker"}
    | {
        "mana.agent." + name + "_worker"
        for name in (
            "command",
            "terminal",
            "document",
            "browser",
            "desktop",
            "image",
            "perception",
            "product",
            "svg",
            "mcp",
            "http_mcp",
        )
    }
    | {"mana.agent.worker"}
)


def main():
    multiprocessing.freeze_support()
    import os

    if hasattr(sys, "_MEIPASS"):
        directory = sys._MEIPASS
        _unpack_extensions(directory)
        if os.name == "nt":
            os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")
        else:
            os.environ["LD_LIBRARY_PATH"] = (
                directory + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
            )
    if sys.argv[1:2] and sys.argv[1] in ("setup", "doctor", "model-worker"):
        from mana.cli import main as command
        raise SystemExit(command())
    if sys.argv[1:2] == ["--mana-worker"]:
        if len(sys.argv) < 3 or sys.argv[2] not in WORKERS:
            raise SystemExit("unknown Mana worker")
        sys.argv = sys.argv[2:]
        for stream in (sys.stdin, sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", write_through=True)
        runpy.run_module(sys.argv[0], run_name="__main__")
    else:
        from .cli import main as launch

        launch()
