"""Bootstrap this checkout using only the Python standard library."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
APP = "mana-engine"


def run(*cmd, **kwargs):
    subprocess.run(list(map(str, cmd)), check=True, **kwargs)


def default_env():
    name = ".venv-" + APP
    if sys.platform.startswith("linux") and os.environ.get("WSL_DISTRO_NAME") and str(ROOT).startswith("/mnt/"):
        return Path.home() / ".local/share" / APP / name
    return ROOT / name


def main():
    parser = argparse.ArgumentParser(description="Install " + APP + " into an isolated virtual environment.")
    parser.add_argument("--venv", type=Path, default=default_env())
    parser.add_argument("--dry-run", action="store_true", help="Show installation plan without making changes.")
    build = parser.add_mutually_exclusive_group()
    build.add_argument("--model", help="Build a model family's native runtime.")
    build.add_argument("--all", action="store_true", help="Build all applicable components.")
    build.add_argument("--no-build", action="store_true", help="Only install the Python environment.")
    parser.add_argument("--format", choices=("gguf", "safetensors"))
    args = parser.parse_args()
    if sys.version_info < (3, 9) or sys.maxsize <= 2**32:
        parser.error("Use 64-bit Python 3.9 or later with venv and pip.")
    if args.format and not args.model:
        parser.error("--format requires --model")
    target = args.venv.expanduser().resolve()
    if target.exists() and not target.is_dir():
        parser.error("--venv must be a directory")
    if target.exists() and not (target / "pyvenv.cfg").is_file() and any(target.iterdir()):
        parser.error("Select a new directory or an existing virtual environment with --venv.")
    bin_dir = target / ("Scripts" if os.name == "nt" else "bin")
    python = bin_dir / ("python.exe" if os.name == "nt" else "python")
    entry = bin_dir / (APP + (".exe" if os.name == "nt" else ""))
    packages = [str(ROOT) + "[prepare,runtime]"]
    selection = []
    if args.model:
        selection = ["--model", args.model]
        if args.format:
            selection += ["--format", args.format]
    elif not args.no_build:
        selection = ["--all"]
    print("Environment:", target, "\nPackages:", packages, "\nNative setup:",
          " ".join(selection) or "deferred", flush=True)
    if args.dry_run:
        return
    if not python.is_file():
        try:
            venv.EnvBuilder(with_pip=True).create(str(target))
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError("Could not create the environment. Install Python venv and pip "
                               "(on Ubuntu: sudo apt install python3-venv).") from exc
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    os.environ["VIRTUAL_ENV"] = str(target)
    pip = [python, "-I", "-B", "-m", "pip"]
    if subprocess.run([*pip, "--version"], stdout=subprocess.DEVNULL).returncode:
        run(python, "-I", "-m", "ensurepip", "--upgrade")
    tools = []
    if not shutil.which("ninja"):
        tools.append("ninja>=1.11")
    cmake = shutil.which("cmake")
    if not cmake or subprocess.run([cmake, "--version"], capture_output=True).returncode:
        tools.append("cmake>=3.24,<4")
    elif tuple(int(x) for x in subprocess.check_output([cmake, "--version"], text=True)
               .splitlines()[0].split()[-1].split(".")[:2]) < (3, 24):
        tools.append("cmake>=3.24,<4")
    run(*pip, "install", "--disable-pip-version-check", *tools, *packages)
    run(*pip, "check")
    run(python, "-I", "-c", "from mana_engine import hardware; import " + APP.replace("-", "_"))
    print("Installed:", entry, flush=True)
    if selection:
        run(python, "-I", "-m", APP.replace("-", "_"), "setup", *selection)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit("Installation failed: " + str(exc))
