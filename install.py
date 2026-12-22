"""Install Mana Workspace and its local engine, or just the inference engine."""
import os
from pathlib import Path
import subprocess
import sys


def main(argv):
    root = Path(__file__).resolve().parent
    module = "mana-workspace"
    if argv and argv[0] in ("engine", "workspace"):
        module = "mana-" + argv.pop(0)
    cmd = [sys.executable, "-I", "-B", str(root / module / "install.py")]
    if not any(a == "--venv" or a.startswith("--venv=") for a in argv):
        if not (os.environ.get("WSL_DISTRO_NAME") and str(root).startswith("/mnt/")):
            env = ".venv-mana-engine" if module == "mana-engine" else ".venv-mana"
            cmd.extend(["--venv", str(root / env)])
    return subprocess.call(cmd + argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
