#!/usr/bin/env bash
set -euo pipefail
python="${MANA_ENGINE_SETUP_PYTHON:-python3}"
command -v "$python" >/dev/null || { echo 'Install Python 3.9+ and python3-venv.' >&2; exit 1; }
exec "$python" -I -B "$(cd -- "$(dirname -- "$0")" && pwd)/install.py" "$@"
