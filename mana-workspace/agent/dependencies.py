"""Optional Agent packages, including this checkout's isolated dependency folder."""
from mana.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import importlib
from pathlib import Path
import sys


def optional_module(name):
    try:return importlib.import_module(name)
    except ImportError:
        from mana.layout import PROJECT_ROOT
        if Path(sys.prefix).resolve()==(project_path('.venv-agent-tools')).resolve():
            raise ValueError('Independent tools environment is incomplete; rerun python scripts/setup_agent_tools.py')
        local=project_path('.reference_deps/agent')
        if local.is_dir() and str(local) not in sys.path:sys.path.insert(0,str(local))
        try:return importlib.import_module(name)
        except ImportError as exc:
            raise ValueError("Optional Agent dependency missing: %s. Install with python -m pip install '.[agent]'."%name) from exc
