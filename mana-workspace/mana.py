"""Source checkout entry. Installed distributions use the package directly."""
if __name__ == "__main__":
    from mana.cli import main
    raise SystemExit(main())
else:
    import importlib.util
    from pathlib import Path
    import sys

    _init = Path(__file__).resolve().parent / "platform/launcher/__init__.py"
    _spec = importlib.util.spec_from_file_location(__name__, _init)
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[__name__] = _module
    _spec.loader.exec_module(_module)
