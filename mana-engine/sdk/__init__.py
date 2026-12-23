"""Mana Engine local inference SDK."""
from pathlib import Path

__version__ = "0.1.1"

# Source modules are flat in this checkout. Wheels place them under mana_engine/.
_checkout = Path(__file__).resolve().parents[1]
if (_checkout / "mana_engine.py").is_file() and (_checkout / "pyproject.toml").is_file():
    __path__.append(str(_checkout))


def with_engine(spec, handler):
    """Load a model, run handler(session), then close it even if handler raises."""
    from .serving.engines import with_engine as run
    return run(spec, handler)


def inspect_weights(model):
    """Return the weight layout without loading model tensors."""
    from .core.weight_adapters import describe_weights
    return describe_weights(model)
