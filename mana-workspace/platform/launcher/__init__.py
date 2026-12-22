"""Mana workspace and agent platform, powered by Mana Engine."""
from pathlib import Path

__version__ = "0.1.0"

# The distribution maps independent source directories into a single package.
# Keep development imports identical when launched directly from a checkout.
_base = Path(__file__).resolve().parent
if _base.name == "launcher" and (_base.parent.parent / "mana.py").is_file():
    _root = _base.parent.parent
    __path__.extend([str(_root), str(_base.parent)])
