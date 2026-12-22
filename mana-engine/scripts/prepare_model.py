"""Run the same local converter as mana-engine prepare auto."""
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    if (root / "mana_engine.py").is_file():
        sys.path.insert(0, str(root))
    from mana_engine.prepare import main
    raise SystemExit(main())
