"""Use the user's Playwright installation from the Linux one-file executable."""
import os
from pathlib import Path

# Playwright otherwise looks beside the driver in PyInstaller's temporary tree.
cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(cache / "ms-playwright"))
