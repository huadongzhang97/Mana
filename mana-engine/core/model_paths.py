"""Workspace-local model locations, independent of the process working directory."""
from mana_engine.layout import RUNTIME_ROOT, _platform_path
import json

ROOT = RUNTIME_ROOT


def default_qwen_model():
    """Return the configured Qwen directory without probing or changing storage.

    A configured location is authoritative even before it exists. Loading that
    location must fail normally instead of silently opening the previous copy.
    Relative configured paths are relative to this workspace.
    """
    config = ROOT / "configs/local-models.json"
    missing = "Choose a model directory with --model (or --output for a download)."
    if not config.is_file():
        raise ValueError(missing)
    try:
        settings = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("cannot read local model paths from " + str(config)) from error
    if not isinstance(settings, dict):
        raise ValueError("local model paths must be a JSON object: " + str(config))
    if "qwen" not in settings:
        raise ValueError(missing)
    value = settings["qwen"]
    if not isinstance(value, str) or not value.strip():
        raise ValueError("local model path 'qwen' must be a nonempty string: " + str(config))
    target = _platform_path(value)
    return target if target.is_absolute() else ROOT / target
