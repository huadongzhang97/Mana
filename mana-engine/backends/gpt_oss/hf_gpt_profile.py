"""Explicit data-only calibration for GPT online placement; never auto-applied."""
import json
import math
from pathlib import Path


def load_placement_profile(path, model_summary):
    profile = json.loads(Path(path).read_text(encoding='utf-8'))
    if profile.get('schema') != 1 or profile.get('model_metadata_sha256') != model_summary.get('metadata_sha256'):
        raise ValueError('Placement cost profile does not match this checkpoint')
    options = profile.get('controller_options')
    allowed = {'window_tokens','prediction_horizon_tokens','min_observed_tokens','min_uses',
        'confidence_discount','migration_margin','copy_bytes_per_second','copy_fixed_seconds',
        'boundary_seconds','cpu_critical_fraction','cpu_seconds_per_expert','gpu_seconds_per_expert'}
    if not isinstance(options,dict) or set(options) != allowed:
        raise ValueError('Incomplete or unknown placement profile options')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v < 0 for v in options.values()):
        raise ValueError('Placement costs must be finite nonnegative numbers')
    # The actual controller validates ranges and integer/window relationships.
    return dict(options)
