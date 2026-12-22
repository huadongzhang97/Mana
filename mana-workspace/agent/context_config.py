"""Operator-controlled context policy, shared by CLI, workspace and child tasks."""
import math


def context_options(value=None):
    defaults = dict(mode='auto', trigger_fraction=.85, target_fraction=.60,
                    keep_rounds=2, summary_tokens=1024, max_summary_calls=3)
    if value is None:
        return defaults
    if not isinstance(value, dict) or set(value)-set(defaults):
        raise ValueError('unknown context management settings')
    result = dict(defaults, **value)
    if result['mode'] not in ('auto', 'rules', 'off'):
        raise ValueError('context mode must be auto, rules or off')
    for key in ('trigger_fraction', 'target_fraction'):
        v = result[key]
        if type(v) not in (int, float) or not math.isfinite(v) or not .1 <= v <= .95:
            raise ValueError('invalid '+key)
    if result['target_fraction'] >= result['trigger_fraction']:
        raise ValueError('context target must be below trigger')
    for key, low, high in [('keep_rounds', 1, 8), ('summary_tokens', 128, 4096),
                           ('max_summary_calls', 0, 8)]:
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError('invalid '+key)
    return result
