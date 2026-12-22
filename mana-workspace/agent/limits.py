"""One preflight contract for new tasks, continued sessions and CLI resumes."""

LIMITS = {
    'max_steps': (24, 100),
    'max_tokens': (2048, 8192),
    'timeout': (900, 86400),
    'max_total_tokens': (32768, 1000000),
    'command_timeout': (60, 3600),
}


def validate_limits(values, model):
    result = {}
    for key, (default, maximum) in LIMITS.items():
        value = values.get(key, default)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError('invalid ' + key)
        result[key] = value
    maximum = model.get('capabilities', {}).get('max_output_tokens', 8192)
    if result['max_tokens'] > maximum:
        raise ValueError('this model path supports at most %d output tokens per turn' % maximum)
    context = model.get('context_growth', {}).get('maximum') or model.get('settings', {}).get('context')
    if context and result['max_tokens'] + 64 >= context:
        raise ValueError('max_tokens must leave room for input within context')
    return result
