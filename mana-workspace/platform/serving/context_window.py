"""Bounded growth at request boundaries for local model contexts."""
import math


def validate_growth(value, ceiling):
    if not isinstance(value, dict) or set(value) != {'minimum', 'maximum'}:
        raise ValueError('Context growth requires a minimum and a maximum.')
    low, high = value['minimum'], value['maximum']
    if type(low) is not int or type(high) is not int or not 128 <= low <= high <= ceiling:
        raise ValueError(f'Context bounds must satisfy 128 <= minimum <= maximum <= {ceiling}.')
    return dict(minimum=low, maximum=high)


def next_window(current, needed, maximum):
    target = current
    while target < min(needed, maximum):
        target = min(maximum, target * 2)
    return target


class WindowSession:
    """A loaded engine owns its weights until the workspace explicitly closes it."""
    def __init__(self, spec, incoming, send):
        from mana_engine.api import validate_settings
        self.spec = dict(spec, settings=validate_settings(spec.get('settings', {})))
        self.incoming, self.send = iter(incoming), send
        self.current = self.spec['settings']['context']
        self.maximum = spec.get('context_growth', {}).get('maximum', self.current)
        self.available = self.current

    def requests(self, engine):
        from mana.agent.adapters import AgentEngine
        from mana_engine.api import count_prompt
        from mana_engine.api import effort_options
        for body in self.incoming:
            command = body.get('command')
            if command == 'close':
                return
            if self.maximum == self.spec['settings']['context'] or command == 'agent_count':
                yield body
                continue
            try:
                options = effort_options(body.get('reasoning_effort'), getattr(engine, 'reasoning_efforts', ()))
                if 'tools' in body:
                    agent = AgentEngine(engine, self.spec['family'], body.get('protocol', 'auto'), **options)
                    count = agent.count_tools(body['messages'], body['tools'])
                else:
                    count = count_prompt(engine, body['messages'], **options)
                needed = count + body['max_tokens']
                if command == 'agent_prepare':
                    needed = max(needed + 64, math.ceil(count / body['trigger_fraction']))
                elif needed > self.maximum:
                    raise ValueError(f'This request needs {needed} tokens. The configured maximum is {self.maximum}.')
                target = next_window(self.current, needed, self.available)
                if target > self.current:
                    # This is a logical change within capacity already owned by this engine.
                    self.current = target
                    self.send(dict(event='context_resized', context_tokens=target))
                if command == 'agent_prepare':
                    self.send(dict(event='result', result=dict(input_tokens=count, context_tokens=self.current)))
                elif needed > self.current:
                    raise ValueError(f'This request needs {needed} tokens. The loaded window holds {self.current}. '
                                     'The model is still loaded. Compact the conversation or explicitly load a larger window in Settings.')
                else:
                    yield body
            except ValueError as exc:
                self.send(dict(event='request_error', message=str(exc)))

    def run(self, open_engine, serve):
        def ready(engine):
            # A backend may advertise headroom it can use without reopening its weights.
            self.available = max(self.current, min(self.maximum, getattr(engine, 'resident_context_capacity', self.current)))
            self.send(dict(event='ready', context_tokens=self.current, available_context=self.available,
                           capacity_plan=getattr(engine, 'capacity_plan', {}),
                           reasoning_efforts=getattr(engine, 'reasoning_efforts', ())))
            serve(engine, self.requests(engine))
        open_engine(self.spec, ready)
