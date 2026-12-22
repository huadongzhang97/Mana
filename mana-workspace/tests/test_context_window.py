import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mana.serving.context_window import WindowSession, validate_growth


class ContextWindowTests(unittest.TestCase):
    def run_session(self, requests, maximum=3500, resident=1024):
        opens, executed, events = [], [], []
        spec = dict(family='qwen', settings=dict(context=1024))
        if maximum:
            spec['context_growth'] = dict(minimum=1024, maximum=maximum)
        def open_engine(config, ready):
            size = config['settings']['context']
            opens.append(size)
            ready(SimpleNamespace(resident_context_capacity=resident))
        def serve(engine, incoming):
            for body in incoming:
                executed.append(body)
        session = WindowSession(spec, requests, events.append)
        with patch('mana_engine.serving.engines.count_prompt', side_effect=lambda engine, rows: rows[0]['size']), \
             patch('mana.agent.adapters.AgentEngine.count_tools', side_effect=lambda rows, _: rows[0]['size']):
            session.run(open_engine, serve)
        return opens, executed, events

    def request(self, size, **fields):
        return dict(messages=[dict(size=size)], max_tokens=200, **fields)

    def test_grows_only_within_resident_capacity(self):
        items = [self.request(n) for n in (800, 900, 3000, 100, 3400)]
        opens, ran, events = self.run_session(items, resident=3500)
        self.assertEqual(opens, [1024]); self.assertEqual(ran, items[:4])
        self.assertEqual([e['context_tokens'] for e in events if e['event']=='context_resized'], [2048,3500])
        self.assertIn('3500', events[-1]['message'])

    def test_backend_requiring_reload_keeps_engine_and_allows_compaction(self):
        prep = self.request(1600, command='agent_prepare', tools=[], trigger_fraction=.85)
        prep['messages'] += [dict(role='tool',tool_call_id='original',content='preserve')]
        too_long, short = self.request(1600), self.request(100)
        opens, ran, events = self.run_session([prep, too_long, short, dict(command='close')])
        self.assertEqual(opens,[1024]);self.assertEqual(ran,[short])
        self.assertIn(dict(event='result',result=dict(input_tokens=1600,context_tokens=1024)),events)
        self.assertIn('still loaded',next(e['message'] for e in events if e['event']=='request_error'))

    def test_invalid_bounds(self):
        for low, high in [(127, 256), (512, 256), (128, 4097), (True, 128)]:
            with self.assertRaises(ValueError):
                validate_growth(dict(minimum=low,maximum=high), 4096)
