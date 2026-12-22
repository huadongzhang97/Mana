import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mana.agent.activity import generation_phase
from mana.agent.adapters import AgentEngine
from mana.agent.control import Control
from mana.agent.protocol import function


class ActivityTests(unittest.TestCase):
    def test_native_prefill_progress_precedes_output_and_omits_worker_internals(self):
        def generate(messages,tokens,send,on_prefill,**options):
            on_prefill(dict(phase='target-prefill',completed_tokens=40,input_tokens=80,stats={'private':1}))
            send('test');return dict(text='test',output_tokens=1)
        engine=SimpleNamespace(supports_prefill_progress=True,generate=generate,protocol_prefix=lambda *a,**k:'')
        events=[]
        AgentEngine(engine,'qwen',reasoning_effort='xhigh').generate_tools([],64,[],on_progress=events.append)
        self.assertEqual(events[0],dict(phase='target-prefill',completed_tokens=40,input_tokens=80))
        with tempfile.TemporaryDirectory() as folder:
            control=Control(Path(folder))
            control.track_activity(dict(event='model_start',step=1,time=123))
            control.track_activity(dict(event='model_progress',step=1,time=125,**events[0]))
            self.assertEqual(control.activity['started_at'],123)
            self.assertEqual(control.activity['completed_tokens'],40)
    def test_skipped_or_empty_window_capture_is_distinct_from_a_successful_read(self):
        from mana.agent.activity import tool_outcome
        action = dict(tool='desktop_observe',read_text=True)
        for receipt,status in [({'minimized':True},'minimized'),({'visible_text':{'text':'  '}},'unreadable')]:
            outcome = tool_outcome(action,receipt,{})
            self.assertEqual(outcome['text_status'],status)
            self.assertNotIn('lines',outcome)
        after = dict(observation='restored',visible_text={'text':'one\n\ntwo'})
        self.assertEqual(tool_outcome(dict(tool='desktop_focus'),{'after':after},{})['lines'],2)

    def test_window_receipt_survives_the_next_model_turn(self):
        with tempfile.TemporaryDirectory() as folder:
            control=Control(Path(folder))
            def start(name,**args):
                control.track_activity(dict(event='tool_start',step=1,call={'function':{'name':name,'arguments':args}}))
            def end(name,**result):
                control.track_activity(dict(event='tool_result',name=name,step=1,result=result))
            start('desktop_windows',application='Lark')
            end('desktop_windows',ok=True,windows=[dict(window='opaque',title='private conversation title')])
            self.assertEqual(control.activity['windows'],1)
            start('desktop_observe',window='opaque',read_text=True)
            self.assertEqual(control.activity['target'],'Lark')
            end('desktop_observe',ok=True,observation='ref',visible_text={'text':'private line one\nprivate line two'})
            control.track_activity(dict(event='model_start',step=2))
            last=control.activity['previous']
            self.assertEqual(last,dict(tool='desktop_observe',target='Lark',read_text=True,ok=True,lines=2))
            control.track_activity(dict(event='model_progress',phase='reasoning',received_characters=800,step=2))
            self.assertEqual(control.activity['previous'],last)
            self.assertNotIn('private',json.dumps(control.activity))
            start('desktop_type',observation='ref',text='private password')
            self.assertEqual(control.activity['target'],'Lark')
            self.assertNotIn('password',json.dumps(control.activity))
            end('desktop_type',ok=False,error='private error text')
            self.assertFalse(control.activity['ok'])
            start('browser_navigate',url='https://user:private@docs.example/page?key=private')
            self.assertEqual(control.activity['target'],'docs.example')
            start('update_plan',steps=[])
            end('update_plan',ok=True,steps=[dict(status='in_progress',step='Check the invoice')])
            control.track_activity(dict(event='model_progress',phase='composing',step=3))
            self.assertEqual(control.activity['plan_step'],'Check the invoice')
            control.track_activity({'event':'user_message'})
            control.track_activity(dict(event='model_start',step=4))
            self.assertNotIn('previous',control.activity)
            self.assertNotIn('plan_step',control.activity)

    def test_phases_come_from_the_stream_envelope(self):
        defs={'read_file'}
        for protocol,frame in [
            ('native','<tool_call><function=read_file>'),
            ('mimo','<tool_call>{"name":"read_file","arguments":{'),
            ('dsml','<｜DSML｜tool_calls><｜DSML｜invoke name="read_file">'),
            ('dsml41','<｜DSML｜ calls><｜DSML｜ invoke name="read_file">'),
            ('minimax','<minimax:tool_call><invoke name="read_file">'),
            ('glm','<tool_call>read_file<arg_key>'),
            ('json','{"tool_calls":[{"name":"read_file","arguments":{'),
            ('harmony',' to=functions.read_file<|channel|>commentary<|message|>{')
        ]:
            with self.subTest(protocol=protocol):
                self.assertEqual(generation_phase(frame,protocol,defs),{'phase':'tool_request','tool':'read_file'})
        self.assertEqual(generation_phase('<think>Maybe <tool_call><function=read_file>','native',defs),{'phase':'reasoning'})
        self.assertEqual(generation_phase('<|channel|>analysis<|message|> to=functions.read_file','harmony',defs),{'phase':'reasoning'})
        self.assertEqual(generation_phase('<think>private</think>Here is the answer','native',defs),{'phase':'composing'})
        self.assertEqual(generation_phase('<tool_call><function=invented>','native',defs),{'phase':'tool_request'})

    def test_qwen_stream_reports_each_observed_phase_without_arguments_or_thoughts(self):
        chunks=['private analysis','</think><tool_call>', '<function=read_file>', '<parameter=path>private.txt</parameter>']
        def generate(messages,tokens,send,**options):
            for chunk in chunks:send(chunk)
            return dict(text=''.join(chunks),output_tokens=8)
        engine=SimpleNamespace(generate=generate,protocol_prefix=lambda *a,**k:'<think>')
        for effort in (None,'xhigh'):
            progress=[]
            AgentEngine(engine,'qwen',reasoning_effort=effort).generate_tools([],64,[function('read_file','',{},[])],
                on_progress=progress.append)
            self.assertEqual(progress[0]['phase'],'reasoning')
            self.assertEqual(progress[-1]['phase'],'tool_request')
            self.assertEqual(progress[-1]['tool'],'read_file')
            self.assertNotIn('private',json.dumps(progress))
