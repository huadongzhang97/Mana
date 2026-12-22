import json
import os
from pathlib import Path
from queue import Queue
import shutil
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from mana.agent.control import Control
from mana.agent.extended_tools import AgentTools
from mana.agent.runtime import run_task
from mana.agent.service import WorkspaceEngine
from mana.agent.window_text import visible_text


class WindowReadTests(unittest.TestCase):
    def test_repeated_truncated_desktop_prose_gets_one_fresh_decision(self):
        from mana.agent.runtime import _looping_prose
        repeated='This response has no further progress and no new observations. '*80
        self.assertTrue(_looping_prose(repeated))
        self.assertFalse(_looping_prose('<tool_call>'+repeated))
        self.assertFalse(_looping_prose(' '.join(str(n) for n in range(1200))))
        config=dict(self.config,task='Read the value in the desktop instrument',max_steps=6,
                    tool_discovery='full',subagents_enabled=False,model=dict(capabilities=dict(max_output_tokens=2048)))
        tools=AgentTools(config,self.out)
        tools.interact=lambda *a,**kw:dict(approved=True)
        tools._desktop_request=Mock(side_effect=[dict(windows=[dict(window='w',title='Instrument',focused=True)]),
             dict(window='w',title='Instrument',observation='v',focused=True,controls=[dict(label='Value',value='721',role='Edit')])])
        class Engine:
            calls=0
            def generate_tools(self,messages,budget,definitions):
                self.calls+=1
                if self.calls<3:
                    name,args=(('desktop_windows',{}) if self.calls==1 else
                               ('desktop_observe',dict(window='w',screenshot=False,read_text=False)))
                    return dict(text='<tool_call>'+json.dumps(dict(name=name,arguments=args))+'</tool_call>',output_tokens=21,finish_reason='stop')
                if self.calls==3:
                    return dict(text=repeated,output_tokens=budget,finish_reason='length')
                assert any('previous response repeated' in str(m) for m in messages), [(m.get('role'),str(m.get('content',''))[:65]) for m in messages[-4:]]
                assert repeated not in str(messages), 'partial retained'
                assert budget<=2048, budget
                return dict(text='The current value is 721.',output_tokens=8,finish_reason='stop')
        engine=Engine()
        result=run_task(engine,config,tools,self.out)
        self.assertEqual(result['status'],'completed',result.get('error'))
        self.assertEqual(result['output_retries'],1)
        self.assertEqual(engine.calls,4)
        self.assertEqual(tools._desktop_request.call_count,2)

    def test_both_familiar_and_unknown_window_names_are_driven_by_model_calls(self):
        for title in ('Lark', 'Instrument ' + uuid4().hex[:8]):
            out=self.root/uuid4().hex
            out.mkdir()
            config=dict(self.config, task='Use desktop tools to read the current value in '+title,
                        tool_discovery='full', subagents_enabled=False)
            tools=AgentTools(config,out)
            value=uuid4().hex[:10]
            tools.interact=lambda *a,**kw: dict(approved=True)
            tools._desktop_request=Mock(side_effect=[
                dict(windows=[dict(window='w',title=title)]),
                dict(observation='o',title=title,controls=[dict(label='Value',value=value,role='Edit')])])
            class Engine:
                calls=0
                def generate_tools(self,messages,budget,definitions):
                    self.calls+=1
                    if self.calls<3:
                        name,args=(('desktop_windows',dict(query=title)) if self.calls==1 else
                                   ('desktop_observe',dict(window='w',screenshot=False,read_text=False)))
                        text='<tool_call>'+json.dumps(dict(name=name,arguments=args))+'</tool_call>'
                    else:
                        results=[msg['content'] for msg in messages if msg['role']=='tool']
                        assert any(value in content for content in results), str(results)[-1200:]
                        text='The current value is '+value
                    return dict(text=text,output_tokens=20,finish_reason='stop')
            engine=Engine()
            result=run_task(engine,config,tools,out)
            self.assertEqual(result['status'],'completed',result.get('error'))
            self.assertEqual(engine.calls,3)
            self.assertIn(value,result['final_answer'])
            self.assertEqual([c.args[0] for c in tools._desktop_request.call_args_list],['windows','observe'])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root/'attempt'
        self.out.mkdir()
        self.config = dict(workspace=str(self.root), task='帮我读一下 Lark 消息',
                           permission_mode='auto', max_steps=4, max_tokens=2048,
                           max_total_tokens=32768, extensions={'desktop':True})

    def test_timeout_keeps_the_step_and_prefill_counts(self):
        from mana.agent.control import timeout_message,ActiveTimeExpired
        control=Control(self.out);(self.out/'cancel.request').touch()
        data=dict(step=5,stage='model_progress',phase='prefill',completed_tokens=529,input_tokens=20439)
        control.timeout_error=timeout_message(900,data,'帮我看战绩')
        with self.assertRaisesRegex(ActiveTimeExpired,'900.*第 5 步.*529/20439'):control.check()

    def test_default_desktop_text_preserves_exact_accessibility_labels(self):
        labels=[{'role':'Text','label':'Recent moves: E5, D4, F5, D5'}]
        with patch('mana.agent.window_text.subprocess.run') as ocr:
            result=visible_text(self.root/'desktop.png',labels,prefer_accessibility=True)
        ocr.assert_not_called()
        self.assertEqual(result['source'],'accessibility')
        self.assertEqual(result['text'],labels[0]['label'])

    def test_default_text_only_observation_reads_pixels_in_front_of_accessible_background(self):
        from PIL import Image
        from mana.agent.desktop_tools import _point_for_label
        tools=AgentTools(self.config,self.out)
        tools._desktop_windows={'w'}
        tools._desktop_labels={'w':'Document'}
        background=dict(role='Text',label='Outline')
        def capture(method,**kwargs):
            Image.new('RGB',(140,80),'white').save(kwargs['output'])
            return dict(observation='view',title='Document',controls=[background])
        blocks=[dict(text='Return to editor',x=12,y=6,width=100,height=16)]
        backend='windows_ocr' if os.name=='nt' else 'linux_ocr'
        with patch.object(tools,'_desktop_request',side_effect=capture), \
             patch('mana.agent.window_text.'+backend,return_value=(blocks,'en')):
            view=tools.desktop_observe('w')
        self.assertEqual(view['visible_text']['accessibility_text'],'Outline')
        self.assertEqual(tools._desktop_state['readout']['text'],'Return to editor')
        self.assertEqual(_point_for_label(tools._desktop_state,'Return to editor'),(62,14))

    def test_reasoning_only_at_ceiling_retries_without_replaying_calls(self):
        config=dict(self.config,task='Use a tool, then finish',max_tokens=4096,reasoning_effort='xhigh',
                    model=dict(active_context=114688, reasoning_efforts=['off','xhigh'],
                               capabilities=dict(max_output_tokens=4096)))
        tools=AgentTools(config,self.out)
        manager=Mock()
        invocations=[]
        def request(messages,tokens,defs,owner,protocol,count,**options):
            effort=options['reasoning_effort']
            invocations.append((count,effort))
            if count:
                result={'input_tokens':4932}
            elif len([x for x in invocations if not x[0]])==1:
                result=dict(text='',reasoning_content='still thinking',output_tokens=tokens,finish_reason='length')
            elif effort=='off':
                result=dict(text='<tool_call>{"name":"list_files","arguments":{}}</tool_call>',
                            output_tokens=15,finish_reason='stop')
            else:
                result=dict(text='Done',output_tokens=2,finish_reason='stop')
            q=Queue()
            q.put(dict(event='result',result=result))
            return q
        manager.agent_request.side_effect=request
        engine=WorkspaceEngine(manager,'fixture',Control(self.out),reasoning_effort='xhigh')
        result=run_task(engine,config,tools,self.out)
        self.assertEqual(result['status'],'completed',result.get('error'))
        self.assertEqual(invocations,[(True,'xhigh'),(False,'xhigh'),(True,'off'),(False,'off'),(True,'xhigh'),(False,'xhigh')])
        self.assertEqual((result['output_tokens'],result['tool_calls'],result['output_retries']),(4113,1,1))

    def test_long_model_turn_refreshes_an_observation_with_default_ocr(self):
        config=dict(self.config,task='Inspect the desktop window',tool_discovery='full')
        tools=AgentTools(config,self.out)
        tools._desktop_windows={'w'}
        tools._desktop_labels={'w':'Example'}
        tools._desktop_request=Mock(side_effect=lambda *a,**kw:dict(observation='view',title='Example',controls=[dict(label='Ready',role='Text',actions=[])]))
        tools.desktop_observe('w',screenshot=False)
        now=[100.]
        class PausingEngine:
            def generate_tools(self,messages,budget,definitions):
                if now[0]==100.:
                    now[0]+=95
                    return dict(text='',output_tokens=budget,finish_reason='length')
                return dict(text='Window observed.',output_tokens=4,finish_reason='stop')
        with patch('time.monotonic',side_effect=lambda:now[0]):
            result=run_task(PausingEngine(),config,tools,self.out)
        events=[json.loads(line) for line in (self.out/'events.jsonl').read_text('utf8').splitlines()]
        self.assertEqual([e['result']['ok'] for e in events if e.get('name')=='desktop_observe'],[True])
        self.assertEqual(result['status'],'completed',result.get('error'))

    @unittest.skipUnless(os.name=='nt','Windows OCR')
    def test_windows_ocr_reads_fixture_pixels(self):
        from PIL import Image,ImageDraw,ImageFont
        path=self.root/'fixture.png'
        image=Image.new('RGB',(800,90),'white')
        ImageDraw.Draw(image).text((20,12),'Meeting starts at eleven.',font=ImageFont.truetype('arial.ttf',36),fill='black')
        image.save(path)
        value=visible_text(path,[])
        if value['source']=='unavailable':
            self.skipTest('Windows OCR recognizer unavailable')
        self.assertEqual(value['source'],'window_ocr')
        self.assertIn('eleven',value['text'].lower())
        box, = value['blocks']
        self.assertGreater(box['width'], 100)
        self.assertTrue(0 < box['x'] < 100 and 0 < box['y'] < 64)

    @unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('tesseract'), 'Linux OCR')
    def test_linux_ocr_reads_window_text_and_restores_original_coordinates(self):
        from PIL import Image, ImageDraw, ImageFont
        from mana.agent.window_text import tesseract_languages
        if 'eng' not in tesseract_languages(shutil.which('tesseract'), os.environ.get('TESSDATA_PREFIX')):
            self.skipTest('English OCR data unavailable')
        path = self.root / 'fixture.png'
        image = Image.new('RGB', (800, 160), 'white')
        ImageDraw.Draw(image).text((90, 45), 'Meeting starts at eleven.',
                                   font=ImageFont.load_default(size=32), fill='black')
        image.save(path)
        value = visible_text(path, [], detailed=True)
        self.assertEqual(value['source'], 'window_ocr')
        self.assertIn('Meeting starts at eleven.', value['text'])
        box, = value['blocks']
        self.assertTrue(85 <= box['x'] <= 101 and 45 <= box['y'] < 70, box)

    def test_workspace_json_and_stream_route_without_model_guess(self):
        from tests.test_personal_sharing import workspace
        from tests.test_workspace_message_delivery import controlled_worker
        worker=controlled_worker()
        with workspace(self.root,worker_type=worker) as client:
            for stream in (False,True):
                for enabled in (True,False):
                    key=str(uuid4())
                    prompt='Use the desktop tools to read the latest entry in the Journal window'
                    r=client.post('/api/chats/'+key+'/turns',headers={'accept':'text/event-stream' if stream else 'application/json'},
                        json=dict(id=str(uuid4()),model='fixture',content=prompt,conversation=key,workspace_tools=enabled))
                    self.assertEqual(r.status_code,200,r.text[:150])
                    if stream:
                        packets=[json.loads(line[6:]) for line in r.text.splitlines() if line.startswith('data: {')]
                        chat=next(p['chat'] for p in packets if 'chat' in p)
                    else:
                        chat=r.json()
                    turn=chat['turns'][-1]
                    if enabled:self.assertTrue(turn['tool_pending'])
                    else:self.assertIn('unavailable',turn['answer']['content'])
            self.assertEqual(len(worker.tasks),2)
            self.assertEqual(worker.chats,[])

    def test_game_history_skips_plain_generation_for_both_transports(self):
        from tests.test_personal_sharing import workspace
        from tests.test_workspace_message_delivery import controlled_worker
        worker=controlled_worker()
        prompt='你用桌面工具看一下我英雄联盟最近几场的游戏记录数据是啥'
        with workspace(self.root,worker_type=worker) as client:
            for stream in (False,True):
                key=str(uuid4())
                resp=client.post('/api/chats/'+key+'/turns',headers={'accept':'text/event-stream' if stream else 'application/json'},
                    json=dict(id=str(uuid4()),model='fixture',content=prompt,conversation=key,workspace_tools=True))
                resp.raise_for_status()
                if stream:
                    packets=[json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith('data: {')]
                    self.assertLess(next(i for i,p in enumerate(packets) if p.get('stage')=='starting_task'),
                                    next(i for i,p in enumerate(packets) if 'chat' in p))
                    record=next(p['chat'] for p in packets if 'chat' in p)
                else:
                    record=resp.json()
                self.assertTrue(record['turns'][-1]['tool_pending'])
            self.assertEqual([task for _path,task in worker.tasks],[prompt,prompt])
            self.assertEqual(worker.chats,[])
