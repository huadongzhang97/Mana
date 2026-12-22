import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock,patch
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from mana.agent.svg import validate_svg
from mana.agent.extended_tools import AgentTools
from mana.agent.runtime import run_task
from mana.agent.service import AgentService
from mana.serving.service import make_worker_server,Conversations
from test_agent_product import FakeManager,call

SVG='<svg xmlns="http://www.w3.org/2000/svg" width="160" height="100" viewBox="0 0 160 100"><rect width="160" height="100" fill="#eef"/><circle cx="80" cy="50" r="30" fill="#e70"/></svg>'

class SVGTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.work=self.root/'work';self.work.mkdir()
        self.out=self.root/'out';self.out.mkdir()
        self.config=dict(workspace=str(self.work),permission_mode='read-only',task='Draw an SVG',
                         max_steps=8,max_tokens=100,max_total_tokens=10000)
        self.tools=AgentTools(self.config,self.out);self.addCleanup(self.tools.close)

    def test_state_read_retries_transient_windows_replace_lock(self):
        from mana.agent.storage import read_json
        with patch.object(Path,'read_text',side_effect=[PermissionError('sharing lock'),'{"status":"completed"}']) as read:
            self.assertEqual(read_json(self.out/'result.json')['status'],'completed')
            self.assertEqual(read.call_count,2)

    def test_static_validation_preserves_drawing_and_local_gradients(self):
        source,w,h=validate_svg(SVG)
        self.assertEqual((w,h),(160,100));self.assertIn('#e70',source)
        source,w,h=validate_svg('<svg viewBox="0 0 20 10"><defs><linearGradient id="a"><stop offset="0" stop-color="red"/></linearGradient></defs><path d="M0 0L10 10" stroke="url(#a)"/></svg>')
        self.assertEqual((w,h),(20,10));self.assertIn('url(#a)',source)
        self.assertEqual(validate_svg(source)[0],source)

    def test_active_external_and_excessive_svg_rejected(self):
        invalid=[
          '<svg><script>alert(1)</script></svg>',
          '<svg onload="alert(1)"/>',
          '<svg><foreignObject><p>html</p></foreignObject></svg>',
          '<svg><image href="file:///secret"/></svg>',
          '<svg><style>@import "https://example.com";</style></svg>',
          '<svg><rect fill="url(https://example.com/x)"/></svg>',
          '<svg><rect style="fill:u\\72l(https://example.com/x)"/></svg>',
          '<!DOCTYPE svg [<!ENTITY x "bad">]><svg><text>&x;</text></svg>',
          '<svg width="99999"/>','<svg viewBox="0 0 nan 2"/>',
          '<svg><rect fill="url(#missing)"/></svg>',
          '<svg><pattern id="a"><rect fill="url(#a)"/></pattern></svg>',
          '<svg><g id="x"/><g id="x"/></svg>',
          '<svg>'+('<g>'*33)+('</g>'*33)+'</svg>',
          '<svg>'+('<circle/>'*2001)+'</svg>']
        for source in invalid:
            with self.subTest(source=source[:80]),self.assertRaises(ValueError):validate_svg(source)

    def test_readonly_svg_renders_real_preview_without_workspace_write(self):
        names={d['function']['name'] for d in self.tools.definitions}
        self.assertIn('create_svg',names);self.assertNotIn('create_file',names)
        result=self.tools.execute(call('create_svg',name='drawing.svg',svg=SVG))
        self.assertTrue(result['ok'],result)
        artifact=result['artifact']
        self.assertEqual(list(self.work.iterdir()),[])
        self.assertEqual(self.tools.changes,[])
        self.assertTrue((self.out/'artifacts'/artifact['preview_name']).read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
        again=self.tools.preview_svg('@artifact/'+artifact['name'])
        self.assertEqual(artifact['name'],again['artifact']['name'])
        self.assertTrue(again['reused']);self.assertEqual(len(self.tools.artifacts),1)
        self.assertEqual(self.tools._image_path('@artifact/'+artifact['name']).name,artifact['preview_name'])
        second=self.tools.create_svg('drawing.svg',SVG)
        self.assertNotEqual(artifact['name'],second['artifact']['name'])
        self.assertEqual(len(self.tools.artifacts),2)

    def test_invalid_or_failed_render_publishes_no_artifact(self):
        bad=self.tools.execute(call('create_svg',name='../bad.svg',svg=SVG));self.assertFalse(bad['ok'])
        with patch('mana.agent.rpc.LineRPC') as rpc:
            rpc.return_value.request.side_effect=ValueError('render failed')
            result=self.tools.execute(call('create_svg',name='good.svg',svg=SVG))
            self.assertFalse(result['ok']);rpc.return_value.close.assert_called_once()
        self.assertFalse(list((self.out/'artifacts').glob('*')))

    def run_responses(self,responses,**config):
        engine=Mock(spec=["generate_tools", "count_tools"]);engine.count_tools.return_value=100
        engine.generate_tools.side_effect=responses
        result=run_task(engine,dict(self.config,**config),self.tools,self.out)
        return result,engine

    def test_truncation_retry_does_not_execute_partial_calls(self):
        text='<tool_call>'+json.dumps(dict(name='remember',arguments=dict(text='only once')))+'</tool_call>'
        bad=dict(text=text,finish_reason='length',output_tokens=100,output_includes_eos=False)
        good=dict(text=text,finish_reason='eos',output_tokens=120,output_includes_eos=True)
        final=dict(text='Done',finish_reason='eos',output_tokens=2,output_includes_eos=True)
        with patch.object(self.tools,'remember',wraps=self.tools.remember) as remember:
            result,engine=self.run_responses([bad,good,final])
            self.assertEqual(result['status'],'completed');remember.assert_called_once()
        self.assertEqual([c.args[1] for c in engine.generate_tools.call_args_list],[100,200,100])
        self.assertEqual(engine.generate_tools.call_args_list[0].args[0][1]['content'],'Draw an SVG')
        self.assertEqual(result['output_retries'],1)

    def test_retry_honors_total_context_model_and_explicit_disable(self):
        for options in [dict(auto_output_tokens=False),dict(max_total_tokens=150),dict(max_steps=1),
                        dict(model=dict(capabilities=dict(max_output_tokens=100))),
                        dict(model=dict(settings=dict(context=264)))]:
            with self.subTest(options=options):
                result,engine=self.run_responses([dict(text='<tool_call>',finish_reason='length',output_tokens=100)],**options)
                self.assertEqual(result['status'],'output_limit');self.assertEqual(engine.generate_tools.call_count,1)
                self.assertEqual(result['partial_answer'],'<tool_call>')

    def test_retry_stops_after_three_expansions(self):
        result,engine=self.run_responses([dict(text='incomplete',finish_reason='length',output_tokens=n)
                                        for n in (100,200,400,800)])
        self.assertEqual(result['output_retries'],3);self.assertEqual(result['status'],'output_limit')
        self.assertEqual([c.args[1] for c in engine.generate_tools.call_args_list],[100,200,400,800])

    def test_svg_api_mime_auth_and_attempt_scope(self):
        manager=FakeManager(self.root/'manager',['Done'])
        service=AgentService(manager,self.root/'agents',[self.work]);self.addCleanup(service.close)
        row=service.submit(dict(task='test',permission='read-only'))
        deadline=time.monotonic()+5
        while service.read(row['id'])['status'] in ('queued','running') and time.monotonic()<deadline:time.sleep(.02)
        ident=row['id'];attempt=row['attempts'][0]
        folder=service.directory/ident/attempt/'artifacts';folder.mkdir()
        name='svg-'+'a'*32+'.svg';(folder/name).write_text(SVG)
        server=make_worker_server(manager,Conversations(self.root/'chats'),port=0,api_key='key');server.agent_service=service
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(lambda:(server.shutdown(),server.server_close(),thread.join(2)))
        url='http://127.0.0.1:'+str(server.server_port)+'/api/agent/sessions/'+ident+'/artifacts/'+attempt+'/'+name
        with self.assertRaises(HTTPError) as error:urlopen(url)
        self.assertEqual(error.exception.code,401)
        with urlopen(Request(url,headers={'Authorization':'Bearer key'})) as response:
            self.assertEqual(response.headers['Content-Type'],'image/svg+xml')
            self.assertEqual(response.headers['Content-Disposition'],'attachment')
            self.assertIn('sandbox',response.headers['Content-Security-Policy'])
            self.assertIn(b'<svg',response.read())
        with self.assertRaises(ValueError):service.artifact(ident,'b'*32,name)
        (folder/name).write_text('<svg><script>bad</script></svg>')
        with self.assertRaises(ValueError):service.artifact(ident,attempt,name)
