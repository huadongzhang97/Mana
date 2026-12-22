import contextlib
import json
import os
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import zipfile
from mana.agent.extended_tools import AgentTools
from mana.agent.extensions_config import extensions_config
from mana.agent.control import Interrupted
from mana.agent.protocol import validate_call
from mana.layout import PROJECT_ROOT


def cleanup_temp(directory):
    # Windows scanners can briefly retain a just-written JSON receipt. Retry
    # only transient sharing errors; never hide a persistent cleanup failure.
    import time,os
    for attempt in range(6):
        try:directory.cleanup();return
        except OSError as exc:
            if os.name!='nt' or getattr(exc,'winerror',None) not in (32,267) or attempt==5:raise
            time.sleep(.25*(attempt+1))

class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(cleanup_temp,self.tmp)
        self.root=Path(self.tmp.name)/'work';self.root.mkdir()
        self.out=Path(self.tmp.name)/'run';self.out.mkdir()

    def tools(self,extensions=None,mode='workspace',approve=False):
        config=dict(workspace=str(self.root),output=str(self.out),permission_mode=mode,commands={},
                    extensions=extensions or dict(documents=True))
        tools=AgentTools(config,self.out,lambda *a:dict(approved=approve))
        self.addCleanup(tools.close)
        return tools

    def execute(self,tools,name,**args):
        return tools.execute(validate_call(name,args,tools.definitions))

    def test_single_version_write_checked_before_creation_and_after_external_change(self):
        from mana.agent.deliverables import workspace_delivery
        tools=self.tools()
        tools.delivery_task='每个条目以最高修订号为准，在工作区保存 prices.json。'
        path='prices.json'
        wrong='{"items":[{"id":7,"revision":2},{"id":7,"revision":1}]}'
        bad=self.execute(tools,'create_file',path=path,content=wrong)
        self.assertFalse(bad['ok'])
        self.assertIn('different versions',bad['error'])
        self.assertFalse((self.root/path).exists())
        good=self.execute(tools,'create_file',path=path,content='{"items":[{"id":7,"revision":2}]}')
        self.assertTrue(good['ok'],good)
        self.assertEqual(workspace_delivery(tools.delivery_task,tools,answer='done'),[])
        (self.root/path).write_text(wrong)
        self.assertIn('different versions',workspace_delivery(tools.delivery_task,tools,answer='done')[0])

    def mcp_config(self,modern=False,timeout=3):
        return dict(documents=False,mcp_servers=dict(example=dict(
            argv=[sys.executable,str(PROJECT_ROOT/'examples/agent-extensions/mcp_server.py')]+(['--modern'] if modern else []),
            cwd=str(self.root),allowed_tools=['echo','write_note','wait','fail'],read_only_tools=['echo','wait','fail'],timeout_seconds=timeout)))

    def test_mcp_legacy_and_modern_real_process_roundtrips(self):
        for modern in (False,True):
            with self.subTest(modern=modern):
                tools=self.tools(self.mcp_config(modern))
                listing=self.execute(tools,'mcp_list_tools',server='example')
                self.assertTrue(listing['ok'],listing)
                self.assertEqual(listing['protocol'],'2026-07-28' if modern else '2025-11-25')
                result=self.execute(tools,'mcp_call',server='example',tool='echo',arguments_json='{"text":"hello"}')
                self.assertTrue(result['ok'],result);self.assertEqual(result['content'][0]['text'],'hello')
                invalid=self.execute(tools,'mcp_call',server='example',tool='echo',arguments_json='{"text":3}')
                self.assertFalse(invalid['ok'])
                failure=self.execute(tools,'mcp_call',server='example',tool='fail',arguments_json='{}')
                self.assertFalse(failure['ok'])
                tools.close()

    def test_mcp_write_requires_approval_and_readonly_annotation_is_not_trusted(self):
        tools=self.tools(self.mcp_config())
        denied=self.execute(tools,'mcp_call',server='example',tool='write_note',arguments_json='{"text":"blocked"}')
        self.assertFalse(denied['ok']);self.assertFalse((self.root/'mcp-note.txt').exists())
        tools.interact=lambda *a:dict(approved=True)
        result=self.execute(tools,'mcp_call',server='example',tool='write_note',arguments_json='{"text":"approved"}')
        self.assertTrue(result['ok']);self.assertEqual((self.root/'mcp-note.txt').read_text(),'approved')
        ro=self.tools(self.mcp_config(),mode='read-only',approve=True)
        denied=self.execute(ro,'mcp_call',server='example',tool='write_note',arguments_json='{"text":"bad"}')
        self.assertFalse(denied['ok']);self.assertEqual((self.root/'mcp-note.txt').read_text(),'approved')

    def test_mcp_timeout_closes_owned_server_and_does_not_retry(self):
        tools=self.tools(self.mcp_config(timeout=1))
        self.execute(tools,'mcp_list_tools',server='example')
        client=tools._mcp_clients['example'];proc=client.rpc.tree.proc
        result=self.execute(tools,'mcp_call',server='example',tool='wait',arguments_json='{}')
        self.assertFalse(result['ok']);self.assertIn('may have executed',result['error'])
        self.assertIsNotNone(proc.poll());self.assertNotIn('example',tools._mcp_clients)

    def test_extension_cancellation_closes_server_during_request(self):
        import time
        tools=self.tools(self.mcp_config(timeout=10))
        self.execute(tools,'mcp_list_tools',server='example')
        proc=tools._mcp_clients['example'].rpc.tree.proc
        begin=time.monotonic()
        def cancel():
            if time.monotonic()-begin>.3:raise Interrupted('cancelled')
        tools.check_cancel=cancel
        with self.assertRaises(Interrupted):
            self.execute(tools,'mcp_call',server='example',tool='wait',arguments_json='{}')
        tools.close()
        self.assertIsNotNone(proc.poll())
        self.assertLess(time.monotonic()-begin,4)

    def test_rpc_stalled_input_has_a_deadline_and_closes_process(self):
        import time
        from mana.agent.rpc import LineRPC
        config=dict(argv=[sys.executable,'-c','import time;time.sleep(60)'],cwd=str(self.root),env_keys=[])
        rpc=LineRPC('mana.agent.mcp_worker',config,self.out/'stalled.log')
        self.addCleanup(rpc.close)
        begin=time.monotonic()
        with self.assertRaises(TimeoutError):
            rpc.request('tools/call',dict(text='x'*262144),timeout=.4)
        self.assertIsNotNone(rpc.tree.proc.poll())
        self.assertTrue(rpc.closed)
        self.assertLess(time.monotonic()-begin,4)

    def test_document_tools_extract_actual_office_text_and_sources(self):
        with zipfile.ZipFile(self.root/'notes.docx','w') as z:
            z.writestr('word/document.xml','<document><p><t>Cache residency improves expert reuse.</t></p></document>')
        with zipfile.ZipFile(self.root/'sheet.xlsx','w') as z:
            z.writestr('xl/worksheets/sheet1.xml','<worksheet><row><c r="A1" t="inlineStr"><is><t>Budget</t></is></c><c r="B1"><v>32</v></c></row></worksheet>')
        with zipfile.ZipFile(self.root/'deck.pptx','w') as z:
            z.writestr('ppt/slides/slide1.xml','<slide><t>GPU transfer</t></slide>')
        tools=self.tools()
        for name,word in [('notes.docx','residency'),('sheet.xlsx','Budget'),('deck.pptx','transfer')]:
            result=self.execute(tools,'read_document',path=name)
            self.assertTrue(result['ok'],result);self.assertIn(word,str(result['units']))
        found=self.execute(tools,'search_documents',query='expert reuse')
        self.assertTrue(found['ok'],found);self.assertEqual(found['matches'][0]['path'],'notes.docx')
        self.assertFalse(self.execute(tools,'read_document',path='../secret.docx')['ok'])

    @unittest.skipUnless(os.name=='nt','Windows Job memory enforcement')
    def test_owned_parser_job_rejects_excess_allocation(self):
        import subprocess
        from mana.agent.processes import ProcessTree
        program="try:\n    bytearray(256*1024*1024)\nexcept MemoryError:\n    print('bounded',flush=True)\nelse:\n    print('unbounded',flush=True)"
        config=dict(argv=[sys.executable,'-c',program],cwd=str(self.root),env_keys=[])
        with (self.out/'memory.log').open('wb') as log:
            tree=ProcessTree('mana.agent.mcp_worker',config,subprocess.PIPE,log,memory_limit_bytes=128*1024*1024)
            try:
                tree.proc.wait(timeout=10)
                self.assertEqual(tree.proc.stdout.read().strip(),b'bounded')
            finally:
                tree.close();tree.proc.stdout.close()

    def test_pdf_real_text_page(self):
        # Minimal valid one-page PDF with an embedded text stream and xref.
        objects=[b'<< /Type /Catalog /Pages 2 0 R >>',b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
                 b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
                 b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>']
        stream=b'BT /F1 12 Tf 40 750 Td (Expert cache report) Tj ET'
        objects.append(b'<< /Length '+str(len(stream)).encode()+b' >>\nstream\n'+stream+b'\nendstream')
        data=b'%PDF-1.4\n';offsets=[0]
        for i,obj in enumerate(objects,1):
            offsets.append(len(data));data+=str(i).encode()+b' 0 obj\n'+obj+b'\nendobj\n'
        xref=len(data);data+=b'xref\n0 6\n0000000000 65535 f \n'
        data+=b''.join(('%010d 00000 n \n'%n).encode() for n in offsets[1:])
        data+=b'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n'+str(xref).encode()+b'\n%%EOF\n'
        (self.root/'report.pdf').write_bytes(data)
        result=self.execute(self.tools(),'read_document',path='report.pdf',start=1,count=1)
        self.assertTrue(result['ok'],result);self.assertIn('Expert cache report',result['units'][0]['text'])

    def test_browser_indicator_survives_document_switch_and_leaves_input_and_capture_clean(self):
        from io import BytesIO
        from PIL import Image
        from mana.agent.browser_pointer import HOST, paint
        from mana.agent.browser_worker import Browser
        browser = Browser(dict(artifacts=str(self.out/'artifacts'), origins=[]))
        self.addCleanup(browser.close)
        page = browser.page
        for _ in range(2):
            page.set_content('<body style="background:white"><input autofocus><button>Test</button></body>')
            page.locator('input').focus()
            paint(page)
            host = page.locator(HOST)
            self.assertEqual(host.evaluate("e => e.style.getPropertyValue('--x')"), '18px')
            self.assertTrue(page.locator('input').evaluate('e => e===document.activeElement'))
            target = page.locator('button')
            target.click(timeout=2000)
            self.assertTrue(target.evaluate('e => e===document.activeElement'))
            with Image.open(BytesIO(page.screenshot())) as image:
                self.assertEqual(image.convert('RGB').getpixel((50,1)), (23,106,255))
            name = browser.run('screenshot', {})['artifact']['name']
            with Image.open(browser.artifacts/name) as image:
                self.assertEqual(image.convert('RGB').getpixel((50,1)), (255,255,255))
            page.goto('about:blank')

    def test_browser_compound_fill_preserves_the_observed_submit_target(self):
        requests=[]
        class Page(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                html=b'''<form method="post" action="/orders">
                <input aria-label="Name" oninput="if(this.value==='change')this.form.querySelector('button').textContent='Changed'">
                <button>Submit</button></form>
                <button onclick="fetch('/metrics',{method:'POST'})">Telemetry</button>'''
                self.send_response(200);self.send_header('Content-Type','text/html');self.end_headers();self.wfile.write(html)
            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length',0)))
                requests.append(self.path)
                self.send_response(200);self.send_header('Content-Type','text/html');self.end_headers()
                self.wfile.write(b'<p>Recorded</p>')
        server=ThreadingHTTPServer(('127.0.0.1',0),Page)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        url='http://127.0.0.1:%d'%server.server_port
        tools=self.tools(dict(browser=dict(origins=[url],timeout_seconds=4)),approve=True)
        def refs(view):
            self.assertTrue(view['ok'],view)
            return {row['text']:row['ref'] for row in view['elements']}
        controls=refs(self.execute(tools,'browser_navigate',url=url))
        result=self.execute(tools,'browser_click',ref=controls['Telemetry'])
        self.assertFalse(result.get('form_submission'))
        controls=refs(self.execute(tools,'browser_snapshot'))
        self.assertFalse(self.execute(tools,'browser_fill',ref=controls['Name'],
                         submit_ref=controls['Submit'],text='change')['ok'])
        self.assertNotIn('/orders',requests)
        controls=refs(self.execute(tools,'browser_navigate',url=url))
        result=self.execute(tools,'browser_fill',ref=controls['Name'],submit_ref=controls['Submit'],text='Ada')
        self.assertTrue(result['ok'],result)
        self.assertTrue(result['value_verified'])
        self.assertTrue(result['submit_clicked'])
        self.assertTrue(result['form_submission'])
        self.assertEqual(requests.count('/orders'),1)

    def test_browser_select_verifies_label_and_rejects_ambiguous_or_changed_controls(self):
        posted=[]
        class Page(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                html=b'''<form method="post">
                <select onchange="if(this.value==='x')this.selectedIndex=0" name="region">
                  <option value="0">None</option><option value="n">North</option>
                  <option disabled>West</option><option hidden>Secret</option>
                  <option>South</option><option>South</option><option value="x">Reset</option>
                </select><button>Send</button></form>
                <select multiple><option selected>Existing</option><option>North</option></select>'''
                self.send_response(200);self.send_header('Content-Type','text/html');self.end_headers()
                self.wfile.write(html)
            def do_POST(self):
                posted.append(self.rfile.read(int(self.headers['Content-Length'])))
                self.send_response(200);self.send_header('Content-Type','text/html');self.end_headers()
                self.wfile.write(b'<p>Recorded</p>')
        server=ThreadingHTTPServer(('127.0.0.1',0),Page)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        url='http://127.0.0.1:%d'%server.server_port
        tools=self.tools(dict(browser=dict(origins=[url],timeout_seconds=4)),approve=True)
        original=self.execute(tools,'browser_navigate',url=url)['elements']
        self.assertEqual(original[0]['selected'],['None'])
        self.assertNotIn('West',original[0]['options'])
        self.assertNotIn('Secret',original[0]['options'])
        for label in ('West','Secret','South','Reset','n'):
            view=self.execute(tools,'browser_snapshot')['elements']
            self.assertFalse(self.execute(tools,'browser_fill',ref=view[0]['ref'],
                             text=label,submit_ref=view[1]['ref'])['ok'])
        self.assertFalse(posted)
        view=self.execute(tools,'browser_snapshot')['elements']
        self.assertFalse(self.execute(tools,'browser_fill',ref=view[2]['ref'],text='North')['ok'])
        chosen=self.execute(tools,'browser_fill',ref=view[0]['ref'],text='North')
        self.assertTrue(chosen['value_verified'])
        self.assertEqual(chosen['elements'][0]['selected'],['North'])
        self.assertEqual(chosen['elements'][2]['selected'],['Existing'])
        self.assertIn('selections',chosen['changed_fields'])
        self.assertFalse(self.execute(tools,'browser_fill',ref=original[0]['ref'],text='North')['ok'])
        view=chosen['elements']
        result=self.execute(tools,'browser_fill',ref=view[0]['ref'],text='North',submit_ref=view[1]['ref'])
        self.assertTrue(result['form_submission'],result)
        self.assertEqual(posted,[b'region=n'])

    def test_browser_real_navigation_fill_click_and_redirect_boundary(self):
        forbidden=[]
        class Other(BaseHTTPRequestHandler):
            def log_message(self,*a):pass
            def do_GET(self):forbidden.append(self.path);self.send_response(200);self.end_headers()
        other=ThreadingHTTPServer(('127.0.0.1',0),Other)
        thread=threading.Thread(target=other.serve_forever,daemon=True);thread.start()
        self.addCleanup(other.server_close);self.addCleanup(other.shutdown)
        class Page(BaseHTTPRequestHandler):
            def log_message(self,*a):pass
            def do_GET(self):
                if self.path=='/redirect':
                    self.send_response(302);self.send_header('Location','http://127.0.0.1:%d/private'%other.server_port);self.end_headers();return
                body=b'<html><title>Agent fixture</title><body><input aria-label="Name"><button onclick="document.querySelector(\'p\').textContent=\'Hello \'+document.querySelector(\'input\').value">Greet</button><p>Ready</p></body></html>'
                self.send_response(200);self.send_header('Content-Type','text/html');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        server=ThreadingHTTPServer(('127.0.0.1',0),Page)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        base='http://127.0.0.1:%d'%server.server_port
        tools=self.tools(dict(documents=False,browser=dict(origins=[base],timeout_seconds=10)),approve=True)
        page=self.execute(tools,'browser_navigate',url=base)
        self.assertTrue(page['ok'],page)
        ref=next(e['ref'] for e in page['elements'] if e['tag']=='input')
        page=self.execute(tools,'browser_fill',ref=ref,text='Mana')
        self.assertTrue(page['ok'],page)
        self.assertTrue(page['value_verified'])
        self.assertEqual(page['focused_element']['text'],'Name')
        stale=self.execute(tools,'browser_click',ref=ref)
        self.assertFalse(stale['ok'])
        page=self.execute(tools,'browser_snapshot',query='Greet',limit=1)
        self.assertEqual([e['text'] for e in page['elements']],['Greet'])
        ref=page['elements'][0]['ref']
        page=self.execute(tools,'browser_click',ref=ref)
        self.assertTrue(page['ok'],page);self.assertIn('Hello Mana',page['text'])
        self.assertIn('text',page['changed_fields'])
        shot=self.execute(tools,'browser_screenshot')
        self.assertTrue(shot['ok'],shot);self.assertTrue((self.out/'artifacts'/shot['artifact']['name']).exists())
        denied=self.execute(tools,'browser_navigate',url=base+'/redirect')
        self.assertFalse(denied['ok']);self.assertEqual(forbidden,[])
        tools.close()

    def test_extension_configuration_rejects_untrusted_launch_fields(self):
        for config in [dict(mcp_servers={'x':dict(argv='shell')}),dict(browser=dict(origins=['file:///etc']))]:
            with self.assertRaises(ValueError):extensions_config(config)

    def test_every_native_protocol_executes_document_and_mcp_tools(self):
        from test_agent_closeout import ScriptedEngine,frame
        from mana.agent.native_protocols import PROTOCOLS
        from mana.agent.runtime import run_task
        (self.root/'note.md').write_text('Shared tool extensions.',encoding='utf-8')
        for protocol in PROTOCOLS.values():
            with self.subTest(protocol=protocol):
                out=self.out/protocol;out.mkdir()
                config=dict(workspace=str(self.root),output=str(out),permission_mode='workspace',commands={},
                    extensions=dict(self.mcp_config(),documents=True),task='read and echo',max_steps=5,max_tokens=256)
                tools=AgentTools(config,out)
                engine=ScriptedEngine(protocol,[
                    frame(protocol,'read_document',path='note.md'),
                    frame(protocol,'mcp_list_tools',server='example'),
                    frame(protocol,'mcp_call',server='example',tool='echo',arguments_json='{"text":"Shared tool extensions."}'),
                    json.dumps(dict(final='done')) if protocol=='harmony' else 'done'])
                result=run_task(engine,config,tools,out)
                self.assertEqual(result['status'],'completed',result)
                self.assertEqual(result['tool_calls'],3)
                rows=[json.loads(p.read_text(encoding='utf-8')) for p in (out/'calls').glob('*.json')]
                self.assertTrue(all(row['result']['ok'] for row in rows),rows)
                self.assertEqual(tools._mcp_clients,{})

    def test_artifact_endpoint_authentication_and_paths(self):
        import base64
        import time
        import urllib.request
        import urllib.error
        from test_agent_product import FakeManager
        from mana.agent.service import AgentService
        from mana.serving.service import make_worker_server,Conversations
        manager=FakeManager(self.out/'models',['done'])
        service=AgentService(manager,self.out/'sessions',[self.root]);self.addCleanup(service.close)
        row=service.submit(dict(task='test',permission='read-only'))
        for _ in range(150):
            if service.read(row['id'])['status']=='completed':break
            time.sleep(.02)
        attempt=row['attempts'][-1];name='browser-'+('a'*32)+'.png'
        folder=service.folder(row['id'])/attempt/'artifacts';folder.mkdir()
        data=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l9sAAAAASUVORK5CYII=')
        (folder/name).write_bytes(data)
        server=make_worker_server(manager,Conversations(self.out/'chats.db'),port=0,api_key='key')
        server.agent_service=service
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        url='http://127.0.0.1:%d/api/agent/sessions/%s/artifacts/%s/%s'%(server.server_port,row['id'],attempt,name)
        with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(url)
        self.assertEqual(error.exception.code,401)
        with urllib.request.urlopen(urllib.request.Request(url,headers={'Authorization':'Bearer key'})) as response:
            self.assertEqual(response.headers['Content-Type'],'image/png');self.assertEqual(response.read(),data)
        with self.assertRaises(ValueError):service.artifact(row['id'],attempt,'../private.png')


if __name__=='__main__':unittest.main()
