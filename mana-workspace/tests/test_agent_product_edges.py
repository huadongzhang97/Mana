"""Boundary regression for real terminal lifetime, artifact HTTP and image providers."""
import base64,io,json,os,threading,time,tempfile,unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from unittest.mock import patch
from mana.agent.extended_tools import AgentTools
from mana.agent.artifacts import reserve,register
from mana.agent.service import AgentService
from mana.agent.image_worker import remote
from mana.agent.authoring import replace_runs,page_index
from mana.serving.service import Conversations,make_worker_server
from test_agent_product import FakeManager,call

class ProductEdges(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.work=self.root/'work';self.work.mkdir();self.out=self.root/'out';self.out.mkdir()

    def test_replacement_does_not_reprocess_inserted_text(self):
        class Run:
            def __init__(self,text):self.text=text
        class Paragraph:
            def __init__(self,values):self.runs=[Run(v) for v in values]
            @property
            def text(self):return ''.join(r.text for r in self.runs)
        for values,old,new,expected in [(['a',' a'],'a','aa','aa aa'),(['hel','lo world'],'hello','hello!','hello! world')]:
            p=Paragraph(values);hits=replace_runs(p,old,new)
            self.assertEqual(p.text,expected);self.assertEqual(hits,''.join(values).count(old))
        for n in [0,-1,True,3]:
            with self.assertRaises(ValueError):page_index(n,2)

    def test_images_api_generation_and_multipart_edits(self):
        from PIL import Image
        raw=io.BytesIO();Image.new('RGB',(32,32),'red').save(raw,format='PNG');png=raw.getvalue()
        seen=[]
        class API(BaseHTTPRequestHandler):
            def log_message(self,*a):pass
            def do_POST(self):
                body=self.rfile.read(int(self.headers['Content-Length']))
                seen.append((self.path,self.headers['Content-Type'],self.headers.get('Authorization'),body))
                data=json.dumps(dict(data=[dict(b64_json=base64.b64encode(png).decode())])).encode()
                self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        server=ThreadingHTTPServer(('127.0.0.1',0),API);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(lambda:(server.shutdown(),server.server_close(),thread.join(2)))
        config=dict(url='http://127.0.0.1:'+str(server.server_port)+'/v1',model='test-image',timeout_seconds=10,api_key_env='MANA_TEST_IMAGE_KEY')
        source=self.work/'source.jpg';Image.new('RGB',(32,32),'blue').save(source)
        args=dict(prompt='test',path=str(self.out/'generated.png'),width=512,height=512)
        with patch.dict(os.environ,{'MANA_TEST_IMAGE_KEY':'fixture-only'}):
            self.assertEqual(remote(config,args)['width'],32)
            remote(config,dict(args,source=str(source),path=str(self.out/'edited.png')))
        self.assertEqual(seen[0][0],'/v1/images/generations');self.assertEqual(json.loads(seen[0][3])['model'],'test-image')
        self.assertEqual(seen[1][0],'/v1/images/edits');self.assertIn('multipart/form-data',seen[1][1])
        self.assertIn(b'\x89PNG',seen[1][3]);self.assertEqual(seen[1][2],'Bearer fixture-only')
        self.assertEqual((self.out/'edited.png').read_bytes(),png)

    def test_terminal_stop_kills_child_and_preserves_quoted_arguments(self):
        def alive(pid):
            if os.name!='nt':
                try:os.kill(pid,0);return True
                except ProcessLookupError:return False
            import ctypes
            k=ctypes.WinDLL('kernel32',use_last_error=True)
            k.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong];k.OpenProcess.restype=ctypes.c_void_p
            k.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)]
            k.CloseHandle.argtypes=[ctypes.c_void_p]
            h=k.OpenProcess(0x1000,False,pid)
            if not h:return False
            try:
                code=ctypes.c_ulong();return bool(k.GetExitCodeProcess(h,ctypes.byref(code))) and code.value==259
            finally:k.CloseHandle(h)
        tools=AgentTools(dict(workspace=str(self.work),permission_mode='ask',allow_exec=True),self.out,interact=lambda *a:dict(approved=True));self.addCleanup(tools.close)
        code="import subprocess,sys;from pathlib import Path;p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)']);Path('child.pid').write_text(str(p.pid));print('READY quoted value',flush=True);input()"
        result=tools.execute(call('terminal_start',argv=['python','-u','-c',code]));self.assertTrue(result['ok'],result)
        ident=result['terminal_id'];deadline=time.monotonic()+10;output=''
        while time.monotonic()<deadline:
            output=tools.terminal_read(ident)['output']
            if 'READY quoted value' in output:break
            time.sleep(.1)
        self.assertIn('READY quoted value',output);pid=int((self.work/'child.pid').read_text());self.assertTrue(alive(pid))
        tools.terminal_stop(ident)
        deadline=time.monotonic()+5
        while alive(pid) and time.monotonic()<deadline:time.sleep(.1)
        self.assertFalse(alive(pid))
        with self.assertRaises(ValueError):tools.terminal_read(ident)

    def test_html_artifact_and_settings_api_keep_authentication(self):
        manager=FakeManager(self.root/'manager',['Done'])
        service=AgentService(manager,self.root/'agents',[self.work]);self.addCleanup(service.close)
        row=service.submit(dict(task='test',permission='read-only'));ident=row['id'];deadline=time.monotonic()+5
        while service.read(ident)['status'] in ('queued','running') and time.monotonic()<deadline:time.sleep(.02)
        attempt=row['attempts'][0];folder=service.directory/ident/attempt
        target=reserve(folder,'page.html');target.write_text('<script>danger()</script><p>saved</p>');register(folder,target,'page.html')
        server=make_worker_server(manager,Conversations(self.root/'chats'),port=0,api_key='key');server.agent_service=service
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();self.addCleanup(lambda:(server.shutdown(),server.server_close(),thread.join(2)))
        base='http://127.0.0.1:'+str(server.server_port);url=base+'/api/agent/sessions/'+ident+'/artifacts/'+attempt+'/'+target.name
        for static in ('/agent','/agent.js'):
            with self.assertRaises(HTTPError) as retired:urlopen(base+static)
            self.assertEqual(retired.exception.code,404)
        with self.assertRaises(HTTPError):urlopen(url)
        with urlopen(Request(url,headers={'Authorization':'Bearer key'})) as r:
            self.assertEqual(r.headers['Content-Disposition'],'attachment');self.assertIn("default-src 'none'",r.headers['Content-Security-Policy'])
            self.assertEqual(r.headers['Content-Type'],'text/html')
        for method in ('GET','POST'):
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(base+'/api/agent/extensions',data=b'{}' if method=='POST' else None,method=method,headers={'Content-Type':'application/json'}))
            self.assertEqual(error.exception.code,401)
