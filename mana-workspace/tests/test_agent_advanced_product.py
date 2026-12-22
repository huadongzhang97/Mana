import base64
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from test_agent_product import FakeManager
from test_agent_advanced import fixture
from mana.agent.service import AgentService
from mana.serving.service import make_worker_server,Conversations

class AdvancedProductTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.work=self.root/'work';self.work.mkdir()
        self.addCleanup(self.temp.cleanup)
        self.manager=FakeManager(self.root/'manager',[])
    def test_upload_is_unique_bounded_and_guarded(self):
        service=AgentService(self.manager,self.root/'agents',[self.work]);self.addCleanup(service.close)
        body=dict(workspace='0',name='image.png',data=base64.b64encode(b'fixture').decode())
        first=service.upload(body);second=service.upload(body)
        self.assertNotEqual(first['path'],second['path'])
        self.assertEqual((self.work/first['path']).read_bytes(),b'fixture')
        for change in [dict(name='../bad.png'),dict(name='..\\bad.png'),dict(name='bad.exe'),dict(workspace='9'),dict(data='not-base64!')]:
            with self.assertRaises(ValueError):service.upload(dict(body,**change))
    def test_http_oauth_and_upload_routes_require_studio_auth(self):
        mock=fixture.server(oauth=True);thread=threading.Thread(target=mock.serve_forever,daemon=True);thread.start()
        self.addCleanup(lambda:(mock.shutdown(),mock.server_close(),thread.join(2)))
        base='http://127.0.0.1:'+str(mock.server_port)
        profile=self.root/'profile.json'
        profile.write_text(json.dumps(dict(extensions=dict(ocr=True,vision=True,semantic=True,mcp_servers=dict(remote=dict(
            url=base+'/mcp',allowed_tools=['echo'],read_only_tools=['echo'],oauth=dict(allowed_origins=[base],scopes=['tools:read'])))))))
        service=AgentService(self.manager,self.root/'agents',[self.work],profile);self.addCleanup(service.close)
        self.addCleanup(lambda:service.oauth.disconnect('remote'))
        # Workspace server applies authentication before routing Agent APIs.
        server=make_worker_server(self.manager,Conversations(self.root/'chats'),host='127.0.0.1',port=0,api_key='key')
        server.agent_service=service
        serving=threading.Thread(target=server.serve_forever,daemon=True);serving.start()
        self.addCleanup(lambda:(server.shutdown(),server.server_close(),serving.join(2)))
        url='http://127.0.0.1:'+str(server.server_port)
        def request(path,body=None,auth=True,origin=None):
            headers={'Content-Type':'application/json'}
            if auth:headers['Authorization']='Bearer key'
            if origin:headers['Origin']=origin
            return urlopen(Request(url+path,data=json.dumps(body).encode() if body is not None else None,headers=headers),timeout=20)
        for path,body in [('/api/agent/oauth/remote',None),('/api/agent/oauth/remote/start',{}),('/api/agent/uploads',{})]:
            with self.assertRaises(HTTPError) as error:request(path,body,False)
            self.assertEqual(error.exception.code,401)
        with self.assertRaises(HTTPError) as error:request('/api/agent/oauth/remote/start',{},origin='https://evil.example')
        self.assertEqual(error.exception.code,403)
        with request('/api/agent/oauth/remote/start',{}) as r:login=json.load(r)
        with urlopen(login['authorization_url']) as r:self.assertEqual(r.status,200)
        with request('/api/agent/oauth/remote') as r:self.assertTrue(json.load(r)['connected'])
        with request('/api/agent/uploads',dict(workspace='0',name='note.txt',data=base64.b64encode(b'test').decode())) as r:self.assertEqual(r.status,201)
        with request('/api/agent/info') as r:
            info=json.load(r);self.assertTrue(info['extensions']['vision']);self.assertNotIn('access_token',json.dumps(info))
        with request('/api/agent/oauth/remote/disconnect',{}) as r:self.assertTrue(json.load(r)['disconnected'])

