import base64
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from mana.agent.extended_tools import AgentTools
from mana.agent.extensions_config import extensions_config
from mana.agent.protocol import validate_call
from mana.agent.credentials import CredentialStore,default_store
from mana.agent.oauth import OAuthManager,access_token,discover
from mana.layout import PROJECT_ROOT

spec=importlib.util.spec_from_file_location('http_fixture',PROJECT_ROOT/'examples/agent-extensions/http_mcp_server.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)

class AdvancedTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.work=self.root/'work';self.work.mkdir();self.out=self.root/'run';self.out.mkdir()
        self.addCleanup(self.tmp.cleanup)
    def server(self,**kwargs):
        server=fixture.server(**kwargs);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(lambda:(server.shutdown(),server.server_close(),thread.join(2)))
        return server
    def config(self,server,oauth=False,**extra):
        url='http://127.0.0.1:'+str(server.server_port)
        spec=dict(url=url+'/mcp',allowed_tools=['echo','slow','write'],read_only_tools=['echo','slow'],timeout_seconds=5,**extra)
        if oauth:spec['oauth']=dict(allowed_origins=[url],scopes=['tools:read'])
        return extensions_config(dict(mcp_servers=dict(remote=spec)))
    def tools(self,extensions,mode='workspace'):
        t=AgentTools(dict(workspace=str(self.work),permission_mode=mode,extensions=extensions),self.out)
        self.addCleanup(t.close);return t
    def call(self,t,name,**args):return t.execute(validate_call(name,args,t.definitions))
    def test_http_modern_legacy_json_sse_and_operator_permissions(self):
        for modern,sse in ((True,True),(False,False)):
            with self.subTest(modern=modern):
                server=self.server(modern=modern,sse=sse);t=self.tools(self.config(server))
                listing=self.call(t,'mcp_list_tools',server='remote');self.assertTrue(listing['ok'],listing)
                result=self.call(t,'mcp_call',server='remote',tool='echo',arguments_json=json.dumps(dict(text='hello 世界\n')))
                self.assertTrue(result['ok'],result);self.assertEqual(result['content'][0]['text'],'hello 世界\n')
                self.assertFalse(self.call(t,'mcp_call',server='remote',tool='write',arguments_json='{}')['ok']);self.assertEqual(server.writes,0)
                t.close()
                if not modern:self.assertTrue(any(session=='fixture-session' for _,session in server.calls))
    def test_http_unauthorized_never_downgrades_or_replays(self):
        server=self.server(oauth=True);t=self.tools(self.config(server))
        result=self.call(t,'mcp_list_tools',server='remote')
        self.assertFalse(result['ok']);self.assertIn('authorization',result['error'])
        self.assertEqual(len(server.calls),1)
    def test_http_timeout_closes_and_never_retries(self):
        server=self.server();config=self.config(server);config['mcp_servers']['remote']['timeout_seconds']=1
        t=self.tools(config);self.assertTrue(self.call(t,'mcp_list_tools',server='remote')['ok'])
        proc=t._mcp_clients['remote'].rpc.tree.proc;before=len(server.calls)
        result=self.call(t,'mcp_call',server='remote',tool='slow',arguments_json='{}')
        self.assertFalse(result['ok']);self.assertIsNotNone(proc.poll());self.assertEqual(len(server.calls),before+1)
    def test_redirect_does_not_forward_bearer(self):
        server=self.server();config=self.config(server);config['mcp_servers']['remote']['url']=config['mcp_servers']['remote']['url'].replace('/mcp','/redirect')
        config['mcp_servers']['remote']['bearer_env']='MANA_TEST_BEARER'
        with patch.dict(os.environ,MANA_TEST_BEARER='never-log-this-secret'):
            result=self.call(self.tools(config),'mcp_list_tools',server='remote')
        self.assertFalse(result['ok']);self.assertEqual(server.wrong,0);self.assertNotIn('never-log',json.dumps(result))
    def test_oauth_pkce_state_refresh_secret_storage_and_http_use(self):
        server=self.server(oauth=True);config=self.config(server,oauth=True);s=config['mcp_servers']['remote']
        store=default_store();self.addCleanup(lambda:store.delete(s))
        manager=OAuthManager(config['mcp_servers'],store);self.addCleanup(manager.close)
        login=manager.begin('remote')
        with self.assertRaises(HTTPError):urlopen(login['callback']+'?state=wrong&code=bad')
        with urlopen(login['authorization_url']) as response:self.assertEqual(response.status,200)
        self.assertTrue(manager.status('remote')['connected'])
        saved=store.read(s);self.assertNotIn(b'fixture-access',store.path(s).read_bytes()) if os.name=='nt' else None
        saved['expires_at']=time.time()-1;store.write(s,saved)
        self.assertEqual(access_token(s,store),'fixture-access');self.assertEqual(server.grants[-1]['grant_type'],['refresh_token'])
        result=self.call(self.tools(config),'mcp_call',server='remote',tool='echo',arguments_json='{"text":"oauth works"}')
        self.assertTrue(result['ok'],result)
        manager.disconnect('remote');self.assertFalse(manager.status('remote')['connected'])
    def test_oauth_metadata_origin_and_scopes_are_not_auto_trusted(self):
        server=self.server(oauth=True);config=self.config(server,oauth=True);s=config['mcp_servers']['remote']
        s['oauth']['allowed_origins']=['https://example.com']
        with self.assertRaisesRegex(ValueError,'allow'):discover(s)
        s['oauth']['allowed_origins']=['http://127.0.0.1:'+str(server.server_port)];s['oauth']['scopes']=[]
        with self.assertRaisesRegex(ValueError,'scopes'):discover(s)
    def test_config_protects_external_files_and_rejects_inline_secrets(self):
        server=self.server();config=self.config(server)
        for field,value in [('url','http://example.com/mcp'),('token','secret'),('headers',{'Authorization':'secret'})]:
            raw=json.loads(json.dumps(config));raw['mcp_servers']['remote'][field]=value
            with self.assertRaises(ValueError):extensions_config(raw)
        t=self.tools(extensions_config(dict(ocr=True,vision=True,semantic=True)))
        self.assertTrue({'ocr_document','understand_image','semantic_search'}<=set(d['function']['name'] for d in t.definitions))
        for name in ('.agent-private/token','.agent-models/model','.venv-agent-tools/x'):
            with self.assertRaises(ValueError):t.path(name)
        with self.assertRaises(ValueError):t._image_path('@artifact/../token')
    def test_header_validation(self):
        from mana.agent.http_mcp_worker import header_paths,header_value
        self.assertTrue(header_value('秘密').startswith('=?base64?'))
        for schema in [dict(type='object',properties=dict(x={'type':'number','x-mcp-header':'x'})),
                       {'items':{'type':'string','x-mcp-header':'x'}},
                       dict(type='object',properties=dict(x={'type':'string','x-mcp-header':'x\r\n'}))]:
            with self.assertRaises(ValueError):header_paths(schema)
