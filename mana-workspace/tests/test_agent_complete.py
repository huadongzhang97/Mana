import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
from mana.agent.extended_tools import AgentTools
from mana.agent.extensions_config import extensions_config
from mana.agent.artifacts import reserve,register,metadata
from mana.agent.public_web import address
from mana.agent.search import BingResults
from test_agent_product import call,FakeManager
from mana.agent.service import AgentService

class CompleteToolsTests(unittest.TestCase):
    def test_attachment_receipt_is_usable_and_does_not_shadow_workspace(self):
        from mana.agent.state import tool_message
        target=reserve(self.out,'report.txt')
        target.write_text('made here',encoding='utf8')
        row=self.tools._publish(target,'report.txt')['artifact']
        call=dict(id='c1',function=dict(name='create_document'))
        result=dict(ok=True,artifact=row)
        view=json.loads(tool_message(call,result)['content'])
        self.assertEqual(view['artifact']['path'],'@artifact/'+target.name)
        self.assertIn('name',result['artifact'])
        self.assertEqual(self.tools.preview_file(target.name)['artifact'],row)
        self.assertEqual(len(self.tools.artifacts),1)
        (self.work/target.name).write_text('workspace',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'Ambiguous'):
            self.tools.export_file(target.name)
        self.assertEqual(self.tools.read_artifact('@artifact/'+target.name)['content'],'made here')
        self.assertEqual(self.tools.read_artifact('./'+target.name)['content'],'workspace')

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.work=self.root/'work';self.work.mkdir();self.out=self.root/'out';self.out.mkdir()
        self.config=dict(workspace=str(self.work),permission_mode='ask',allow_exec=True,
            extensions=dict(search=True,browser=dict(origins=[],allow_public=True),images=True))
        self.tools=AgentTools(self.config,self.out);self.addCleanup(self.tools.close)

    def test_complete_tools_have_executors_and_disabled_permissions_are_honored(self):
        names={t['function']['name'] for t in self.tools.definitions}
        for name in names-{'ask_user'}:self.assertTrue(callable(getattr(self.tools,name,None)),name)
        self.assertTrue({'create_document','edit_document','generate_image','terminal_start','browser_download','browser_upload','web_search'}<=names)
        readonly=AgentTools(dict(self.config,permission_mode='read-only'),self.out)
        self.addCleanup(readonly.close)
        ro={t['function']['name'] for t in readonly.definitions}
        self.assertFalse({'terminal_start','terminal_write','browser_upload','create_file'}&ro)
        self.assertTrue({'generate_image','create_document','edit_document'}<=ro)

    def test_terminal_and_upload_denial_never_starts_process(self):
        for name,args in [('terminal_start',dict(argv=['python'])),('terminal_write',dict(terminal_id='x',text='command')),
                          ('browser_upload',dict(ref='ref',path='secret.txt'))]:
            with self.subTest(tool=name),patch.object(self.tools,name) as operation:
                response=self.tools.execute(call(name,**args))
                self.assertFalse(response['ok']);operation.assert_not_called()

    def test_artifact_publishing_reading_and_cross_session_refusal(self):
        target=reserve(self.out,'report.txt');target.write_text('evidence')
        row=register(self.out,target,'report.txt');self.assertEqual(metadata(self.out,row['name']),row)
        self.assertEqual(self.tools.read_artifact('@artifact/'+row['name'])['content'],'evidence')
        prior=self.root/('a'*32);prior.mkdir();target2=reserve(prior,'past.txt');target2.write_text('past')
        register(prior,target2,'past.txt');self.tools.artifact_roots=[prior]
        self.assertEqual(self.tools.read_artifact('@artifact/'+prior.name+'/'+target2.name)['content'],'past')
        for ref in ['@artifact/../report.txt','@artifact/'+'b'*32+'/'+target2.name,'@artifact/file-'+'c'*32+'.txt']:
            with self.subTest(ref=ref),self.assertRaises(ValueError):self.tools.artifact_path(ref)

    def test_unregistered_files_and_paths_cannot_be_served(self):
        for name in ('../../x.txt','secret.exe','x.txt:stream','.'):
            with self.assertRaises(ValueError):reserve(self.out,name)
        with self.assertRaises(ValueError):metadata(self.out,'file-'+'a'*32+'.txt')

    def test_authoring_asset_paths_must_be_in_workspace(self):
        for spec in [dict(blocks=[dict(type='image',path='../secret.png')]),dict(slides=[dict(image='../secret.png')])]:
            with self.assertRaises(ValueError):self.tools._resolve_assets(spec)

    def test_public_web_rejects_private_addresses_and_url_credentials(self):
        for url in ('file:///secret','http://user:pass@example.com','http://example.com:1234'):
            with self.assertRaises(ValueError):address(url)
        with patch('mana.agent.public_web.socket.getaddrinfo',return_value=[(2,1,6,'',('127.0.0.1',443))]):
            with self.assertRaises(ValueError):address('https://public.example')

    def test_configuration_rejects_secrets_and_unknown_fields(self):
        for config in [dict(images=dict(provider='images-api',url='https://example.com',model='x',api_key='secret')),
                       dict(search=dict(provider='unknown')),dict(browser=dict(origins=[],allow_public='yes')),
                       dict(images=dict(steps=999))]:
            with self.subTest(config=config),self.assertRaises(ValueError):extensions_config(config)

    def test_search_parser_returns_real_links_and_titles(self):
        p=BingResults();p.feed('<ol><li class="b_algo"><h2><a href="https://example.com">Title</a></h2><p>Snippet</p></li></ol>')
        self.assertEqual(p.rows,[dict(title='Title',url='https://example.com',snippet='Snippet')])

    def test_settings_persist_and_cannot_change_during_task(self):
        manager=FakeManager(self.root/'manager',[])
        service=AgentService(manager,self.root/'service',[self.work]);self.addCleanup(service.close)
        info=service.configure_extensions(dict(search=True,images=True,browser=dict(origins=[],allow_public=True)))
        self.assertEqual(info['extensions']['images']['provider'],'diffusers')
        self.assertEqual(json.loads((self.root/'service/extensions.json').read_text())['search']['provider'],'bing')
        service.active='test'
        with self.assertRaises(ValueError):service.configure_extensions({})
        service.active=None

    def test_image_and_terminal_argument_limits(self):
        for args in [dict(prompt='x',width=1),dict(prompt='x',height=9000),dict(prompt='x',strength=0)]:
            with self.assertRaises(ValueError):self.tools.generate_image(**args)
        with self.assertRaises(ValueError):self.tools.terminal_start([])

    def test_svg_binary_input_is_mapped_to_existing_preview(self):
        name='svg-'+'c'*32
        folder=self.out/'artifacts';folder.mkdir()
        (folder/(name+'.svg')).write_text('<svg/>');(folder/(name+'.png')).write_bytes(b'png')
        self.assertEqual(self.tools._image_path('@artifact/'+name+'.svg').suffix,'.png')
