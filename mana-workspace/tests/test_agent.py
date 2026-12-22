"""Behavioral tests for real tools, multi-turn control and owned subprocess cancellation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
from mana.agent.protocol import parse_calls, tool_definitions
from mana.agent.tools import WorkspaceTools
from mana.agent.runtime import run_task
from mana.agent.cli import add_commands, prepare
from mana.agent.processes import ProcessTree
from mana.serving.engines import ChatEngine


def call(name, **arguments):
    return '<tool_call>'+json.dumps(dict(name=name, arguments=arguments))+'</tool_call>'


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/'work'
        self.root.mkdir()
        self.out = Path(self.tmp.name)/'run'
        self.out.mkdir()
        self.tools = WorkspaceTools(self.root, self.out)
        (self.root/'x.py').write_text('def value():\n    return 1\n', encoding='utf-8')

    def test_xml_preserves_source_indentation(self):
        text = '<tool_call>\n<function=replace_text>\n<parameter=path>\nx.py\n</parameter>\n<parameter=old_text>\n    return 1\n</parameter>\n<parameter=new_text>\n    return 2\n</parameter>\n</function>\n</tool_call>'
        _, calls = parse_calls(text, tool_definitions())
        self.assertEqual(calls[0]['function']['arguments']['old_text'], '    return 1')

    def test_json_and_multiple_calls(self):
        _, calls = parse_calls(call('list_files')+'\n'+call('read_file',path='x.py'), tool_definitions())
        self.assertEqual(len(calls), 2)

    def test_qwen_desktop_xml_accepts_boolean_case_variants(self):
        from mana.agent.desktop_tools import definitions
        xml = ('<tool_call><function=desktop_observe><parameter=window>win-1</parameter>'
               '<parameter=read_text>True</parameter><parameter=controls>False</parameter>'
               '</function></tool_call>')
        _, calls = parse_calls(xml, definitions(False))
        self.assertEqual(calls[0]['function']['arguments'],
                         dict(window='win-1', read_text=True, controls=False))
        with self.assertRaises(ValueError):
            parse_calls(xml.replace('True', '"True"'), definitions(False))

    def test_no_partial_execution_for_invalid_calls(self):
        for text in [call('list_files')+'<tool_call>', call('list_files')+'after',
                     call('list_files')+call('unknown'), call('read_file',path='x.py',extra=2),
                     call('read_file',path='x.py',max_lines=True),
                     '<tool_call>{"name":"list_files","name":"read_file","arguments":{}}</tool_call>',
                     '<tool_call><function=list_files><parameter=path>.</parameter><parameter=path>.</parameter></function></tool_call>']:
            with self.subTest(text=text), self.assertRaises((ValueError, TypeError)):
                parse_calls(text, tool_definitions())

    def test_plain_final_answer(self):
        self.assertEqual(parse_calls('Finished.', tool_definitions()), ('Finished.', []))

    def test_path_escape_and_protected_files(self):
        for path in ['../secret', str(self.out), 'x.py:stream', '.git/config', '.env', '.aws/credentials']:
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.tools.path(path)
        protected = WorkspaceTools(self.root, self.out, protected=[self.root/'x.py'])
        with self.assertRaises(ValueError): protected.read_file('x.py')

    def test_links_refused(self):
        outside = Path(self.tmp.name)/'outside'
        outside.mkdir()
        junction = self.root/'linked'
        if os.name=='nt':
            # Native junction creation does not require symlink developer-mode privileges.
            proc = subprocess.run(['cmd','/c','mklink','/J',str(junction),str(outside)], capture_output=True)
            if proc.returncode: self.skipTest('junction creation unavailable')
        else:
            junction.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError): self.tools.path('linked/x')
        # Remove the link itself, never recursively traverse it.
        if os.name=='nt': os.rmdir(junction)
        else: junction.unlink()

    def test_hardlinks_refused(self):
        os.link(self.root/'x.py', self.root/'other.py')
        with self.assertRaises(ValueError): self.tools.read_file('other.py')

    def test_edit_requires_read_and_rejects_stale_data(self):
        with self.assertRaises(ValueError): self.tools.replace_text('x.py','return 1','return 2')
        self.tools.read_file('x.py')
        (self.root/'x.py').write_text('return 3', encoding='utf-8')
        with self.assertRaises(ValueError): self.tools.replace_text('x.py','return 3','return 2')

    def test_edit_backups_and_crlf(self):
        (self.root/'x.py').write_bytes(b'def value():\r\n    return 1\r\n')
        self.tools.read_file('x.py')
        self.tools.replace_text('x.py','    return 1','    return 2')
        self.assertEqual((self.root/'x.py').read_bytes(), b'def value():\r\n    return 2\r\n')
        change = self.tools.changes[0]
        self.assertIn(b'return 1', (Path(change['backup'])/'before').read_bytes())
        self.assertEqual(change['status'], 'applied')

    def test_create_no_overwrite_and_read_only(self):
        self.tools.create_file('sub/new.txt','hello')
        with self.assertRaises(ValueError): self.tools.create_file('sub/new.txt','different')
        tools = WorkspaceTools(self.root,self.out,read_only=True)
        with self.assertRaises(ValueError): tools.create_file('no.txt','no')
        self.assertNotIn('replace_text', [t['function']['name'] for t in tool_definitions(True)])

    def test_search_and_bounded_output(self):
        result = self.tools.search_files('return')
        self.assertEqual(result['matches'][0]['line'], 2)
        (self.root/'large.txt').write_text('z'*20000, encoding='utf-8')
        result = self.tools.read_file('large.txt')
        self.assertTrue(result['truncated'])
        self.assertLessEqual(len(result['content']),16000)

    def test_named_commands_exit_and_output_limit(self):
        commands = {'ok':dict(argv=[sys.executable,'-c',"print('z'*20000)"]),
                    'bad':dict(argv=[sys.executable,'-c','raise SystemExit(7)'])}
        tools = WorkspaceTools(self.root,self.out,commands)
        result = tools.run_command('ok')
        self.assertEqual(result['exit_code'],0)
        self.assertTrue(result['truncated'])
        self.assertEqual(tools.run_command('bad')['exit_code'],7)
        with self.assertRaises(ValueError): tools.run_command('unregistered')

    def test_command_timeout_kills_child_tree(self):
        marker = self.root/'late.txt'
        grandchild = "import time;from pathlib import Path;time.sleep(2);Path('late.txt').write_text('bad')"
        code = 'import subprocess,sys,time;subprocess.Popen([sys.executable,"-c",'+repr(grandchild)+']);time.sleep(20)'
        tools = WorkspaceTools(self.root,self.out,{'slow':dict(argv=[sys.executable,'-c',code],timeout_seconds=.4)})
        result = tools.run_command('slow')
        self.assertEqual(result['status'],'timeout')
        time.sleep(2.1)
        self.assertFalse(marker.exists())

    def run_scripted(self, responses, **options):
        engine = Mock(spec=["generate_tools"])
        engine.generate_tools.side_effect = [dict(text=s, output_tokens=10, prompt_tokens=100,
            output_includes_eos=True, finish_reason='eos') for s in responses]
        config = dict(task='Fix value', max_steps=6, max_tokens=100, verify=None, **options)
        return run_task(engine, config, self.tools, self.out), engine

    def test_real_file_edit_in_multi_turn_loop(self):
        result, engine = self.run_scripted([call('read_file',path='x.py'),
            call('replace_text',path='x.py',old_text='return 1',new_text='return 2'), 'Changed value to 2.'])
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['tool_calls'],2)
        self.assertIn('return 2',(self.root/'x.py').read_text())
        self.assertTrue((self.out/'turn-003.json').exists())
        messages = json.loads((self.out/'messages.json').read_text())
        self.assertEqual(messages[3]['role'],'tool')

    def test_invalid_turn_retry_executes_nothing(self):
        result,_ = self.run_scripted([call('create_file',path='bad',content='bad')+'<tool_call>', 'No changes.'])
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['tool_calls'],0)
        self.assertFalse((self.root/'bad').exists())

    def test_step_limit_is_incomplete(self):
        paths=[f'item-{i}.txt' for i in range(6)]
        for path in paths:
            (self.root/path).write_text(path,encoding='utf-8')
        result,_ = self.run_scripted([call('read_file',path=path) for path in paths])
        self.assertEqual(result['status'],'step_limit')

    def test_output_limit_does_not_execute_complete_looking_call(self):
        engine = Mock(spec=["generate_tools"])
        engine.generate_tools.return_value = dict(text=call('create_file',path='bad',content='bad'),
                                                 output_includes_eos=False)
        result = run_task(engine,dict(task='task',max_steps=1,max_tokens=20),self.tools,self.out)
        self.assertEqual(result['status'],'output_limit')
        self.assertFalse((self.root/'bad').exists())

    def test_context_limit_preserved(self):
        engine = Mock(spec=["generate_tools"])
        engine.generate_tools.side_effect=ValueError('prompt exceeds context')
        result = run_task(engine,dict(task='task',max_steps=1,max_tokens=20),self.tools,self.out)
        self.assertEqual(result['status'],'context_limit')

    def test_final_verification_overrides_model_success_claim(self):
        self.tools.commands={'tests':dict(argv=[sys.executable,'-c','raise SystemExit(1)'])}
        engine=Mock(spec=["generate_tools"])
        engine.generate_tools.return_value=dict(text='Everything passes.',output_includes_eos=True)
        result=run_task(engine,dict(task='task',max_steps=1,max_tokens=20,verify='tests'),self.tools,self.out)
        self.assertEqual(result['status'],'verification_failed')

    def test_engine_forwards_tools_and_prefix_cache(self):
        model=Mock();model.generate.return_value=dict(text='done')
        engine=ChatEngine(model,'qwen',dict(prefix_cache=True))
        engine.generate_tools([dict(role='user',content='hi')],100,tool_definitions())
        self.assertTrue(model.generate.call_args.kwargs['reuse_cache'])
        self.assertEqual(model.generate.call_args.kwargs['tools'],tool_definitions())

    def test_cli_preflight_rejects_bad_command(self):
        profile=self.root/'profile.json'
        profile.write_text(json.dumps(dict(schema_version=1, model=dict(family='qwen',format='native-pack',path=str(self.root)),
                                          commands={'bad':dict(argv='python tests.py')})))
        (self.root/'qwen.json').write_text('{}')
        p=argparse.ArgumentParser();add_commands(p.add_subparsers(dest='command'))
        args=p.parse_args(['run','--profile',str(profile),'--workspace',str(self.root),'--task','x'])
        with self.assertRaises(ValueError):prepare(args)

    def test_empty_optional_directory_means_workspace(self):
        self.assertTrue(self.tools.list_files('')['entries'])
        self.assertTrue(self.tools.search_files('return','')['matches'])

    @unittest.skipUnless(os.name == 'nt', 'Windows path semantics')
    def test_windows_aliases_refused(self):
        for path in ['NUL','CON.txt','file.','folder /x']:
            with self.subTest(path=path), self.assertRaises(ValueError): self.tools.path(path)

    def test_final_verification_passes(self):
        self.tools.commands={'tests':dict(argv=[sys.executable,'-c','print("ok")'])}
        engine=Mock(spec=["generate_tools"])
        engine.generate_tools.return_value=dict(text='Done.',output_includes_eos=True)
        result=run_task(engine,dict(task='task',max_steps=1,max_tokens=20,verify='tests'),self.tools,self.out)
        self.assertEqual(result['status'],'verified')

    def test_supervisor_deadline_stops_owned_process(self):
        from mana.agent.cli import run_command
        out=Path(self.tmp.name)/'supervised'
        config=dict(output=str(out),workspace=str(self.root),task='x',commands={},timeout=1)
        def substitute(module,payload,stdout,stderr):
            return ProcessTree('mana.agent.command_worker',dict(argv=[sys.executable,'-c',
                'import time;time.sleep(2);open("late.txt","w").write("bad")'],cwd=str(self.root)),stdout,stderr)
        with patch('mana.agent.cli.prepare',return_value=config), patch('mana.agent.cli.ProcessTree',side_effect=substitute):
            with patch('mana.evaluation.provenance.source_manifest',return_value={}):
                code=run_command(argparse.Namespace(plan=False))
        self.assertEqual(code,2)
        self.assertEqual(json.loads((out/'result.json').read_text())['status'],'timeout')
        self.assertTrue((out/'report.md').exists())
        time.sleep(1.2)
        self.assertFalse((self.root/'late.txt').exists())

    def test_template_receives_native_tool_definitions_and_history(self):
        from mana_engine.backends.deepseek41.runtime import render_prompt
        from types import SimpleNamespace
        index=SimpleNamespace(meta={'tokenizer.chat_template':
            '{{tools[0].function.name}} {{messages[1].role}} {{messages[1].content}}'})
        text=render_prompt(index,'',messages=[dict(role='assistant',content=''),
            dict(role='tool',content='result')],tools=tool_definitions())
        self.assertEqual(text,'list_files tool result')


if __name__=='__main__':unittest.main()
