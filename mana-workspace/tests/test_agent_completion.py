import unittest
from unittest.mock import patch

from mana.agent.completion import Completion
from mana.agent.desktop_tools import DesktopTools
from mana.agent.protocol import function
from mana.agent.tool_catalog import ToolCatalog


class CompletionTests(unittest.TestCase):
    def test_lost_requested_field_value_survives_save_until_matching_field_readback(self):
        task='Set the font to "Serif" in the selected window.'
        check=Completion(task)
        lost=dict(state='value_not_retained_on_focus',control='picker',label='Typeface',value='Serif')
        check.record('desktop_click',{},dict(ok=True,after=dict(window='w'),field_entry=lost))
        check=Completion(task,check.checkpoint())
        check.record('desktop_press',{'key':'Ctrl+S'},dict(ok=True,after=dict(window='w')))
        self.assertTrue(any(k.startswith('field_value:') for k in check.unresolved))
        def observed(window,value):
            check.record('desktop_observe',{'window':window},dict(ok=True,observation='frame',window=window,
                         controls=[dict(control='picker',value=value)]))
        observed('other','Serif')
        observed('w','Sans')
        self.assertTrue(any(k.startswith('field_value:') for k in check.unresolved))
        observed('w','Serif')
        self.assertFalse(any(k.startswith('field_value:') for k in check.unresolved))

    def test_unique_listed_title_rebinds_a_failed_focus_before_later_confirmation(self):
        check=Completion('Open the selected window')
        check.record('desktop_focus',{'window':'Documents'},dict(ok=False))
        rows=[dict(window='w',title='Documents'),dict(window='other',title='Documents')]
        check.record('desktop_windows',{},dict(ok=True,windows=rows))
        self.assertIn('desktop_focus:Documents',check.unresolved)
        check.record('desktop_windows',{},dict(ok=True,windows=rows[:1]))
        self.assertIn('desktop_focus:w',check.unresolved)
        check.record('desktop_observe',{'window':'w'},dict(ok=True,window='w',observation='fresh',focused=True))
        self.assertFalse(check.unresolved)
    def test_stalled_gesture_can_recover_by_an_alternative_in_the_same_window(self):
        check=Completion('Open the options')
        check.record('desktop_scroll',{},dict(ok=False,skipped=True,desktop_stalled=True,target_window_id='target'))
        def click(window,changed):
            check.record('desktop_click',{},dict(ok=True,changed_fields=changed,
                after=dict(observation='frame',window=window,focused=True)))
        click('other',['title'])
        click('target',['pixels'])
        self.assertTrue(check.remaining([])[1])
        click('target',['controls','text'])
        self.assertFalse(check.remaining([])[1])
    def test_setting_receipt_distinguishes_actual_value_from_a_query_or_draft(self):
        task = 'Please set the connection timeout to 2 seconds.'
        check = Completion(task)
        def view(role,label,value):
            return dict(ok=True, observation='frame',window='w',controls=[dict(role=role,label=label,value=value)])
        search = view('Edit','Search settings','timeout 2 seconds')
        check.record('desktop_type',{'text':'timeout 2 seconds'},dict(ok=True,after=search))
        check.record('desktop_observe',{'window':'w'},search)
        check.record('desktop_observe',{'window':'w'},view('Edit','Connection Timeout (ms)','2'))
        self.assertTrue(check.remaining([])[1])
        check.record('desktop_observe',{'window':'w'},view('Spinner','Connection timeout (ms)','2000'))
        self.assertFalse(Completion(task,check.checkpoint()).remaining([])[1])
        check.record('desktop_type',{'text':'2001'},dict(ok=True,after=view('Edit','Timeout','2000')))
        self.assertTrue(check.remaining([])[1])
        check.record('desktop_observe',{'window':'w'},view('Text','Connection timeout: 2 seconds',''))
        self.assertFalse(check.remaining([])[1])

    def test_settings_file_readback_is_scoped_to_the_edited_file(self):
        check=Completion('Change the refresh interval to 250 milliseconds.')
        check.record('desktop_click',{},dict(ok=True))
        read=dict(ok=True,path='preferences.toml',content='refresh_interval = 250')
        check.record('read_file',{},read)
        self.assertTrue(check.remaining([])[1])
        check.record('replace_text',{'path':'preferences.toml'},dict(ok=True))
        check.record('read_file',{},read)
        self.assertFalse(check.remaining([])[1])
        self.assertIsNone(Completion('Please delay sending this message for 2 seconds.').duration_setting)
        self.assertIsNone(Completion('Explain the timeout of 2 seconds.').duration_setting)
    def test_focus_failure_resolves_only_on_confirmation_for_that_window(self):
        check=Completion('Inspect the field')
        def view(window,focused=True,related=()):
            return dict(window=window,observation='frame',focused=focused,related_windows=list(related))
        check.record('desktop_focus',{'window':'target'},dict(ok=False,after=view('target',False)))
        check=Completion(check.task,check.checkpoint())
        for observed in (view('other'),view('target',False),view('target',True,[dict(focused=True,window='child')])):
            check.record('desktop_observe',dict(window=observed['window']),dict(ok=True,**observed))
            self.assertIn('desktop_focus:target',check.unresolved)
        check.record('desktop_control',{},dict(ok=True,after=view('target')))
        self.assertNotIn('desktop_focus:target',check.unresolved)
        self.assertIn('desktop_navigation',check.actions)

    def test_announced_save_needs_a_save_receipt(self):
        check = Completion('Rename the worksheet in this window.')
        check.record('desktop_click', {}, {'ok': True})
        unfinished = 'The tab shows the new name. Now I should save the document. Let me use Ctrl+S to save the file.'
        self.assertTrue(check.remaining([],answer=unfinished)[1])
        self.assertFalse(check.remaining([],answer='The change was saved. You can use Ctrl+S for future edits.')[1])
        check.record('desktop_press', {'key':'Ctrl+S'}, {'ok':True, 'after':{'observation':'v2'}})
        self.assertFalse(check.remaining([],answer=unfinished)[1])

    def test_applying_document_edits_requires_the_requested_save(self):
        suffix = '\n\nDesktop workspace. Save document edits in this folder.'
        for task in ('Rename sheet1 to "Archive".','Change the font throughout the text.'):
            check = Completion(task + suffix)
            self.assertIn('desktop_save',check.expected)
        for task in ('Enable the privacy setting.','Read a paragraph from the desktop window.'):
            self.assertNotIn('desktop_save',Completion(task + suffix).expected)

    def test_desktop_change_admitted_unfinished_after_navigation(self):
        case = Completion('Can you enable a feature in the application?')
        case.record('desktop_scroll', {}, dict(ok=True))
        reply = ('I have navigated to the settings, but I have not yet located or enabled the feature. '
                 'Would you like me to continue scrolling down to locate and enable the feature?')
        status, checks = case.remaining([], answer=reply)
        self.assertEqual(status, 'incomplete')
        self.assertTrue(checks)
        self.assertFalse(case.remaining([], answer='The setting is now enabled. Would you like me to continue with another task?')[1])
        self.assertFalse(case.remaining([], answer="The setting is enabled. I haven't yet looked at other features. Would you like me to continue?")[1])
        self.assertFalse(case.remaining([], answer='I initially had difficulty finding it. It is now enabled.')[1])
        read = Completion('Read the message in the window.')
        read.actions.update(('desktop_navigation','desktop_observe'))
        self.assertFalse(read.remaining([], answer=reply)[1])
        zh = Completion('帮我开启应用里的一个开关')
        zh.record('desktop_focus', {}, dict(ok=True))
        self.assertTrue(zh.remaining([],answer='我还没打开这个开关，需要我继续操作吗？')[1])
    def test_only_current_readable_evidence_satisfies_desktop_read(self):
        for title in ('Client', 'Workshop'):
            check = Completion('Read the desktop window ' + title)
            good = dict(ok=True, window='w', observation='fresh', controls=[dict(label='Value',value='482')])
            check.record('desktop_observe', {'window':'w'}, good)
            self.assertFalse(check.remaining([])[1])
            for update in (dict(text_found=False), dict(window='other'), dict(minimized=True),
                           dict(controls=[]), dict(related_windows=[dict(window='child',focused=True)])):
                check.record('desktop_observe', {'window':'w'}, dict(good, **update))
                self.assertTrue(check.remaining([])[1], update)
            check.record('desktop_observe', {'window':'w'}, good)
            check.record('desktop_focus', {'window':'other'}, dict(ok=True))
            self.assertTrue(check.remaining([])[1])

    def test_unstarted_windows_script_recovered_only_by_same_successful_invocation(self):
        check=Completion('Build the database.')
        attempt=dict(argv=['python3','build.py','--batch'],cwd='project')
        with patch('mana.agent.completion.windows_python_stub',return_value=True):
            check.record('exec_command',attempt,dict(ok=True,status='completed',exit_code=9009,output_bytes=0),'first')
        check=Completion(check.task,check.checkpoint())
        ok=dict(ok=True,status='completed',exit_code=0)
        for args in (dict(argv=['python','build.py'],cwd='project'),dict(argv=['python','build.py','--batch'],cwd='.')):
            check.record('exec_command',args,ok)
            self.assertTrue(check.remaining([])[1])
        check.record('exec_command',dict(argv=['python','build.py','--batch'],cwd='project'),ok)
        self.assertFalse(check.remaining([])[1])
        check.record('exec_command',attempt,dict(ok=True,status='completed',exit_code=1,output_bytes=9),'real')
        check.record('exec_command',dict(argv=['python','build.py','--batch'],cwd='project'),ok)
        self.assertTrue(check.remaining([])[1])
    def test_raw_desktop_worker_reply_identifies_the_clicked_control(self):
        tools = DesktopTools()
        tools._check=lambda: None
        tools._desktop_state=dict(observation='v1',options={'window':'w'},signature={'title':'Editor'},
                                  controls=[dict(label='Save',role='Button',x=10,y=20,width=60,height=25)])
        tools._desktop_request=lambda *args,**kwargs: {'action':'click'}
        tools.desktop_observe=lambda **kwargs: dict(observation='v2',related_windows=[])
        receipt=tools.desktop_click('v1',15,23)
        self.assertEqual(receipt['target_control'],{'label':'Save','role':'Button'})
        self.assertNotIn('target_control',tools.desktop_click('v1',100,23))
        tools._desktop_request=lambda *args,**kwargs: {'ok':False,'error':'target unavailable'}
        self.assertNotIn('target_control',tools.desktop_click('v1',15,23))

    def test_directory_exists_and_equivalent_literal_copy_can_recover(self):
        check = Completion('Copy the image files into pictures.')
        fail=dict(ok=True,status='completed',exit_code=1)
        ok=dict(fail,exit_code=0)
        check.record('exec_command',dict(argv=['mkdir','pictures']),dict(fail))
        check.record('list_files',dict(path='elsewhere'),dict(ok=True,entries=[]))
        self.assertTrue(check.remaining([])[1])
        check.record('list_files',dict(path='pictures'),dict(ok=True,entries=[dict(kind='directory')]))
        self.assertFalse(check.remaining([])[1])
        def copy(cmd,receipt):
            check.record('exec_command',dict(argv=['cmd','/c',cmd]),dict(receipt))
        copy('copy "a/b.jpg" pictures/',fail)
        for cmd in ('copy a/b.jpg elsewhere/', 'copy a/*.jpg pictures/', 'echo copy a/b.jpg pictures/'):
            copy(cmd,ok)
            self.assertTrue(check.remaining([])[1])
        copy('copy a/b.jpg pictures/',ok)
        self.assertFalse(check.remaining([])[1])

    def test_desktop_save_needs_delivery_and_current_window(self):
        check = Completion('In the editor window, save the document.')
        after = dict(observation='w1',related_windows=[])
        ok = dict(ok=True,after=after)
        check.record('desktop_type',{},ok)
        self.assertTrue(check.remaining([])[1])
        save = dict(ok,target_control=dict(label='Save'))
        check.record('desktop_control',dict(action='set_value'),save)
        self.assertTrue(check.remaining([])[1])
        check.record('desktop_click',{},dict(save,after=dict(after,related_windows=[dict(focused=True)])))
        self.assertTrue(check.remaining([])[1])
        check.record('desktop_control',dict(action='invoke'),save)
        self.assertFalse(check.remaining([])[1])
        check.record('desktop_type',{},ok)
        self.assertTrue(check.remaining([])[1])
    def test_complete_listing_recovers_exploration_but_keeps_other_failures(self):
        check = Completion('List the files in Pictures and write a manifest.')
        find = dict(argv=['find', '/root/Pictures', '-name', '*.png', '-type', 'f'])
        check.record('exec_command', find, dict(ok=False,error='User denied this operation.'))
        other = dict(argv=['python','-m','pytest'])
        failure = dict(ok=True, status='completed', exit_code=1)
        check.record('exec_command', other, dict(failure))
        listing = dict(ok=True,entries=[dict(kind='file', path='Pictures/a.png')])
        check = Completion(check.task,check.checkpoint())
        check.record('list_files',dict(path='Other'),listing)
        self.assertEqual(len(check.unresolved),2)
        for incomplete in (dict(listing,truncated=True),dict(listing,entries=[dict(kind='directory')])):
            check.record('list_files',dict(path='Pictures'),incomplete)
            self.assertEqual(len(check.unresolved),2)
        check.record('list_files',dict(path='Pictures'),listing)
        self.assertEqual(list(check.unresolved.values()),['python -m pytest'])
        check.record('exec_command',find,dict(ok=False,error='User denied this operation.'))
        self.assertEqual(len(check.unresolved),1)

    def test_shell_writes_and_explicit_paths_need_their_own_evidence(self):
        for task,argv in [('Inspect /root/Pictures', ['find','/root/Pictures','-type','f']),
                          ('Inspect Pictures', ['find','Pictures','-type','f','-delete']),
                          ('Run ls -la', ['ls','-la'])]:
            check = Completion(task)
            check.record('exec_command',dict(argv=argv),dict(ok=False))
            for path in ('.','Pictures'):
                check.record('list_files',dict(path=path),dict(ok=True,entries=[]))
            self.assertTrue(check.remaining([])[1])

    def test_live_mcp_request_needs_the_matching_receipt(self):
        from mana.agent.mcp_routing import matching_tools
        spec = dict(allowed_tools=['set_device_volume','get_device_volume','get_calendar'],
                    read_only_tools=['get_device_volume','get_calendar'])
        servers = {'device':spec}
        task = 'Set volume to 50'
        live = matching_tools(task,servers,False)
        self.assertEqual(live,(('device','set_device_volume'),))
        self.assertFalse(matching_tools(task,servers,True))
        self.assertFalse(matching_tools('How do I set volume?',servers,False))
        self.assertFalse(matching_tools('Create a short report about device volume.',servers,False))
        self.assertFalse(matching_tools('What is volume?',servers,False))
        self.assertEqual(matching_tools('Can you set volume to 10?',servers,False), live)
        check=Completion(task,mcp_matches=live)
        check.record('mcp_list_tools',dict(server='device'),dict(ok=True))
        check.record('mcp_call',dict(server='device',tool='get_device_volume'),dict(ok=True))
        self.assertTrue(check.remaining([])[1])
        args=dict(server='device',tool='set_device_volume')
        check.record('mcp_call',args,dict(ok=False,error='User denied this operation.'))
        self.assertTrue(check.service_blocked)
        self.assertTrue(check.remaining([])[1])
        check.record('mcp_call',args,dict(ok=True,isError=False))
        check=Completion(task,check.checkpoint(),mcp_matches=live)
        self.assertFalse(check.remaining([])[1])
        self.assertTrue(Completion('Set volume to 20',check.checkpoint(),mcp_matches=live).remaining([])[1])

    def test_configured_mcp_is_discoverable_in_a_large_catalog(self):
        from mana.agent.extension_tools import definitions
        spec = dict(allowed_tools=['lookup_invoice','post_invoice'],read_only_tools=['lookup_invoice'])
        defs = definitions(dict(mcp_servers={'ledger':spec},documents=False,browser=False),True)
        catalog=ToolCatalog(defs + [function('tool_%d'%i,'',{},[]) for i in range(40)])
        visible={row['function']['name']:row['function']['description'] for row in catalog.visible([])}
        self.assertIn('mcp_call',visible)
        self.assertIn('lookup_invoice',visible['mcp_list_tools'])
        self.assertNotIn('post_invoice',visible['mcp_list_tools'])

    def test_corrected_ad_hoc_command_preserves_other_checks_and_user_permissions(self):
        check = Completion('Build the database and run the tests.')
        failed = dict(ok=True, status='completed', exit_code=1)
        success = dict(failed, exit_code=0)
        first = dict(argv=['python','-c','original'])
        receipt = dict(failed)
        check.record('exec_command', first, receipt, 'first')
        self.assertEqual(receipt['retry_of'], 'first')
        check.record('exec_command', dict(argv=['python','-m','pytest']), dict(failed), 'test')
        corrected = dict(argv=['python','-c','corrected'], retry_of='first')
        restored = Completion(check.task, check.checkpoint())
        self.assertIsNone(restored.correction_error('exec_command', corrected))
        for wrong in (dict(cwd='elsewhere'), dict(argv=['echo','ok']), dict(retry_of='test')):
            self.assertTrue(restored.correction_error('exec_command', dict(corrected, **wrong)))
        restored.record('exec_command', corrected, dict(ok=False,error='denied'), 'denied')
        self.assertIsNone(restored.correction_error('exec_command',corrected))
        restored.record('exec_command', corrected, success, 'fixed')
        self.assertTrue(restored.correction_error('exec_command',corrected))
        self.assertTrue(restored.remaining([])[1])
        restored.record('exec_command', dict(argv=['python','-m','pytest']), success, 'verified')
        self.assertFalse(restored.remaining([])[1])

    def test_test_names_in_output_arguments_do_not_verify_execution(self):
        passed = dict(ok=True, status='completed', exit_code=0)
        for argv in (['echo', 'pytest passed'], ['cat', 'test_parser.py'],
                     ['python', '-c', 'print("unittest ok")']):
            with self.subTest(argv=argv):
                check = Completion('Run the tests.')
                check.record('exec_command', dict(argv=argv), passed)
                self.assertTrue(check.remaining([])[1])
                check.record('terminal_start', dict(argv=argv), dict(passed, terminal_id='t', running=False))
                self.assertTrue(check.remaining([])[1])
                check.record('exec_command', dict(argv=['python', '-m', 'unittest', 'discover']), passed)
                self.assertFalse(check.remaining([])[1])

    def test_terminal_test_requires_a_real_exit_after_the_last_edit(self):
        check = Completion('Run the tests.')
        running = {'ok': True, 'terminal_id': 'test-1', 'running': True, 'exit_code': None}
        check.record('terminal_start', {'argv': ['python','-m','pytest']}, running)
        self.assertEqual(check.remaining([])[0], 'verification_failed')
        self.assertTrue(check.remaining([])[1])
        check.record('terminal_read', {'terminal_id': 'test-1'}, {**running,'running':False,'exit_code':1})
        self.assertTrue(check.remaining([])[1])
        check.record('terminal_start', {'argv': ['python','-m','pytest']}, {**running,'terminal_id':'test-2'})
        check.record('terminal_read', {'terminal_id': 'test-2'}, {**running,'terminal_id':'test-2','running':False,'exit_code':0})
        self.assertFalse(check.remaining([])[1])

    def test_default_tools_match_the_task_without_full_discovery(self):
        names = ['create_file','desktop_windows', 'desktop_observe', 'desktop_control', 'browser_click', 'browser_fill',
                 'browser_download', 'browser_navigate', 'browser_snapshot']
        definitions = [function(name, '', {}, []) for name in names + ['extra_%d' % i for i in range(40)]]

        def selected(task):
            return {d['function']['name'] for d in ToolCatalog(definitions, task=task).visible([])}

        self.assertTrue({'desktop_control', 'desktop_observe', 'search_tools'} <= selected('Update a native window'))
        self.assertTrue({'browser_click', 'browser_fill', 'browser_download'} <= selected('填写网页表单'))
        self.assertNotIn('browser_fill', selected('Fix the Python code'))
        self.assertNotIn('extra_0', selected('Open the browser'))
        self.assertIn('create_file', selected('Check desktop windows. Save report.txt in the workspace.'))
        self.assertIn('create_file', selected('核对桌面窗口，在工作区保存 report.csv。'))
        self.assertNotIn('create_file', selected('Read the desktop window.'))

    def test_desktop_observation_must_be_current_and_read_after_action(self):
        tools = DesktopTools()
        tools._desktop_windows = {'w1'}
        tools._desktop_observation = 'o2'
        with self.assertRaisesRegex(ValueError, 'window ID'):
            tools.validate_desktop_target('desktop_observe', {'window': 'a window title'})
        with self.assertRaisesRegex(ValueError, 'fresh desktop_observe'):
            tools.validate_desktop_target('desktop_click', {'observation': 'o1'})
        check = Completion('Update the desktop window. Click Save and read the new confirmation code.')
        check.record('desktop_observe', {}, {'ok': True})
        check.record('desktop_click', {}, {'ok': True})
        self.assertTrue(check.remaining([])[1])
        check.record('desktop_observe', {}, {'ok': True})
        self.assertTrue(check.remaining([], answer='Saved with code QA-1234')[1])
        check.record('desktop_observe', {}, {'ok':True,'observation':'o3','visible_text':{'text':'Saved: QA-1234'}})
        self.assertTrue(check.remaining([], answer='QA-4321')[1])
        self.assertFalse(check.remaining([], answer='QA-1234')[1])

    def test_fill_or_ordinary_click_without_submission_is_incomplete(self):
        check = Completion('Fill the browser form, submit it once, and report the receipt.')
        check.record('browser_fill', {}, {'ok': True})
        check.record('browser_click', {}, {'ok': True, 'form_submission': False})
        self.assertEqual(check.remaining([])[0], 'incomplete')
        self.assertTrue(check.remaining([])[1])
        check.record('browser_snapshot', {}, {'ok': True, 'form_submission': True})
        self.assertFalse(check.remaining([])[1])

    def test_a_failed_download_is_not_an_attachment(self):
        check = Completion('Download the report in the browser.')
        check.record('browser_click', {}, {'ok': True, 'downloads': [{'error': 'blocked'}]})
        self.assertTrue(check.remaining([])[1])
        check.record('browser_download', {}, {'ok': True, 'artifact': {'name': 'report.csv'}})
        self.assertFalse(check.remaining([])[1])

    def test_a_failed_test_or_later_edit_prevents_completion(self):
        check = Completion('Fix the Python file and run verify_checkout.')
        command = {'name': 'verify_checkout'}
        passed = {'ok': True, 'status': 'completed', 'exit_code': 0}
        check.record('replace_text', {'path': 'test_example.py'}, {'ok': True})
        check.record('run_command', command, {**passed, 'exit_code': 1})
        check.record('run_command', {'name': 'list_files'}, passed)
        restored = Completion('Fix the Python file and run verify_checkout.', check.checkpoint())
        self.assertEqual(restored.remaining([])[0], 'verification_failed')
        restored.record('run_command', command, passed)
        self.assertFalse(restored.remaining([])[1])
        restored.record('replace_text', {'path': 'test_example.py'}, {'ok': True})
        self.assertEqual(restored.remaining([])[0], 'verification_failed')
        self.assertTrue(restored.remaining([])[1])
