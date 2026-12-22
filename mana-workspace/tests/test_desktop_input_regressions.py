import json
import sys
import unittest
from unittest.mock import Mock, patch

from mana.agent.desktop_keys import shortcut
from mana.agent.state import archive_desktop_views, compact_repeated_desktop_facts, tool_message


class DesktopInputRegressions(unittest.TestCase):
    def test_display_path_must_match_the_entire_file(self):
        from mana.agent.desktop_json import visible_document_path
        path=r'C:\profiles\mine\settings.json'
        self.assertTrue(visible_document_path(path,[r'settings.json C:\profiles\mine']))
        self.assertTrue(visible_document_path(path,[r'Editing c:\profiles\MINE\settings.json, document']))
        self.assertFalse(visible_document_path(path,[r'C:\profiles\other\settings.json',path+'.old']))
        self.assertFalse(visible_document_path(r'C:\profiles\other\..\mine\settings.json',[path]))
    def test_automatic_interval_must_belong_to_the_application_preference(self):
        from mana.agent.completion import Completion
        task = 'Set the automatic refresh delay to 1000 milliseconds.'
        check = Completion(task)
        def view(window, *controls):
            return dict(ok=True, observation='view-'+window, window=window, focused=True, controls=list(controls))
        def observe(window, *controls):
            check.record('desktop_observe', dict(window=window), view(window, *controls))
        def arguments(key, window):
            return dict(document='options.json', observation='view-'+window, assignments=json.dumps({key:1000}), save=True)
        mode = dict(role='ComboBox', label='updates.autoRefresh', value='scheduled')
        observe('two', mode)
        observe('one')
        wrong = arguments('editor.autoRefreshDelay','one')
        self.assertIn('graphical Settings', check.correction_error('desktop_insert_json',wrong))
        fragment = '"updates.autoRefresh": "scheduled",\n"updates.autoRefreshDelay": 1000'
        self.assertIn('desktop_insert_json', check.correction_error('desktop_type', {'text':fragment}))
        self.assertIsNone(check.correction_error('desktop_type', {'text':'Search Preferences'}))
        self.assertIsNone(Completion('Write a JSON example in a blank note.').correction_error('desktop_type', {'text':fragment}))
        def saved(key):
            check.record('desktop_insert_json',arguments(key,'one'),dict(ok=True,after=view('one'),
                         document_edit=dict(editor_readback=True,save_sent=True,unrelated_fields_preserved=True,
                                            document='options.json',assignments={key:1000})))
        saved('editor.autoRefreshDelay')
        self.assertFalse(check.duration_verified)
        observe('one', mode)
        self.assertTrue(check.correction_error('desktop_insert_json',wrong))
        check = Completion(task, check.checkpoint())
        observe('one')
        self.assertIsNone(check.correction_error('desktop_insert_json',arguments('updates.autoRefreshDelay','one')))
        saved('updates.autoRefreshDelay')
        self.assertTrue(check.duration_verified)

    def test_readonly_inspection_learns_native_names_without_claiming_a_write(self):
        from mana.agent.completion import Completion
        gate=Completion('Set the automatic refresh delay to 50 milliseconds.')
        view=dict(window='w',focused=True,observation='latest',controls=[
            dict(role='ComboBox',label='updates.refresh',value='off'),
            dict(role='Spinner',label='updates.refreshDelay',value='50',
                 group_label='Refresh delay in milliseconds. Only applies when "Updates: Refresh" is set to scheduled.')])
        receipt=dict(ok=False,inspected_preferences=True,after=view)
        gate.record('desktop_insert_json',dict(document='preferences.json',save=True),receipt)
        self.assertNotIn('desktop_input',gate.actions)
        self.assertEqual(receipt['setting_activation']['assignments'],{'updates.refresh':'scheduled','updates.refreshDelay':50})
        proposal=receipt['next_tool']['arguments']
        self.assertEqual((proposal['document'],proposal['observation']),('preferences.json','latest'))
        self.assertEqual(json.loads(proposal['assignments']),receipt['setting_activation']['assignments'])
        self.assertIsNone(gate.correction_error('desktop_insert_json',{'observation':'latest','assignments':'{"updates.refreshDelay":50}'}))
        self.assertTrue(gate.correction_error('desktop_insert_json',{'observation':'latest','assignments':'{"editor.refreshDelay":50}'}))

    def test_second_save_rechecks_interval_in_the_same_named_editor(self):
        from mana.agent.completion import Completion
        gate=Completion('Set the automatic refresh delay to 50 milliseconds.')
        gate.preference_names={'w':['updates.refresh']}
        name='preferences.json'
        first=dict(document=name,assignments={'updates.refreshDelay':50})
        self.assertTrue(gate._verify_saved_interval('w',first,{}))
        gate=Completion(gate.task,gate.checkpoint())
        second=dict(document=name,assignments={'updates.refresh':'scheduled'})
        field=dict(focused=True,label=name+', Modal Editor',selected_document=json.dumps({**first['assignments'],**second['assignments']}))
        self.assertTrue(gate._verify_saved_interval('w',second,dict(focused_control=field)))
        self.assertFalse(gate._verify_saved_interval('other',second,dict(focused_control=field)))
        for change in [dict(label='other.json'),dict(focused=False),dict(selected_document='{}'),
                       dict(selected_document='{"updates.refresh":"scheduled","updates.refreshDelay":25}'),
                       dict(selected_document='{"updates.refresh":"off","updates.refreshDelay":50}')]:
            self.assertFalse(gate._verify_saved_interval('w',second,dict(focused_control=dict(field,**change))))

    def test_a_stored_interval_and_an_engine_that_is_off_are_different(self):
        from mana.agent.desktop_tools import _disabled_timing_parent
        from mana.agent.completion import Completion
        seen = {'notices.refresh':'off', 'service.backup':'enabled'}
        self.assertEqual(_disabled_timing_parent({'notices.refreshDelay':25}, seen), ('notices.refresh','off'))
        self.assertIsNone(_disabled_timing_parent({'notices.refreshInterval':25,'notices.refresh':'on'},seen))
        self.assertIsNone(_disabled_timing_parent({'service.backupDelay':25},seen))
        self.assertIsNone(_disabled_timing_parent({'unrelated.delay':25},seen))
        gate = Completion('Set the automatic refresh interval to 25 seconds.')
        gate.record('desktop_insert_json', {}, dict(ok=False, window='primary',
                    inactive_preference=dict(name='notices.refresh', value='off')))
        def readback(window, changes):
            return dict(ok=True, after=dict(observation='view', window=window, focused=True),
                        document_edit=dict(editor_readback=True, save_sent=True, assignments=changes))
        gate.record('desktop_insert_json', {}, readback('primary', {'notices.refreshInterval':25}))
        gate.record('desktop_insert_json', {}, readback('other', {'notices.refresh':'on'}))
        self.assertTrue(any(k.startswith('inactive_mode:') for k in gate.unresolved))
        gate.record('desktop_insert_json', {}, readback('primary', {'notices.refresh':'on'}))
        self.assertFalse(any(k.startswith('inactive_mode:') for k in gate.unresolved))

    def test_document_picker_must_advertise_the_exact_requested_command(self):
        from mana.agent.desktop_tools import DesktopTools
        api = DesktopTools()
        def set_view(rows):
            api._desktop_state = dict(observation='v', options={'window':'w'}, controls=rows)
            return dict(observation='v', window='w', controls=rows, focused=True)
        set_view([])
        api.desktop_press = Mock(side_effect=lambda *args: {'after':set_view([
            dict(role='Edit', label='Find a command', control='query', actions=['set_value'])])})
        api.desktop_type = Mock(side_effect=lambda *args: {'after':set_view([
            dict(role='ListItem', label='Open read-only JSON', control='wrong')])})
        api.desktop_observe = Mock(side_effect=lambda *args,**kw: set_view([]))
        api.desktop_click = Mock()
        api._desktop_action = Mock()
        result=api.desktop_insert_json('v','example.json','{"x":1}',True,'Open User JSON','Ctrl+Shift+P')
        self.assertFalse(result['ok'])
        self.assertIn('exact matching',result['error'])
        self.assertEqual(result['after']['window'],'w')
        api.desktop_click.assert_not_called()
        api._desktop_action.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'Open/Edit'):
            api.desktop_insert_json('v','example.json','{"x":1}',True,'Delete JSON','F1')

    def test_native_json_edit_preserves_other_fields_and_verifies_before_saving(self):
        from mana.agent.desktop_json import edit_document
        source='{\n  "unrelated": false\n}'
        field=dict(role='Edit',label='preferences.json',control='field',focused=True,actions=['set_value'],
                   editor_value=source,caret=dict(before='{',after=source[1:],selected=''))
        backend=Mock()
        geometry=(0,0,500,300)
        backend.describe.return_value=('Bound window',geometry)
        backend.keyboard_target.return_value='editor';backend.focused.return_value=True
        def entered(handle,text):
            field['editor_value']=source[:1]+text+source[1:]
        backend.type_text.side_effect=entered
        with patch('mana.agent.desktop_json.read_controls',side_effect=lambda *args:[field.copy()]):
            receipt=edit_document(backend,(7,'owner'),'Bound window',geometry,field.copy(),'preferences.json',
                                  '{"refreshMode":"scheduled","refreshInterval":2500}',True)
            self.assertTrue(receipt['editor_readback'])
            self.assertEqual(json.loads(field['editor_value']),dict(unrelated=False,refreshMode='scheduled',refreshInterval=2500))
            backend.press.assert_called_with(7,'Ctrl+S')
            with self.assertRaisesRegex(ValueError,'existing value'):
                edit_document(backend,(7,'owner'),'Bound window',geometry,field.copy(),'preferences.json','{"unrelated":0}',True)
            with self.assertRaisesRegex(ValueError,'named editable'):
                edit_document(backend,(7,'owner'),'Bound window',geometry,field.copy(),'another.json','{"x":1}',True)
            field['editor_value']=source
            field['caret']['before']='}'
            with self.assertRaisesRegex(ValueError,'insertion point'):
                edit_document(backend,(7,'owner'),'Bound window',geometry,field.copy(),'preferences.json','{"x":1}',True)
            self.assertEqual(backend.type_text.call_count,1)

    def test_select_only_editor_readback_requires_a_complete_object_from_the_named_field(self):
        from mana.agent.desktop_json import edit_document
        content = ['{"preserve":"other"}']
        field = dict(role='Edit', label='options.json', control='editor', focused=True,
                     actions=[], caret={'before':'{', 'selected':'', 'after':content[0][1:]})
        backend = Mock()
        geometry = (0, 0, 200, 100)
        backend.describe.return_value = ('Editor', geometry)
        backend.focused.return_value = True
        backend.keyboard_target.return_value = 7

        def press(handle, chord):
            if chord == 'Ctrl+A':
                field['selected_document'] = content[0]
            else:
                field.pop('selected_document', None)

        def type_text(handle, text):
            content[0] = '{' + text + content[0][1:]

        backend.press.side_effect = press
        backend.type_text.side_effect = type_text
        with patch('mana.agent.desktop_json.read_controls', side_effect=lambda *args:[field.copy()]):
            result = edit_document(backend, (1,'owner'), 'Editor', geometry, field.copy(),
                                   'options.json', '{"interval":25}', True)
            self.assertTrue(result['editor_readback'])
            self.assertEqual(json.loads(content[0]), {'preserve':'other', 'interval':25})
            backend.press.assert_any_call(1, 'Ctrl+S')
            field['control'] = 'other'
            with self.assertRaisesRegex(ValueError, 'named editable'):
                edit_document(backend, (1,'owner'), 'Editor', geometry, dict(field, control='editor'),
                              'options.json', '{"x":1}', True)
            self.assertEqual(backend.type_text.call_count, 1)

    def test_visible_config_readback_requires_save_and_same_editor(self):
        from mana.agent.completion import Completion
        gate=Completion('Set the refresh interval to 2 seconds.')
        window='editor'
        document='{"refresh.interval":"2 seconds","theme":"light"}'
        def view(text):
            field=dict(role='Edit',control='source',focused=True,visible_document=text)
            return dict(ok=True,observation='view',window=window,focused=True,focused_control=field,
                        controls=[field,dict(role='TabItem',value='selected',label='preferences.json')])
        gate.record('desktop_observe',dict(window=window),view(document))
        self.assertFalse(gate.duration_verified)
        gate.record('desktop_press',dict(key='Ctrl+S'),dict(ok=True,after=view(document)))
        gate.record('desktop_observe',dict(window=window),view(document.replace('light','dark')))
        self.assertFalse(gate.duration_verified)
        gate.record('desktop_observe',dict(window=window),view(document))
        self.assertTrue(gate.duration_verified)

    def test_text_editor_caret_preserved_and_rejects_object_member_after_closing_brace(self):
        from mana.agent.desktop_tools import DesktopTools
        from mana.agent.state import desktop_model_view
        tools = DesktopTools()
        caret = dict(before='  "other": true\n}', selected='', after='')
        field = dict(control='edit', role='Edit', label='config.json', focused=True, actions=['set_value'], caret=caret)
        rows = [field] + [dict(role='Text', label='unrelated') for _ in range(16)]
        tools._desktop_state = dict(observation='current', controls=rows)
        tools._desktop_action = Mock(return_value=dict(ok=True))
        packed = desktop_model_view(dict(controls=rows))
        self.assertEqual(dict(zip(packed['control_columns'],packed['controls'][0]))['caret'],caret)
        with self.assertRaisesRegex(ValueError,'closing brace'):
            tools.desktop_type('current','"sample": 42,')
        tools._desktop_action.assert_not_called()
        field['caret'] = dict(before='{', after='"other":true}', selected='')
        self.assertTrue(tools.desktop_type('current','"sample": 42,')['ok'])
        self.assertEqual(shortcut('alt+shift+f1'),'Shift+Alt+F1')

    def test_a_filtered_chooser_waits_for_confirmation_of_the_actual_result(self):
        from mana.agent.desktop_tools import DesktopTools
        tools=DesktopTools()
        option=dict(control='choice',role='ListItem',label='Open archive',value='selected',focused=True,actions=['select'])
        query=dict(control='query',role='Edit',label='Search commands',actions=['set_value'])
        tools._desktop_state=dict(observation='view',controls=[query,option])
        tools._desktop_action=Mock(side_effect=lambda *args,**kw:dict(submitted=kw['submit']))
        result=tools.desktop_type('view','Open document',submit=True)
        self.assertTrue(result['selection_pending'])
        self.assertFalse(result['submitted'])
        tools._desktop_state['controls']=[dict(query,focused=True)]
        self.assertTrue(tools.desktop_type('view','Open document',submit=True)['submitted'])

    def test_setting_dependent_on_a_mode_must_be_active_in_the_same_window(self):
        from mana.agent.completion import Completion
        task='Set the automatic refresh interval to 2 seconds.'
        gate=Completion(task)
        field=dict(role='Spinner',label='refresh.interval',value='2',
                   group_label='Refresh interval in seconds. Only applies when "Refresh: Mode" is set to scheduled.')
        mode=dict(role='ComboBox',label='refresh.mode',value='off')
        def view(window,*rows):
            return dict(ok=True,observation='view',window=window,focused=True,controls=list(rows))
        gate.record('desktop_click',{},dict(ok=True,after=view('one',mode,field)))
        self.assertTrue(any('Refresh: Mode' in error for error in gate.remaining([])[1]))
        gate=Completion(task,previous=gate.checkpoint())
        gate.record('desktop_observe',dict(window='two'),view('two',dict(mode,value='scheduled')))
        self.assertTrue(any('Refresh: Mode' in error for error in gate.remaining([])[1]))
        gate.record('desktop_observe',dict(window='one'),view('one',dict(mode,value='scheduled')))
        self.assertFalse(any('Refresh: Mode' in error for error in gate.remaining([])[1]))
        explicit=Completion(task+' Leave automatic refresh disabled.')
        explicit.record('desktop_click',{},dict(ok=True,after=view('one',mode,field)))
        self.assertFalse(explicit.duration_modes)

    def test_msaa_document_and_toolbar_field_both_marked_focused(self):
        from mana.agent.desktop_accessibility import focused_control
        frame=dict(role='Accessible',control='msaa:root.0',focused=True,actions=[],
                   x=0,y=0,width=1920,height=1009)
        field=dict(role='Edit',control='msaa:root.0.2.1',focused=True,actions=['set_value'],
                   x=249,y=70,width=167,height=23)
        self.assertEqual(focused_control([frame,field]),field)
        self.assertIsNone(focused_control([dict(frame,control='msaa:root.0.3'),field]))
        self.assertIsNone(focused_control([dict(frame,actions=['invoke']),field]))
        self.assertIsNone(focused_control([dict(frame,width=120),field]))

    def test_truncating_a_busy_window_keeps_the_visible_numeric_editor(self):
        from mana.agent.desktop_tools import DesktopTools
        tools=DesktopTools()
        tools._desktop_windows={'window'}
        tools._desktop_labels={}
        button=dict(role='Button',label='Toolbar',actions=['invoke'],x=0,y=0,width=10,height=10)
        rows=[dict(button,control=str(i)) for i in range(40)]
        field=dict(button,control='delay',role='Spinner',label='Interval',actions=['set_value'],value='500')
        tools._desktop_request=Mock(return_value=dict(observation='view',title='Preferences',focused=True,
                                                       controls=rows+[field]))
        view=tools.desktop_observe('window',screenshot=False)
        self.assertTrue(view['controls_truncated'])
        self.assertEqual(view['controls'][0],field)
        self.assertEqual(len(view['controls']),32)

    def test_focusing_a_field_cannot_silently_confirm_a_disappeared_value(self):
        from mana.agent.desktop_tools import DesktopTools
        tools = DesktopTools()
        field = dict(control='entry',role='Edit',label='Typeface',actions=['set_value'],value='Serif',
                     x=0,y=0,width=50,height=20)
        def state(ref, row):
            return dict(observation=ref,options=dict(window='w'),controls=[row],signature=dict(
                title='Editor',focused=True,related=(),pixels=ref,text=ref,controls=()))
        tools._desktop_state=state('before',field)
        tools._desktop_entry=dict(window='w',control='entry',label='Typeface',value='Serif')
        changed=dict(field,focused=True,value='')
        def observe(**options):
            tools._desktop_state=state('after',changed)
            return dict(window='w',observation='after',controls=[changed],related_windows=[])
        tools.desktop_observe=observe
        tools._desktop_request=Mock(return_value=dict(action='click'))
        tools._check=lambda: None
        receipt=tools._desktop_action('click','before',x=10,y=10)
        self.assertEqual(receipt['field_entry']['state'],'value_not_retained_on_focus')
        with self.assertRaisesRegex(ValueError,'Enter was not sent'):
            tools.desktop_press('after','Enter')
        tools._desktop_request.assert_called_once()

    def test_numeric_child_readback_retains_group_description_and_units(self):
        from mana.agent.state import desktop_model_view
        from mana.agent.completion import requested_duration_setting, duration_setting_visible
        field = dict(role='Spinner',label='',control='number',value='2500',actions=['set_value'],
                     group_label='Transfer delay in milliseconds')
        view = dict(controls=[field]+[dict(label='Other',role='Text') for _ in range(16)])
        packed = desktop_model_view(view)
        self.assertEqual(dict(zip(packed['control_columns'],packed['controls'][0]))['group_label'],field['group_label'])
        desired = requested_duration_setting('Set the delay to 2.5 seconds.')
        self.assertTrue(duration_setting_visible(desired,view))
        field['label']='Retries'
        self.assertFalse(duration_setting_visible(desired,view))

    def test_focus_uses_the_unique_interactive_child_of_focused_containers(self):
        from mana.agent.desktop_accessibility import focused_control
        panel = dict(focused=True, role='Pane', actions=[], x=0, y=0, width=200, height=100)
        field = dict(focused=True, role='Edit', control='entry', actions=['set_value'], x=10, y=20, width=80, height=20)
        self.assertEqual(focused_control([panel,field,dict(panel,role='Group')]),field)
        self.assertIsNone(focused_control([field,dict(field,control='other')]))
        self.assertIsNone(focused_control([field,dict(panel,width=40)]))
        self.assertIsNone(focused_control([field,dict(panel,role='Button')]))
        self.assertEqual(focused_control([panel]),panel)

    def test_failed_focus_offers_the_current_native_controls_without_retrying_input(self):
        from mana.agent.desktop_tools import DesktopTools
        tools = DesktopTools()
        signature = dict(title='Notes', focused=False, controls=(), text='', pixels='', related=())
        state = dict(options=dict(window='notes'), observation='old', signature=signature)
        tools._desktop_state = state
        tools._desktop_request = Mock(return_value=dict(ok=False, error='Windows kept the previous foreground window'))
        view = dict(window='notes', observation='new', focused=False, related_windows=[],
                    controls=[dict(control='button', actions=['invoke'])])
        def observe(**options):
            tools._desktop_state = dict(state, observation='new')
            return view
        tools.desktop_observe = observe
        result = tools._desktop_action('focus', 'old')
        self.assertFalse(result['ok'])
        self.assertIn('use desktop_control', result['inspection'])
        self.assertEqual(result['after']['observation'], 'new')
        tools._desktop_request.assert_called_once_with('focus', observation='old')
        view['controls'] = []
        result = tools._desktop_action('focus', 'new')
        self.assertNotIn('use desktop_control', result['inspection'])

    def test_action_with_focused_dialog_shows_child_reference_before_background_controls(self):
        call = dict(id='click',function=dict(name='desktop_click'))
        child = dict(window='modal-token',title='Confirmation',focused=True)
        parent = dict(window='parent',title='Settings',observation='old-target',controls=[{'label':'Background option'}],
                      related_windows=[child])
        response = dict(ok=True,after=parent,model_image_status='attached',mana_image={'path':'parent.png'})
        msg = tool_message(call,response)
        after = json.loads(msg['content'])['after']
        self.assertEqual(after['next_tool']['arguments'],{'window':'modal-token'})
        self.assertNotIn('controls',after)
        self.assertNotIn('mana_image',msg)
        self.assertIn('controls',response['after'])
        child['focused'] = False
        normal = tool_message(call,response)
        self.assertIn('controls',json.loads(normal['content'])['after'])
        self.assertIn('mana_image',normal)

    def test_printed_quotes_resolve_only_one_observed_label_with_literal_precedence(self):
        from mana.agent.desktop_tools import _point_for_label
        first=dict(label='Open “draft”',x=10,y=10,width=30,height=20)
        second=dict(first,label='Open "draft"',x=70)
        self.assertEqual(_point_for_label(dict(controls=[first]),second['label']),(25,20))
        self.assertEqual(_point_for_label(dict(controls=[first,second]),second['label']),(85,20))
        with self.assertRaisesRegex(ValueError,'Multiple'):
            _point_for_label(dict(controls=[first,dict(first,x=70)]),second['label'])

    def test_search_submit_waits_for_results_after_textbox_echoes_new_query(self):
        from mana.agent.desktop_tools import DesktopTools
        tools = DesktopTools()
        def state(query, badge):
            return dict(observation='frame', options=dict(window='w'), signature=dict(
                text=query, title='Search', related=(), controls=(), pixels='', focused=True),
                search_feedback=dict(query=query,result_indicators=[badge]))
        tools._desktop_state = state('old','No results')
        stages = iter([state('new','No results'),state('new','1 result')])
        def observe(**kwargs):
            tools._desktop_state = next(stages)
            return dict(window='w',search_feedback=tools._desktop_state['search_feedback'])
        tools.desktop_observe = Mock(side_effect=observe)
        tools._desktop_request = Mock(return_value=dict(submitted=True))
        tools._check = lambda: None
        with patch('mana.agent.observations.time.sleep'):
            result = tools._desktop_action('type','frame',text='new',submit=True)
        self.assertEqual(result['after']['search_feedback']['result_indicators'],['1 result'])
        tools._desktop_request.assert_called_once()

    def test_empty_search_uses_focused_page_query_instead_of_address_bar(self):
        from mana.agent.desktop_tools import _search_feedback
        address = dict(role='Edit',label='Address and search bar',value='https://localhost/?search=old')
        query = dict(role='Edit',label='',value='new',focused=True)
        link = dict(role='Button',label='Nearby item',actions=['invoke'],y=40,height=25)
        for empty in ('No results','0 matches','未 找 到 搜 索 结 果','0 条 结 果'):
            feedback = _search_feedback([address,query,link],[dict(text=empty,y=40,height=12)])
            self.assertEqual(feedback['query'],'new')
            self.assertEqual(feedback['result_indicators'][0]['nearby_labels'],[])
            self.assertIn('no matches',feedback['hint'])

    def test_ocr_keeps_columns_and_latin_spaces_but_rejoins_neighboring_han_glyphs(self):
        from mana.agent.window_text import _ocr_span_text
        words=[dict(text=t,x=x,right=r) for t,x,r in [
            ('跟',0,12),('踪',14,26),('保',29,41),('护',43,55),
            ('设',80,92),('置',94,106),('Do',111,129),('Not',133,157)]]
        self.assertEqual(_ocr_span_text(words,15),'跟踪保护 设置 Do Not')

    def test_search_count_links_to_nearby_visible_navigation_only(self):
        from mana.agent.desktop_tools import _search_feedback
        field=dict(role='Edit',label='搜索',value='query')
        link=dict(role='Hyperlink',label='Category A',actions=['invoke'],y=355,height=32)
        rows=[field,link,dict(link,label='Category B',y=420),dict(link,label='Elsewhere',y=900)]
        blocks=[dict(text='1 条 结 果',y=410,height=12)]
        self.assertEqual(_search_feedback(rows,blocks)['result_indicators'][0]['nearby_labels'],['Category B','Category A'])
        self.assertIsNone(_search_feedback(rows[1:],blocks))
        self.assertIsNone(_search_feedback(rows,[dict(text='report has 5 matches yesterday',y=410,height=12)]))
    def test_visible_scroll_stall_survives_live_accessibility_description(self):
        from mana.agent.desktop_tools import DesktopTools,_unchanged_after_input
        a=dict(options={'window':'one'},signature=dict(title='Settings',pixels='same',controls=['65.4 MB']))
        b=dict(options={'window':'one'},signature=dict(title='Settings',pixels='same',controls=['65.8 MB']))
        self.assertTrue(_unchanged_after_input('scroll',a,b))
        self.assertFalse(_unchanged_after_input('click',a,b))
        key=DesktopTools._input_key
        self.assertEqual(key('scroll',{'steps':3,'x':20}),key('scroll',{'steps':5,'x':20}))
        self.assertNotEqual(key('scroll',{'steps':-3,'x':20}),key('scroll',{'steps':5,'x':20}))
    def test_click_that_reopens_and_closes_identical_view(self):
        from mana.agent.desktop_tools import _returns_to_previous_view
        def state(window, value):
            return dict(options=dict(window=window),signature=dict(pixels=value,controls=[value],text=value))
        before, opened, third = [state('main',s) for s in ('list','menu','next page')]
        key=('click',18,42)
        history=(key,before,opened)
        self.assertTrue(_returns_to_previous_view(history,opened,before,key))
        self.assertFalse(_returns_to_previous_view(history,opened,third,key))
        self.assertFalse(_returns_to_previous_view(history,opened,state('other','list'),key))
        self.assertFalse(_returns_to_previous_view(history,opened,before,('click',18,64)))

    def test_ocr_uses_application_menu_language(self):
        from mana.agent.window_text import chinese_interface
        self.assertTrue(chinese_interface([dict(role='MenuItem',label='编辑(E)')],'Document',False))
        self.assertFalse(chinese_interface([dict(role='Button',label=t) for t in ('Select','Save','Cancel')],'',True))
        self.assertTrue(chinese_interface([], '计算器',False))

    @unittest.skipUnless(sys.platform=='win32','Legacy accessibility is Windows-specific')
    def test_blank_pane_and_offscreen_rows_do_not_suppress_legacy_provider(self):
        from mana.agent.desktop_accessibility import read_controls
        blank=dict(x=0,y=0,width=80,height=30,label='',role='Pane')
        edit=dict(blank,role='Edit',label='Name',actions=['set_value'])
        with patch('mana.agent.desktop_accessibility._accessibility', side_effect=[
                [blank,dict(edit,x=150)],[edit]]) as provider:
            self.assertEqual(read_controls(2,(),'Fixture',(0,0,100,100)),[edit])
            self.assertTrue(provider.call_args.kwargs['legacy'])

    def test_reopening_a_menu_keeps_the_next_click_for_its_items(self):
        from mana.agent.desktop_tools import DesktopTools, _menu_motion
        def state(pixels,window='w'):
            return dict(observation='latest',options=dict(window=window),signature=dict(title='Sheet',pixels=pixels),
                        controls=[dict(label='Methods',x=10,y=10,width=30,height=20)],ocr_targets=[])
        menu='Methods'
        closed,opened,changed=state('a'),state('b'),state('c')
        history=_menu_motion(None,menu,closed,opened)
        history=_menu_motion(history,menu,opened,closed)
        self.assertEqual(history[3],1)
        history=_menu_motion(history,menu,closed,opened)
        self.assertEqual(history[3],2)
        tools=DesktopTools()
        tools._desktop_state=opened
        tools._desktop_menu_motion=history
        tools._desktop_action=Mock()
        with self.assertRaisesRegex(ValueError,'No click was sent'):
            tools.desktop_click('latest',label=menu)
        with self.assertRaisesRegex(ValueError,'No click was sent'):
            tools.desktop_click('latest',25,20)
        tools._desktop_action.assert_not_called()
        tools.desktop_click('latest',65,60)
        self.assertEqual(tools._desktop_action.call_count,1)
        self.assertEqual(_menu_motion(history,menu,opened,changed)[3],0)
        self.assertIsNone(_menu_motion(history,menu,opened,state('a','other')))

    def test_normalize_window_local_shortcuts(self):
        for spelling, canonical in [('ctrl+a','Ctrl+A'), ('Control + s','Ctrl+S'),
                                    ('alt + return','Alt+Enter'), ('Control+D','Ctrl+D'),
                                    ('Ctrl+comma','Ctrl+,'), ('CTRL+shift+p','Ctrl+Shift+P'),
                                    ('pgdn','PageDown'), ('return','Enter')]:
            self.assertEqual(shortcut(spelling), canonical)
        for denied in ('ctrl', 'Ctrl+Escape', 'Win+R', 'Alt+Tab', 'Ctrl+A,Ctrl+S', None):
            with self.assertRaises(ValueError):
                shortcut(denied)

    @unittest.skipUnless(sys.platform == 'win32', 'Win32 input encoder')
    def test_modifier_order_for_three_key_chord(self):
        from mana.agent import desktop_windows as windows
        desktop = windows.WindowsDesktop()
        codes={17:29,16:42,80:25}
        with patch.object(desktop,'ready') as ready, patch.object(windows,'keyboard',
                side_effect=lambda vk, scan=0, flags=0:(vk,scan,flags)), patch.object(windows,'inject') as inject, \
                patch.object(windows.win32process,'GetWindowThreadProcessId',return_value=(1,2)), \
                patch.object(windows.USER,'GetKeyboardLayout',return_value=123), \
                patch.object(windows.USER,'MapVirtualKeyExW',side_effect=lambda vk,mode,layout:codes[vk]):
            desktop.press(7,shortcut('ctrl+shift+p'))
        ready.assert_called_with(7)
        inject.assert_called_once_with([(17,29,0),(16,42,0),(80,25,0),(80,25,2),(16,42,2),(17,29,2)])

    def test_only_superseded_controls_retire_and_evidence_stays(self):
        def observed(window, ref, label):
            view = dict(ok=True, window=window, observation=ref, title='Fixture',
                        controls=[dict(label=label,value='47',control='old-id',actions=['invoke'])],
                        visible_text=dict(text='amount after tax 59'))
            return tool_message(dict(id=ref,function={'name':'desktop_observe'}),view)
        old, other, latest = observed('first','one','A'), observed('second','two','B'), observed('first','three','C')
        failure = dict(role='tool',name='desktop_press',tool_call_id='bad',
                       content=json.dumps(dict(ok=False,error='window closed')))
        before = [old,other,failure,latest]
        after = archive_desktop_views(before)
        self.assertEqual(after[1:], before[1:])
        self.assertIn('old-id', old['content'])
        receipt = json.loads(after[0]['content'])
        self.assertNotIn('observation',receipt)
        self.assertEqual(receipt['labels'],['A = 47'])
        self.assertEqual(receipt['text'],'amount after tax 59')
        self.assertEqual(archive_desktop_views(after),after)

    def test_repeated_facts_link_only_to_receipts_in_current_input(self):
        def old(ref,text):
            return dict(role='tool',name='desktop_observe',tool_call_id=ref,content=json.dumps(
                dict(window='w',previous_view=True,labels=['Menu'],text=text)))
        original=[old('a','Result: 12'),old('b','Result: 12'),old('c','Result: 31')]
        projected=compact_repeated_desktop_facts(original)
        self.assertEqual(json.loads(projected[1]['content'])['text_unchanged_since'],'a')
        self.assertEqual(json.loads(projected[2]['content'])['text'],'Result: 31')
        self.assertEqual(json.loads(original[1]['content'])['text'],'Result: 12')
        trimmed=compact_repeated_desktop_facts(original[1:])
        self.assertEqual(json.loads(trimmed[0]['content'])['text'],'Result: 12')

    def test_click_label_requires_one_current_match(self):
        from mana.agent.desktop_tools import _point_for_label
        button=dict(label='保存(S)',x=20,y=40,width=18,height=8)
        state=dict(controls=[button],ocr_targets=[dict(button,label='保 存',x=23)])
        self.assertEqual(_point_for_label(state,'保存'),(29,44))
        self.assertEqual(_point_for_label(dict(ocr_targets=state['ocr_targets']),'保存'),(32,44))
        with self.assertRaisesRegex(ValueError,'Multiple'):
            _point_for_label(dict(controls=[button,dict(button,x=100)]),'保存')
        with self.assertRaisesRegex(ValueError,'absent'):
            _point_for_label(state,'另存')

    def test_same_label_child_text_and_parent_button_share_one_target(self):
        from mana.agent.desktop_tools import _point_for_label
        button=dict(label='Start',role='Button',actions=['invoke'],x=4,y=134,width=151,height=56)
        caption=dict(label='Start',role='Text',actions=[],x=16,y=134,width=48,height=16)
        self.assertEqual(_point_for_label(dict(controls=[button,caption]),'Start'),(79,162))
        for other in (dict(caption,y=195),dict(button,y=258)):
            with self.assertRaisesRegex(ValueError,'Multiple'):
                _point_for_label(dict(controls=[button,caption,other]),'Start')
