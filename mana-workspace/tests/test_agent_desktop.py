from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from mana.agent.desktop_worker import DesktopSession
from mana.agent.extended_tools import AgentTools
from mana.agent.extensions_config import extensions_config
from mana.agent.rpc import RPCError


class Window:
    name = 'fixture'
    geometry = (20, 30, 160, 90)
    active = True

    def windows(self):
        return [(4, 'owner', 'Window A')]

    def describe(self, handle, owner):
        return 'Window A', self.geometry

    def focused(self, handle):
        return self.active

    def activate(self, handle):
        self.active=True

    def capture(self, handle, width, height, path):
        pass

    def pointer(self, handle, x, y, button, steps):
        self.last = (x, y, button, steps)


class DesktopTests(unittest.TestCase):
    def test_submit_does_not_accept_the_dialog_while_filtering_navigation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp))
            for parent,expected in [('doc',False),(None,True)]:
                tools._desktop_state=dict(observation='o',controls=[dict(control='q',focused=True,role='Edit')],
                                          tree_filter='q',parent=parent)
                with patch.object(tools,'_desktop_action',return_value=dict(ok=True)) as send:
                    result=tools.desktop_type('o','contrast',submit=True)
                    self.assertEqual(send.call_args.kwargs['submit'],expected)
                    if parent:
                        self.assertFalse(result['submitted'])

    def test_supplied_window_title_and_declined_window_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            approvals=[]
            settings=dict(workspace=tmp,extensions={'desktop':True},task='Inspect the document.\nWindow title: Letter — editor')
            def respond(kind,data):
                approvals.append(kind)
                return {'approved':False}
            tools=AgentTools(settings,Path(tmp),respond)
            other=dict(window='other',title='Shopping',focused=False)
            right=dict(window='right',title='Letter — editor',focused=True)
            with patch.object(tools,'_desktop_request',side_effect=[dict(windows=[other]),dict(windows=[right])]):
                lookup=tools.desktop_windows(application='editor')
                self.assertEqual(lookup['title_lookup'],dict(query='Letter — editor'))
                def action(name,window):
                    return tools.execute(dict(id='t',function=dict(name=name,arguments=dict(window=window))))
                self.assertTrue(action('desktop_focus','other')['approval_denied'])
                self.assertTrue(action('desktop_observe','other')['repeat_denial'])
                self.assertEqual(approvals,['approval'])
                self.assertEqual(tools.desktop_windows(**lookup['title_lookup'])['requested_title_match'],'right')
                self.assertTrue(action('desktop_focus','right')['approval_denied'])
                self.assertEqual(approvals,['approval','approval'])

    def test_readonly_choices_distinguish_extension_filters_and_actual_selection(self):
        from mana.agent.desktop_tools import _format_choices
        row=dict(control='ui',role='Pane',label='Encoding',
                 choice_labels=['Image (*.PNG;*.jpg)','Bitmap (*.bmp)','All (*.*)'],
                 choice_selected='Bitmap (*.bmp)')
        self.assertEqual(_format_choices([row])['selected'],['bmp'])
        self.assertEqual(_format_choices([row])['available'],['png','jpg','bmp'])
        self.assertIsNone(_format_choices([dict(row,choice_labels=['A','B'])]))
        self.assertIsNone(_format_choices([dict(role='Edit',value='Image (*.png;*.jpg)')]))

    def test_empty_control_filter_preserves_only_live_navigation(self):
        scope=dict(control='scope',role='RadioButton',label='Extended',actions=['invoke'],value='Off')
        tree=dict(control='tree',role='TreeItem',label='Options',actions=['select'])
        search=dict(control='search',role='Edit',label='Filter settings',actions=['set_value'])
        unrelated=dict(control='delete',role='Button',label='Erase',actions=['invoke'])
        with patch('mana.agent.desktop_accessibility.read_controls',side_effect=[[],[scope,tree,search,unrelated]]) as read:
            view=self.session.dispatch('observe',dict(window=self.window,query='interval'))
            self.assertTrue(view['search_miss'])
            self.assertEqual(view['controls'],[scope,tree,search])
            self.assertEqual(self.session.control_query,'')
            self.assertNotIn('delete',self.session.controls)
            self.assertEqual(read.call_args.kwargs,{})
        with patch('mana.agent.desktop_accessibility.read_controls',return_value=[]):
            view=self.session.dispatch('observe',dict(window=self.window,query='interval'))
            self.assertFalse(view.get('search_miss'))
            self.assertEqual(view['controls'],[])
            self.assertFalse(self.session.controls)

    def test_qualified_control_search_uses_the_visible_name_and_preserves_literal_matches(self):
        row=dict(control='a',role='Spinner',label='Transfer interval',actions=['set_value'],value='1000')
        with patch('mana.agent.desktop_accessibility.read_controls',return_value=[row]) as read:
            view=self.session.dispatch('observe',dict(window=self.window,query='Transfer interval input textbox'))
            self.assertEqual(read.call_args.kwargs,{'query':'Transfer interval'})
            self.assertEqual(view['controls'],[row])
            self.assertEqual(self.session.control_query,'Transfer interval')
            exact=dict(row,control='b',label='Transfer interval input textbox')
            read.return_value=[exact,row]
            self.assertEqual(self.session.dispatch('observe',dict(window=self.window,query=exact['label']))['controls'],[exact])
            self.session.dispatch('observe',dict(window=self.window,query='Spinner'))
            self.assertEqual(read.call_args.kwargs,{'query':'Spinner'})

    def setUp(self):
        self.backend = Window()
        self.session = DesktopSession(self.backend)
        self.window = self.session.dispatch('windows', {})['windows'][0]['window']

    def observe(self):
        return self.session.dispatch('observe', dict(window=self.window, output='unused', controls=False))['observation']

    def test_drag_is_a_single_observed_window_gesture(self):
        from mana.agent.desktop_tools import definitions
        names = lambda ro: {s['function']['name'] for s in definitions(ro)}
        self.assertIn('desktop_drag',names(False))
        self.assertNotIn('desktop_drag',names(True))
        paths=[]
        def drag(handle,path,track):
            self.assertEqual(handle,4)
            for p in path:
                track(p)
            paths.append(path)
        self.backend.drag=drag
        command=dict(observation=self.observe(),x=150,y=40,end_x=14,end_y=72)
        receipt=self.session.dispatch('drag',command)
        self.assertEqual(receipt['action'],'drag')
        self.assertEqual((paths[0][0],paths[0][-1]),((150,40),(14,72)))
        self.assertEqual(self.session.last_point[-1],(14,72))
        with self.assertRaises(ValueError):
            self.session.dispatch('drag',command)
        for invalid in (dict(x=-1),dict(end_x=160),dict(end_y=90),dict(y=False),dict(end_x=150,end_y=40)):
            with self.assertRaises(ValueError):
                self.session.dispatch('drag',dict(command,observation=self.observe(),**invalid))
        self.session.read_only=True
        with self.assertRaisesRegex(ValueError,'not permitted'):
            self.session.dispatch('drag',dict(command,observation=self.observe()))
        self.assertEqual(len(paths),1)

    def test_repeat_only_navigation_and_stop_on_focus_change(self):
        self.backend.keyboard_target=Mock(return_value=8)
        self.backend.press=Mock()
        for key,count in [('Ctrl+C',3),('Enter',2),('Tab',2),('Shift+Right',33),('Up',True)]:
            with self.assertRaises(ValueError):
                self.session.dispatch('press',dict(observation=self.observe(),key=key,repeat=count))
        self.backend.press.assert_not_called()
        r=self.session.dispatch('press',dict(observation=self.observe(),key='Shift+Down',repeat=3))
        self.assertEqual(r['presses'],3)
        self.assertEqual(self.backend.press.call_count,3)
        self.backend.keyboard_target.side_effect=[7,7,8]
        with self.assertRaisesRegex(ValueError,'after 1 of 4'):
            self.session.dispatch('press',dict(observation=self.observe(),key='Left',repeat=4))
        self.assertEqual(self.backend.press.call_count,4)

    def test_line_selection_excludes_final_column_one(self):
        from mana.agent.desktop_goals import DesktopGoal
        for task in ('Indent lines 3 through 8','请缩进第3行至第8行'):
            g=DesktopGoal(task)
            self.assertEqual(g.line_range,(3,8))
            def key(chord, caption, obs):
                frame=dict(window='w',observation=obs,focused=True,visible_text=dict(text=caption))
                receipt=dict(ok=True,after=frame,changed_fields=['text'])
                g.record('desktop_press',dict(key=chord),receipt)
                return receipt
            key('Home','Ln 3, Col 1','a')
            r=key('Shift+Down','Ln 8, Col I (102 selected)','b')
            self.assertIn('line 8',r['goal_check'])
            self.assertTrue(g.before('desktop_press',dict(observation='b',key='Tab')))
            key('Ctrl+S','Ln 8, Col 1 (102 selected)','c')
            self.assertTrue(g.pending())
            key('Home','Ln 3, Col 1','d')
            key('Shift+Down','Ln 8, Col 1 (102 selected)','e')
            key('Shift+End','Ln 8, Col 15 (116 selected)','f')
            self.assertFalse(g.before('desktop_press',dict(observation='f',key='Tab')))
            key('Tab','Ln 8, Col 19 (140 selected)','g')
            self.assertFalse(g.pending())
        self.assertFalse(DesktopGoal('Read lines 2-8').line_range)

    def test_buttons_match_the_observed_text_and_position(self):
        from mana.agent.desktop_tools import visible_buttons
        button=dict(control='b1',role='Button',label='Back',actions=['invoke'],x=20,y=20,width=80,height=30)
        text=dict(text='Back',x=32,y=23,width=50,height=17)
        view=dict(window='a',observation='v',focused=True,visible_text=dict(blocks=[text]),
                  controls=[button,dict(button,x=130),dict(button,disabled=True),dict(button,actions=[]),
                            dict(button,label='Forward')])
        self.assertEqual(visible_buttons(view),[dict(control='b1',label='Back')])
        self.assertFalse(visible_buttons(dict(view,focused=False)))

    def test_grid_expansion_guard_requires_verified_address_identity(self):
        from mana.agent.desktop_goals import DesktopGoal
        for task,window,control,address,blocked in [
            ('Fill from data','w','addr','G3:G1000000',True),
            ('Fill G3:G1000000','w','addr','G3:G1000000',False),
            ('Fill from data','w','unrelated','G3:G1000000',False),
            ('Fill from data','other','addr','G3:G1000000',False),
            ('Fill from data','w','addr','G3:G90',False)]:
            g=DesktopGoal(task)
            g.record('desktop_observe',{},dict(ok=True,observation='a',window='w',focused=True,
                     visible_grid=dict(address_control='addr')))
            g.record('desktop_observe',{},dict(ok=True,observation='b',window=window,focused=True,
                     controls=[dict(role='Edit',control=control,value=address)]))
            for key in ('Ctrl+V','Ctrl+D','Delete'):
                self.assertEqual(bool(g.before('desktop_press',dict(key=key,observation='b'))),blocked)
            self.assertFalse(g.before('desktop_press',dict(key='Escape',observation='b')))

    def test_same_title_window_binding_is_for_approval_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp))
            try:
                windows=[dict(window=w,title='Untitled',focused=False) for w in ['one','two']]
                with patch.object(tools,'_desktop_request',return_value=dict(windows=windows,
                        _live_bindings={'one':'x','two':'y'})):
                    result=tools.desktop_windows()
                self.assertNotIn('_live_bindings',result)
                for window,tag in [('one','x'),('two','y')]:
                    call=dict(id='try',function=dict(name='desktop_focus',arguments=dict(window=window)))
                    preview=tools.preview(call)
                    self.assertEqual(preview['target_window_binding'],tag)
                    self.assertEqual(preview['target_window_ref'],window)
                    self.assertNotIn('target_window_binding',call['function']['arguments'])
                tools._desktop_state={'observation':'o','options':{'window':'two'}}
                preview=tools.preview(dict(id='try',function=dict(name='desktop_press',arguments=dict(observation='o',key='Home'))))
                self.assertEqual(preview['target_window_binding'],'y')
                self.assertFalse(tools.device_grants)
            finally:
                tools.close()

    def test_multi_selection_uses_one_local_click(self):
        from mana.agent.desktop_keys import shortcut
        self.backend.pointer=Mock()
        for modifier in ('Ctrl','Shift'):
            self.session.dispatch('click',dict(observation=self.observe(),x=33,y=17,modifier=modifier))
            self.backend.pointer.assert_called_with(4,33,17,'left',0,modifier=modifier)
        for invalid in (dict(modifier='Win'),dict(modifier='Ctrl',button='double'),
                        dict(modifier='Shift',button='right'),dict(modifier='Ctrl+Alt')):
            with self.assertRaises(ValueError):
                self.session.dispatch('click',dict(observation=self.observe(),x=33,y=17,**invalid))
        self.assertEqual(self.backend.pointer.call_count,2)
        for chord in ('Shift+Down','Ctrl+Shift+Right','Ctrl+Shift+T','Ctrl+Shift+N','Shift+F10'):
            self.assertEqual(shortcut(chord.lower()),chord)
        self.assertEqual(shortcut('Shift+Control+left'),'Ctrl+Shift+Left')
        for chord in ('Ctrl+Alt+Delete','Shift+Ctrl+Escape','Alt+Tab'):
            with self.assertRaises(ValueError):
                shortcut(chord)

    def test_count_observed_literal_is_scoped_and_not_duplicated(self):
        from mana.agent.desktop_tools import count_terms,field_matches
        body='Lag lag lagoon lag+? and some additional words.'
        rows=[dict(label=body,value=body,control='doc'),dict(label=body,control='pane'),
              dict(value='lag [...] lag',control='shortened'),dict(value='lag',password=True)]
        terms=count_terms('How many occurrences of "lag" are there?')
        self.assertEqual(count_terms('统计“库存”出现次数'),('库存',))
        self.assertEqual(count_terms('Enter "lag" in the field.'),())
        found=field_matches(rows,terms,explicit=True)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0]['case_sensitive'],3)
        self.assertEqual(found[0]['case_insensitive'],4)
        self.assertEqual(found[0]['whole_words_ignore_case'],3)
        self.assertEqual(field_matches(rows,['+?'])[0]['case_sensitive'],1)
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp))
            try:
                with patch.object(tools,'_observe_once',return_value={'observation':'o','controls':rows}):
                    self.assertEqual(tools.desktop_observe('w',find_text='lag')['text_matches'],found)
                    with self.assertRaises(ValueError):
                        tools.desktop_observe('w',controls=False,find_text='lag')
            finally:
                tools.close()

    def test_drag_releases_on_interrupted_input(self):
        from mana.agent.desktop_drag import hold_and_move, drag_path
        path=drag_path(self.backend.geometry,1,2,32,2)
        def lose_focus(point):
            self.backend.active=False
            raise ValueError('Focus lost')
        down,up=Mock(),Mock()
        with self.assertRaisesRegex(ValueError,'Focus lost'):
            hold_and_move(path,down,lose_focus,up)
        down.assert_called_once_with()
        up.assert_called_once_with()
        self.backend.drag=Mock()
        with self.assertRaisesRegex(ValueError,'foreground'):
            self.session.dispatch('drag',dict(observation=self.observe(),x=1,y=2,end_x=32,end_y=2,activate=False))
        self.backend.drag.assert_not_called()

    def test_drag_pixel_feedback_is_local_and_bound_to_observation(self):
        from mana.agent.desktop_drag import changed_region
        from PIL import Image
        import hashlib
        def state(path,img):
            img.save(path)
            return dict(capture_path=path,signature={'pixels':hashlib.sha256(path.read_bytes()).hexdigest()})
        with tempfile.TemporaryDirectory() as tmp:
            img=Image.new('RGB',(200,100),'white')
            orig=state(Path(tmp)/'a.png',img)
            img.paste((4,17,183),(60,35,70,51))
            img.putpixel((0,0),(0,0,0))
            current=state(Path(tmp)/'b.png',img)
            args=dict(x=90,y=72,end_x=39,end_y=29)
            changed=changed_region(orig,current,args)
            self.assertEqual(changed['changed_pixels'],160)
            self.assertEqual(changed['approximate_colors'][0]['rgb'],[4,17,183])
            current['signature']['pixels']='changed'
            self.assertIsNone(changed_region(orig,current,args))

    def test_provider_failure_only_resolves_on_confirmed_toggle(self):
        from mana.agent.desktop_tools import confirmed_toggle
        row=dict(role='Button',label='Apply',control='a',actions=['check','uncheck'],value='Off')
        args=dict(action='check',control='a')
        def frame(*controls,window='w'):
            return dict(controls=controls,options=dict(window=window))
        on=dict(row,value='On')
        self.assertTrue(confirmed_toggle(frame(row),frame(on),args))
        for view in (frame(),frame(on,on),frame(row),frame(dict(on,label='Other')),frame(on,window='other')):
            self.assertFalse(confirmed_toggle(frame(row),view,args))
        self.assertFalse(confirmed_toggle(frame(on),frame(on),args))
        self.assertFalse(confirmed_toggle(frame(row),frame(on),dict(args,action='invoke')))

    def test_ocr_frame_is_captured_after_accessibility_transition(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'screen'
            frame = [b'open menu']
            def read(*args):
                frame[0] = b'document after dismiss'
                return []
            self.backend.capture = lambda handle,width,height,output: Path(output).write_bytes(frame[0])
            with patch('mana.agent.desktop_accessibility.read_controls',side_effect=read):
                self.session.dispatch('observe',dict(window=self.window,output=str(path)))
            self.assertEqual(path.read_bytes(),b'document after dismiss')

    def click(self, token):
        return self.session.dispatch('click', dict(observation=token, x=30, y=20))

    def test_enter_for_a_filled_field_never_goes_to_a_different_editor(self):
        self.backend.press=Mock()
        field=dict(control='edit',role='Edit',label='Value',value='new',actions=['set_value'])
        for focused in (False, True):
            token=self.observe()
            self.session.controls={'edit':field}
            with patch('mana.agent.desktop_accessibility.read_controls',return_value=[dict(field,focused=focused)]):
                params=dict(observation=token,key='Enter',expected_edit='edit')
                if focused:self.session.dispatch('press',params)
                else:
                    with self.assertRaisesRegex(ValueError,'Enter was not sent'):self.session.dispatch('press',params)
                    self.backend.press.assert_not_called()
        self.backend.press.assert_called_once_with(4,'Enter')

    def test_confirming_a_focused_numeric_spinner_uses_its_revalidated_identity(self):
        self.backend.press = Mock()
        field = dict(control='period', role='Spinner', label='Interval', value='500', actions=['set_value'],
                     focused=True, x=4, y=6, width=50, height=20)
        with patch('mana.agent.desktop_accessibility.read_controls', return_value=[field]):
            ref = self.session.dispatch('observe', dict(window=self.window))
            self.session.dispatch('press', dict(observation=ref['observation'], key='Enter', expected_edit='period'))
            self.backend.press.assert_called_once_with(4, 'Enter')
            ref = self.session.dispatch('observe', dict(window=self.window))
        with patch('mana.agent.desktop_accessibility.read_controls', return_value=[dict(field, focused=False)]):
            with self.assertRaisesRegex(ValueError, 'not sent'):
                self.session.dispatch('press', dict(observation=ref['observation'], key='Enter', expected_edit='period'))
        self.backend.press.assert_called_once()

    def test_click_by_control_id_rechecks_bounds_and_keeps_same_label_siblings_separate(self):
        from mana.agent.desktop_tools import DesktopTools
        row=dict(control='visible-1',label='Choice',role='Button',actions=['invoke'],x=12,y=22,width=30,height=12)
        other=dict(row,control='visible-2',x=72)
        tools=DesktopTools()
        for current,success in [([row,other], True),([dict(row,x=26),other], False),([other], False)]:
            token=self.observe()
            self.session.controls={r['control']:r for r in [row,other]}
            tools._desktop_state=dict(observation=token,controls=[row,other])
            tools._desktop_action=lambda method,obs,_click_label=None,**kw:self.session.dispatch(method,dict(observation=obs,**kw))
            self.backend.last=None
            with patch('mana.agent.desktop_accessibility.read_controls',return_value=current):
                if success:
                    tools.desktop_click(token,control=row['control'])
                    self.assertEqual(self.backend.last,(27,28,'left',0))
                else:
                    with self.assertRaisesRegex(ValueError,'moved or changed'):
                        tools.desktop_click(token,control=row['control'])
                    self.assertIsNone(self.backend.last)

    def test_static_text_is_clickable_but_does_not_acquire_native_actions(self):
        row = dict(control='label', role='Text', label='Search', actions=[],
                   x=4, y=8, width=20, height=12)
        with patch('mana.agent.desktop_accessibility.read_controls', return_value=[row]):
            view = self.session.dispatch('observe', dict(window=self.window))
            self.session.dispatch('click', dict(observation=view['observation'],
                                                expected_control='label', x=14, y=14))
            self.assertEqual(self.backend.last, (14, 14, 'left', 0))
            view = self.session.dispatch('observe', dict(window=self.window))
            with self.assertRaisesRegex(ValueError, 'advertised'):
                self.session.dispatch('control', dict(observation=view['observation'],
                                                      control='label', action='invoke'))

    def test_slow_click_requires_identical_fresh_window(self):
        with tempfile.TemporaryDirectory() as folder:
            frame=[b'whole client frame']
            self.backend.capture=lambda h,w,ht,path:Path(path).write_bytes(frame[0])
            for changed in (False,True):
                self.backend.last=None
                with patch('mana.agent.desktop_worker.time.monotonic',return_value=1):
                    ref=self.session.dispatch('observe',dict(window=self.window,controls=False,
                        output=str(Path(folder)/'frame.png')))['observation']
                with patch('mana.agent.desktop_worker.time.monotonic',return_value=400):
                    if changed:
                        frame[0]=b'different client frame'
                        with self.assertRaisesRegex(ValueError,'observe again'):
                            self.click(ref)
                        self.assertIsNone(self.backend.last)
                    else:
                        self.assertTrue(self.click(ref)['revalidated'])
                        self.assertEqual(self.backend.last[:2],(30,20))

    def test_indicator_scope_and_observed_click_position(self):
        indicator = self.session.indicator = Mock()
        self.window = self.session.dispatch('windows', {})['windows'][0]['window']
        indicator.show.assert_called_once_with()
        self.click(self.observe())
        indicator.show.assert_called_with(4, 'owner', (30, 20))
        self.observe()
        indicator.show.assert_called_with(4, 'owner', (30, 20))
        self.assertEqual(indicator.finish.call_count, 4)
        self.backend.geometry = None
        self.observe()
        indicator.hide.assert_called_once_with()

    def test_single_use_and_window_lifetime(self):
        token = self.observe()
        self.click(token)
        self.assertEqual(self.backend.last, (30, 20, 'left', 0))
        with self.assertRaises(ValueError):
            self.click(token)
        token = self.observe()
        self.backend.geometry = (21, 30, 160, 90)
        with self.assertRaises(ValueError):
            self.click(token)
        token = self.observe()
        self.assertEqual(self.session.dispatch('windows', {})['windows'][0]['window'], self.window)
        with self.assertRaises(ValueError):
            self.click(token)
        self.backend.windows = lambda: []
        self.session.dispatch('windows', {})
        with self.assertRaisesRegex(ValueError, 'current reference'):
            self.observe()

    def test_cross_window_filtered_lookup_and_handle_reuse(self):
        windows = [(4, ([1, 11], 'WinForm'), 'Window A'), (7, ([2, 12], 'WinForm'), 'Window B')]
        self.backend.windows = lambda: list(windows)
        with tempfile.TemporaryDirectory() as folder:
            tools = AgentTools(dict(workspace=folder, extensions={'desktop':True}), Path(folder))
            tools._desktop_request = lambda method, **args: self.session.dispatch(method, args)
            a = tools.desktop_windows(query='Window A')['windows'][0]['window']
            b = tools.desktop_windows(query='Window B')['windows'][0]['window']
            empty = tools.desktop_windows(query='No such window')
            self.assertEqual(empty['windows'], [])
            self.assertNotIn('_live_labels', empty)
            tools.validate_desktop_target('desktop_observe', dict(window=a))
            self.assertEqual(self.session.dispatch('observe', dict(window=a, controls=False))['title'], 'Window A')
            windows[0] = (4, 'replacement', 'Window A')
            fresh = tools.desktop_windows(query='Window A')['windows'][0]['window']
            self.assertNotEqual(fresh, a)
            with self.assertRaises(ValueError):
                tools.validate_desktop_target('desktop_focus', dict(window=a))
            with self.assertRaises(ValueError):
                self.session.dispatch('observe', dict(window=a, controls=False))
            tools.validate_desktop_target('desktop_observe', dict(window=b))

    def test_bounds_foreground_readonly(self):
        with self.assertRaises(ValueError):
            self.session.dispatch('click', dict(observation=self.observe(), x=160, y=10))
        self.backend.active = False
        with self.assertRaisesRegex(ValueError, 'foreground'):
            self.session.dispatch('click', dict(observation=self.observe(), x=30, y=20, activate=False))
        self.session.read_only = True
        with self.assertRaisesRegex(ValueError, 'not permitted'):
            self.click(self.observe())

    def test_popup_pointer_readiness_does_not_redirect_keyboard_input(self):
        self.backend.active=False
        self.backend.pointer_active=lambda handle:True
        self.backend.activate=Mock()
        self.click(self.observe())
        self.backend.activate.assert_not_called()
        with self.assertRaisesRegex(ValueError,'foreground'):
            self.session.dispatch('press',dict(observation=self.observe(),key='Enter',activate=False))

    def test_transient_owned_menu_can_be_observed_and_clicked_without_activation(self):
        self.backend.focused=lambda h:h==4
        self.backend.related=lambda *a:[(5,'owner','Choices')]
        self.backend.pointer_active=lambda h:h in (4,5)
        self.backend.activate=Mock()
        owner=self.session.dispatch('observe',dict(window=self.window,controls=False))
        child,=owner['related_windows']
        self.assertTrue(child['pointer_only'])
        def observe():
            return self.session.dispatch('observe',dict(window=child['window'],controls=False))
        v=observe()
        self.assertFalse(v['focused'])
        self.assertTrue(v['pointer_only'])
        with self.assertRaisesRegex(ValueError,'pointer input'):
            self.session.dispatch('focus',dict(observation=v['observation']))
        self.click(observe()['observation'])
        self.backend.activate.assert_not_called()
        self.assertEqual(self.backend.last[:2],(30,20))

    def test_named_scroll_direction_and_signed_steps_use_the_same_action(self):
        from mana.agent.desktop_tools import _scroll_steps
        for direction,steps,signed in [('up',None,3),('down',None,-3),('down',2,-2),('',-4,-4)]:
            self.assertEqual(_scroll_steps(steps,direction),signed)
        for steps,direction in [(0,'down'),(-3,'down'),(True,''),(None,''),(12,'up'),(1,'sideways')]:
            with self.assertRaises(ValueError):
                _scroll_steps(steps,direction)
        self.assertFalse(hasattr(self.backend, 'last'))

    def test_pointer_activates_its_bound_window_by_default(self):
        self.backend.active = False
        self.click(self.observe())
        self.assertTrue(self.backend.active)
        self.assertEqual(self.backend.last, (30, 20, 'left', 0))

    def test_submit_after_typing_requires_the_original_keyboard_target(self):
        self.backend.type_text = Mock()
        self.backend.press = Mock()
        for before,after in [(11,11),(11,12),(None,None)]:
            self.backend.keyboard_target=Mock(side_effect=[before,after])
            args=dict(observation=self.observe(),text='sample',submit=True)
            if before and before==after:
                self.assertTrue(self.session.dispatch('type',args)['submitted'])
                self.backend.press.assert_called_once_with(4,'Enter')
            else:
                with self.assertRaises(ValueError):
                    self.session.dispatch('type',args)
                self.backend.press.assert_not_called()
            self.assertEqual(self.backend.type_text.call_count, int(bool(before)))
            self.backend.press.reset_mock()
            self.backend.type_text.reset_mock()

    def test_sibling_document_needs_verified_edit_focus_before_and_after_selection(self):
        from mana.agent.desktop_accessibility import focused_control
        edit=dict(control='42.3.5',role='Edit',label='Address',x=5,y=5,width=100,height=20,
                  value='existing',actions=['set_value'],focused=True,verified_keyboard_owner=True)
        doc=dict(control='42.6.8',role='Document',x=0,y=32,width=110,height=230,
                 actions=[],focused=True)
        self.assertIs(focused_control([doc,edit]),edit)
        for alt in [dict(doc,y=20),dict(doc,actions=['set_value']),dict(doc,keyboard_only=True),
                    dict(doc,verified_keyboard_owner=True),dict(doc,role='Edit'),dict(doc,control=edit['control'])]:
            self.assertIsNone(focused_control([edit,alt]))
        for alt in [dict(edit,disabled=True),dict(edit,verified_keyboard_owner=False),
                    dict(edit,actions=['invoke']),dict(edit,role='Spinner')]:
            self.assertIsNone(focused_control([alt,doc]))
        self.backend.keyboard_target=Mock(return_value=11)
        self.backend.type_text=Mock()
        self.backend.press=Mock()
        args=dict(observation=self.observe(),text='safe',replace=True)
        self.session.observed_focus=edit
        lost=dict(edit)
        del lost['verified_keyboard_owner']
        with patch('mana.agent.desktop_accessibility.read_controls',side_effect=[[edit,doc],[lost,doc]]):
            with self.assertRaisesRegex(ValueError,'target changed'):
                self.session.dispatch('type',args)
        self.assertEqual([c.args[1] for c in self.backend.press.call_args_list],['Ctrl+A'])
        self.backend.type_text.assert_not_called()

    def test_replace_verifies_editable_focus_before_selecting_and_before_typing(self):
        field=dict(role='Edit',label='Label',control='field',focused=True,actions=['set_value'],value='existing')
        self.backend.keyboard_target=Mock(return_value=11)
        self.backend.type_text=Mock()
        self.backend.press=Mock()
        for checks,keys,typed in (([[],[]],[],False),([[field],[]],['Ctrl+A'],False),
                                  ([[field],[field]],['Ctrl+A','Enter'],True)):
            args=dict(observation=self.observe(),text='new',replace=True,submit=True)
            self.session.observed_focus=field
            with patch('mana.agent.desktop_accessibility.read_controls',side_effect=checks):
                if typed:self.assertTrue(self.session.dispatch('type',args)['submitted'])
                else:
                    with self.assertRaises(ValueError): self.session.dispatch('type',args)
            self.assertEqual([c.args[1] for c in self.backend.press.call_args_list],keys)
            self.assertEqual(self.backend.type_text.called,typed)
            self.backend.type_text.reset_mock()
            self.backend.press.reset_mock()

    def test_legacy_options_send_one_click_only_after_live_revalidation(self):
        self.backend.pointer = Mock()
        with patch('mana.agent.desktop_accessibility.perform') as semantic:
            for role in ('RadioButton','CheckBox','TreeItem','TabItem','Button'):
                action='select' if role in ('TreeItem','TabItem') else 'invoke'
                row=dict(role=role,label='Preview',value='Off',control='msaa:root.1.3',actions=[action],
                         x=6,y=16,width=36,height=20)
                for change in ({},{'x':15},{'value':'On'},{'label':'Other'},{'actions':[]},{'expanded':True}):
                    args=dict(observation=self.observe(),control=row['control'],action=action)
                    self.session.controls={row['control']:row}
                    with patch('mana.agent.desktop_accessibility.read_controls',return_value=[dict(row,**change)]):
                        if role=='Button':
                            self.session.dispatch('control',args)
                            semantic.assert_called_once()
                            self.backend.pointer.assert_not_called()
                        elif change:
                            with self.assertRaises(ValueError):self.session.dispatch('control',args)
                            semantic.assert_not_called()
                            self.backend.pointer.assert_not_called()
                        else:
                            self.session.dispatch('control',args)
                            self.backend.pointer.assert_called_once_with(4,24,26,'left',0)
                            semantic.assert_not_called()
                    self.backend.pointer.reset_mock()
                    semantic.reset_mock()

    def test_native_keyboard_edit_needs_matching_focus_before_and_after_selection(self):
        from mana.agent.desktop_accessibility import focused_control
        field=dict(role='Pane',label='existing',control='42.11',focused=True,actions=[],
                   x=18,y=20,width=150,height=16)
        container=dict(field,control='42.12',x=0,y=0,width=200,height=100)
        self.backend.keyboard_target = Mock(return_value=11)
        self.backend.press = Mock()
        self.backend.type_text = Mock()
        for probes,keys,typed in (([None,11,11],[],False),([11,13,11],[],False),
                                 ([11,11,None],['Ctrl+A'],False),([11,11,11],['Ctrl+A'],True)):
            args=dict(observation=self.observe(),text='new',replace=True)
            self.backend.native_edit_target=Mock(side_effect=probes)
            rows=[dict(field),dict(container)]
            self.session._mark_keyboard_edit((1,()),rows)
            self.session.observed_focus=focused_control(rows)
            self.assertEqual(rows[0]['actions'],[])
            with patch('mana.agent.desktop_accessibility.read_controls',
                       side_effect=lambda *a, **kw:[dict(field),dict(container)]):
                if typed:self.session.dispatch('type',args)
                else:
                    with self.assertRaises(ValueError):self.session.dispatch('type',args)
            self.assertEqual([c.args[1] for c in self.backend.press.call_args_list],keys)
            self.assertEqual(self.backend.type_text.called,typed)
            self.backend.press.reset_mock()
            self.backend.type_text.reset_mock()
            del self.backend.native_edit_target

    def test_only_persistent_disjoint_tree_selection_can_coexist_with_new_edit_focus(self):
        self.backend.keyboard_target=Mock(return_value=4)
        self.backend.press=Mock()
        self.backend.type_text=Mock()
        initial=dict(role='Edit',label='',control='msaa:root.1',actions=['set_value'],
                     x=5,y=3,width=80,height=10)
        edit=dict(initial,focused=True)
        tree=dict(role='TreeItem',label='Group',value='selected',control='msaa:root.1.0.4',
                  focused=True,actions=['select'],x=5,y=21,width=80,height=12)
        for change in ({},{'y':7},{'control':'msaa:root.1.0.3'},{'label':'Elsewhere'},{'role':'Edit'}):
            args=dict(observation=self.observe(),control=initial['control'],action='set_value',text='lookup')
            self.session.controls={initial['control']:initial}
            snapshots=[[initial,tree],[edit,tree],[edit,tree],[edit,dict(tree,**change)]]
            with patch('mana.agent.desktop_accessibility.read_controls',side_effect=snapshots):
                if change:
                    with self.assertRaises(ValueError):self.session.dispatch('control',args)
                    self.backend.type_text.assert_not_called()
                else:
                    self.session.dispatch('control',args)
                    self.backend.type_text.assert_called_once_with(4,'lookup')
            self.backend.type_text.reset_mock()

    def test_legacy_edit_dispatches_keyboard_edit_only_to_verified_focused_field(self):
        self.backend.keyboard_target = Mock(return_value=11)
        self.backend.press = Mock()
        self.backend.type_text = Mock()
        field = dict(control='msaa:root.1', role='Edit', label='Choice', value='old',
                     x=3, y=4, width=60, height=18, actions=['set_value'], focused=True)
        with patch('mana.agent.desktop_accessibility.perform') as semantic:
            for focused, displaced in ((True, False), (True, True), (False, False)):
                self.backend.active=focused
                ref = self.observe()
                observed = dict(field, focused=focused)
                self.session.controls = {field['control']: observed}
                args = dict(observation=ref, control=field['control'], action='set_value', text='new')
                fresh = [[observed], [] if displaced else [observed]]
                with patch('mana.agent.desktop_accessibility.read_controls', side_effect=fresh):
                    if displaced:
                        with self.assertRaisesRegex(ValueError, 'target changed'):
                            self.session.dispatch('control', args)
                    else:
                        self.session.dispatch('control', args)
                self.assertEqual(self.backend.press.called, focused)
                self.assertEqual(self.backend.type_text.called, focused and not displaced)
                self.assertEqual(semantic.called, not focused)
                self.backend.press.reset_mock()
                self.backend.type_text.reset_mock()
                semantic.reset_mock()

    def test_foreground_legacy_edit_receives_keyboard_input_only_after_same_field_gains_focus(self):
        self.backend.keyboard_target=Mock(return_value=11)
        self.backend.press=Mock()
        self.backend.type_text=Mock()
        field=dict(control='msaa:root.1', role='Edit', label='Typeface', value='', x=3,y=4,width=60,height=18,
                   actions=['set_value'],focused=False)
        focused=dict(field,focused=True,value='previous')
        for moved,gets_focus in ((True,False),(False,False),(False,True)):
            ref=self.observe()
            self.session.controls={field['control']:field}
            self.backend.last=None
            first=dict(field,x=10) if moved else field
            rows=[[first],[focused if gets_focus else field],[focused],[focused]]
            with patch('mana.agent.desktop_accessibility.read_controls',side_effect=rows):
                args=dict(observation=ref,control=field['control'],action='set_value',text='Serif')
                if gets_focus:
                    self.session.dispatch('control',args)
                else:
                    with self.assertRaisesRegex(ValueError,'No text was sent'):
                        self.session.dispatch('control',args)
            self.assertEqual(self.backend.last,None if moved else (33,13,'left',0))
            self.assertEqual(self.backend.type_text.called,gets_focus)
            self.assertEqual(self.backend.press.called,gets_focus)
            self.backend.press.reset_mock()
            self.backend.type_text.reset_mock()

    def test_minimized_window_can_be_restored_without_using_stale_pixels(self):
        geometry = self.backend.geometry
        self.backend.geometry = None
        self.backend.active = False
        self.backend.minimized = lambda handle: self.backend.geometry is None
        self.backend.capture = Mock()
        def restore(handle):
            self.backend.geometry = geometry
            self.backend.active = True
        self.backend.activate = restore
        found, = self.session.dispatch('windows', {})['windows']
        self.assertTrue(found['minimized'])
        self.window = found['window']
        token = self.observe()
        self.backend.capture.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'minimized'):
            self.click(token)
        self.session.dispatch('focus', dict(observation=self.observe()))
        with self.assertRaisesRegex(ValueError, 'Observe'):
            self.click(token)
        self.click(self.observe())
        self.assertEqual(self.backend.last[:2], (30, 20))

    def test_related_modal_blocks_parent_and_must_be_current(self):
        self.backend.active = False
        self.backend.focused = lambda handle: handle == 5
        self.backend.related = lambda *target: [(5, 'owner', 'Dialog')]
        observed = self.session.dispatch('observe', dict(window=self.window, controls=False))
        dialog, = observed['related_windows']
        self.assertTrue(dialog['focused'])
        with self.assertRaisesRegex(ValueError, 'related window has focus'):
            self.click(observed['observation'])
        modal = self.session.dispatch('observe', dict(window=dialog['window'], controls=False))
        self.assertEqual(modal['parent_window'], self.window)
        self.backend.related = lambda *target: []
        with self.assertRaisesRegex(ValueError, 'Related window closed'):
            self.click(modal['observation'])
        self.assertFalse(hasattr(self.backend, 'last'))

    def test_control_must_be_advertised_in_this_observation(self):
        token = self.observe()
        with self.assertRaisesRegex(ValueError, 'advertised'):
            self.session.dispatch('control', dict(observation=token, control='guessed', action='invoke'))
        with self.assertRaisesRegex(ValueError, 'Observe'):
            self.click(token)

    def test_filtered_control_action_reuses_the_observation_query(self):
        control = dict(control='save', label='Save', role='Button', actions=['invoke'],
                       x=15, y=15, width=40, height=20)
        with patch('mana.agent.desktop_accessibility.read_controls', return_value=[control]) as read:
            observed = self.session.dispatch('observe', dict(window=self.window, query='save'))
        read.assert_called_once_with(4, 'owner', 'Window A', self.backend.geometry, query='save')
        with patch('mana.agent.desktop_accessibility._accessibility', return_value={'performed': True}) as execute:
            self.session.dispatch('control', dict(observation=observed['observation'],
                                                  control='save', action='invoke'))
        execute.assert_called_once_with(4, 'owner', 'Window A',
            dict(control='save', label='Save', role='Button', action='invoke', text=''), query='save')

    def test_expired_accessible_control_rechecks_identity_value_and_bounds(self):
        original = dict(control='row', label='Option', role='CheckBox', value='Off',
                        actions=['check'], x=1, y=2, width=40, height=20)
        for delta in ({}, {'value':'On'}, {'x':10}, {'label':'Other'}):
            with patch('mana.agent.desktop_accessibility.read_controls',
                       side_effect=[[original],[dict(original,**delta)]]), \
                 patch('mana.agent.desktop_accessibility.perform') as perform, \
                 patch('mana.agent.desktop_worker.time.monotonic', side_effect=[0,400]):
                ref = self.session.dispatch('observe',dict(window=self.window))['observation']
                args = dict(observation=ref,control='row',action='check')
                if delta:
                    with self.assertRaisesRegex(ValueError,'observe again'):
                        self.session.dispatch('control',args)
                    perform.assert_not_called()
                else:
                    self.assertTrue(self.session.dispatch('control',args)['revalidated'])
                    perform.assert_called_once()

    def test_dense_window_preserves_mutually_exclusive_choices_under_default_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp))
            tools._desktop_windows={'w'}
            tools._desktop_labels={'w':'Preferences'}
            controls=[dict(control=str(i),role='Edit',actions=['set_value'],label=str(i),focused=i==0)
                      for i in range(48)]
            controls.extend(dict(control='choice'+label,label=label,role='RadioButton',actions=['invoke'])
                            for label in ('Compact','Expanded'))
            tools._desktop_request=Mock(return_value=dict(observation='v',title='Preferences',controls=controls))
            view=tools.desktop_observe('w',screenshot=False)
            self.assertEqual(len(view['controls']),32)
            self.assertTrue(view['controls'][0]['focused'])
            self.assertEqual([r['label'] for r in view['radio_choices']],['Compact','Expanded'])

    def test_filtered_tree_compares_paths_but_uses_only_the_live_control(self):
        from mana.agent.desktop_goals import DesktopGoal
        from mana.agent.desktop_tools import _visible_tree_leaves
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp))
            tools._desktop_windows={'w'}
            tools._desktop_labels={'w':'Panel'}
            tools._tree_search=('w',None,'Panel','s',10,10,200,20)
            group=dict(role='TreeItem',control='p',x=10,y=40,label='Output',expanded=True)
            leaf=dict(role='TreeItem',control='old',x=30,y=60,label='Options',actions=['select'])
            self.assertFalse(_visible_tree_leaves([group,leaf,dict(leaf,control='duplicate')]))
            def frame(term,ctrl,branch='Output'):
                field=dict(control='s',role='Edit',actions=['set_value'],x=10,y=10,width=200,height=20,
                           label='',value=term,focused=True)
                return dict(ok=True,title='Panel',observation=term,focused=True,
                            controls=[field,dict(group,label=branch),dict(leaf,control=ctrl)])
            tools._desktop_request=Mock(side_effect=[frame('maximum','old'),frame('rate','new'),
                                                       frame('scale','other','Export')])
            goal=DesktopGoal('Set the maximum rate to 90%')
            tools.desktop_observe('w',screenshot=False)
            v=tools.desktop_observe('w',screenshot=False)
            goal.record('desktop_observe',{},v)
            self.assertIn('Output / Options',v['goal_check'])
            self.assertIn('control new',v['goal_check'])
            self.assertNotIn('old',v['goal_check'])
            self.assertTrue(goal.pending())
            other=tools.desktop_observe('w',screenshot=False)
            self.assertNotIn('also_visible_for',other['application_search'])

    def test_tree_filter_retains_empty_result_and_child_order_until_window_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp))
            tools._desktop_windows={'w','next'}
            tools._desktop_labels={'w':'Options','next':'Options'}
            tools._tree_search=('w','doc','Options','q',10,10,150,20)
            box=dict(control='q',role='Edit',actions=['set_value'],x=10,y=10,width=150,height=20,
                     label='',value='limit',focused=True)
            group=dict(control='a',role='TreeItem',x=10,y=40,label='Group',expanded=True)
            child=dict(control='b',role='TreeItem',x=20,y=60,label='Choice')
            frame=dict(title='Options',parent_window='doc')
            tools._desktop_request=Mock(side_effect=[
                dict(frame,observation='u',controls=[box]),dict(frame,observation='v',controls=[box,child,group]),
                dict(frame,observation='y',controls=[box])])
            empty=tools.desktop_observe('w',screenshot=False)
            self.assertEqual(empty['application_search']['visible_items'],0)
            filled=tools.desktop_observe('w',screenshot=False)
            self.assertEqual(filled['application_search']['tree'],[[10,'Group','a',True],[20,'Choice','b',None]])
            self.assertNotIn('application_search',tools.desktop_observe('next',screenshot=False))

    def test_filtered_disabled_field_keeps_value_and_alternative_views(self):
        inactive=dict(control='f',label='Scale',role='Slider',value='40',disabled=True,actions=[])
        radio=dict(control='r',label='Details',role='RadioButton',actions=['invoke'])
        with patch('mana.agent.desktop_accessibility.read_controls',side_effect=[[inactive],[inactive,radio]]):
            result=self.session.dispatch('observe',dict(window=self.window,query='Scale'))
        self.assertTrue(result['matches_disabled'])
        self.assertFalse(result.get('search_miss'))
        self.assertEqual(result['controls'],[inactive,radio])
        self.assertEqual(self.session.control_query,'')

    def test_navigation_capture_retries_only_observation_with_same_window(self):
        from mana.agent.rpc import RPCError
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp))
            tools._desktop_windows={'w'}
            tools._desktop_labels={'w':'Original'}
            tools._desktop_request=Mock(side_effect=[
                RPCError({'message':'Window changed during capture; observe again'}),
                dict(observation='v',title='New title',controls=[])])
            self.assertEqual(tools.desktop_observe('w',screenshot=False)['title'],'New title')
            self.assertEqual([c.args for c in tools._desktop_request.call_args_list],[('observe',),('observe',)])
            self.assertEqual([c.kwargs['window'] for c in tools._desktop_request.call_args_list],['w','w'])

    def test_retry_can_resubmit_automatic_and_disabled_ocr_through_public_schema(self):
        from mana.agent.desktop_tools import definitions
        from mana.agent.protocol import validate_call
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp))
            tools._desktop_windows={'w'}
            tools._desktop_labels={'w':'Window A'}
            tools._desktop_request=Mock(side_effect=lambda *a,**kw:dict(observation='v',title='Window A',controls=[]))
            for args in ({},{'read_text':False},{'read_text':True}):
                tools.desktop_observe('w',screenshot=False,**args)
                options=tools._desktop_state['options']
                validate_call('desktop_observe',options,definitions(False))
                self.assertEqual({k:v for k,v in options.items() if k=='read_text'},args)

    def test_generic_delayed_value_is_visible_to_model_and_counts_as_new_evidence(self):
        from mana.agent.state import desktop_model_view
        from mana.agent.observations import ReadProgress
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp))
            tools._desktop_windows={'w'}
            tools._desktop_labels={'w':'Sample'}
            def frame(token,value,focused):
                controls=[dict(label=f'Field {i}',role='Edit',actions=[],value=str(i)) for i in range(20)]
                controls[-1].update(value=value,focused=focused)
                return dict(observation=token,title='Sample',focused=True,controls=controls)
            request=Mock(side_effect=[frame('start','Pending',False),dict(observe_again=True),
                                      frame('same','Pending',True),frame('ready','7319',True)])
            tools._desktop_request=request
            initial=tools.desktop_observe('w',screenshot=False)
            with patch('mana.agent.observations.time.sleep'):
                result=tools.desktop_click('start',12,20)
            self.assertEqual([c.args[0] for c in request.call_args_list],['observe','click','observe','observe'])
            after=result['after']
            packed=desktop_model_view(after)
            field=next(row for row in packed['controls'] if row[0]=='Field 19')
            self.assertEqual(field[packed['control_columns'].index('value')],'7319')
            track=ReadProgress()
            for i,frame in enumerate((initial,after,after),1):
                prior=track.record(i,'desktop_observe',{'window':'w'},dict(frame,ok=True))
                self.assertEqual(prior,2 if i==3 else 0)

    def test_wait_for_text_is_read_only_bounded_and_stops_on_related_focus(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp))
            def frame(label,**extra):
                return dict(window='w',observation='v',controls=[dict(label=label)],**extra)
            for replies,found in (([frame('Pending'),frame('Result ready')],True),
                                  ([frame('Pending')]*3,False),
                                  ([frame('Pending',related_windows=[dict(window='child',focused=True)])],False)):
                with patch.object(tools,'_observe_once',side_effect=replies) as capture,patch('mana.agent.observations.time.sleep'):
                    result=tools.desktop_observe('w',screenshot=False,until_text='RESULT ready')
                self.assertEqual(result['text_found'],found)
                self.assertEqual(capture.call_count,len(replies))
                self.assertTrue(all(c.args[0]=='w' for c in capture.call_args_list))

    def test_action_returns_fresh_target_state_without_claiming_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = AgentTools(dict(workspace=tmp, extensions={'desktop':True}), root)
            tools._desktop_windows={'w'}
            tools._desktop_labels={'w':'Window A'}
            def observed(token, label):
                return dict(observation=token,title='Window A',focused=True,
                            controls=[dict(label=label,role='Text',control='status',actions=[])])
            request = Mock(side_effect=[observed('first','Ready'),dict(observe_again=True),
                                        observed('after','Saved'),dict(observe_again=True),
                                        ValueError('Window closed')])
            tools._desktop_request=request
            first=tools.desktop_observe('w',screenshot=False,query='status')
            self.assertEqual(first['observation'],'first')
            self.assertNotIn('artifact',first)
            self.assertEqual(request.call_args.kwargs['query'],'status')
            result=tools.desktop_click('first',12,20)
            self.assertEqual(result['after']['observation'],'after')
            self.assertEqual(result['changed_fields'],['controls'])
            with self.assertRaisesRegex(ValueError,'fresh desktop_observe'):
                tools.validate_desktop_target('desktop_click',{'observation':'first'})
            failed_refresh=tools.desktop_click('after',12,20)
            self.assertEqual(failed_refresh['refresh_error'],'Window closed')
            self.assertTrue(failed_refresh['observe_again'])
            self.assertEqual(request.call_count,5)

    def test_rejected_input_refreshes_same_target_without_replaying(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = AgentTools(dict(workspace=tmp, extensions={'desktop':True}), Path(tmp))
            tools._desktop_windows={'w'}
            tools._desktop_labels={'w':'Window A'}
            first = dict(observation='first', title='Window A', focused=True, controls=[])
            refreshed = dict(observation='second', title='Window A', focused=False, controls=[])
            request = Mock(side_effect=[first, RPCError({'message':'Target is not foreground'}), refreshed])
            tools._desktop_request = request
            tools.desktop_observe('w', screenshot=False)
            result = tools.desktop_click('first', 12, 20)
            self.assertFalse(result['ok'])
            self.assertEqual(result['error'], 'Target is not foreground')
            self.assertEqual(result['after']['observation'], 'second')
            self.assertEqual(result['changed_fields'], ['focused'])
            self.assertIn('activate=true', result['inspection'])
            self.assertEqual([call.args[0] for call in request.call_args_list], ['observe', 'click', 'observe'])
            self.assertEqual(request.call_args.kwargs['window'], 'w')
            tools.validate_desktop_target('desktop_focus', {'observation':'second'})
            with self.assertRaisesRegex(ValueError, 'fresh desktop_observe'):
                tools.validate_desktop_target('desktop_focus', {'observation':'first'})

    def test_focus_accepts_listed_window_and_keeps_input_observation_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = AgentTools(dict(workspace=tmp, extensions={'desktop':True}), Path(tmp))
            tools._desktop_windows = {'listed'}
            tools._desktop_labels = {'listed': 'Window A'}
            tools.desktop_observe = Mock(return_value={'observation': 'fresh'})
            tools._desktop_action = Mock(return_value={'action': 'focus'})
            for arguments in (dict(window='listed'), dict(observation='listed')):
                with self.subTest(arguments=arguments):
                    tools.desktop_observe.reset_mock()
                    tools._desktop_action.reset_mock()
                    self.assertEqual(tools.desktop_focus(**arguments), {'action': 'focus'})
                    tools.desktop_observe.assert_called_once_with('listed')
                    tools._desktop_action.assert_called_once_with('focus', 'fresh')
            with self.assertRaisesRegex(ValueError, 'window ID returned'):
                tools.desktop_focus(window='unknown')
            with self.assertRaisesRegex(ValueError, 'fresh desktop_observe'):
                tools.validate_desktop_target('desktop_click', {'observation': 'listed'})

    def test_focusing_by_exact_title_uses_scoped_discovery_and_focus_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            approvals=[]
            def approve(kind,request):
                approvals.append((request['tool'],request['target_window']))
                return dict(approved=True)
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp),approve)
            tools._desktop_request=Mock(return_value=dict(windows=[dict(window='w',title='Draft Notes')]))
            tools.desktop_focus=Mock(return_value=dict(target_window_id='w'))
            result=tools.execute(dict(id='focus',function=dict(name='desktop_focus',arguments=dict(window='Draft Notes'))))
            self.assertTrue(result['ok'])
            self.assertEqual(approvals,[('desktop_windows',''),('desktop_focus','Draft Notes')])
            tools.desktop_focus.assert_called_once_with(window='w')
            tools.close()

    def test_title_of_current_scoped_popup_keeps_the_child_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            approvals=[]
            def approve(kind,request):
                approvals.append((request['tool'],request['target_window']))
                return dict(approved=True)
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp),approve)
            tools._desktop_windows={'parent','child'}
            tools._desktop_labels={'parent':'Editor','child':'Choices'}
            tools._desktop_parents={'child':'parent'}
            tools._desktop_state=dict(options=dict(window='parent'),observation='last')
            tools._desktop_request=Mock()
            tools.desktop_observe=Mock(return_value=dict(observation='new'))
            result=tools.execute(dict(id='lookup',function=dict(name='desktop_observe',arguments=dict(window='Choices'))))
            self.assertTrue(result['ok'])
            self.assertEqual(approvals,[('desktop_observe','Choices')])
            tools.desktop_observe.assert_called_once_with(window='child')
            tools._desktop_request.assert_not_called()
            tools.close()

    def test_recapturing_the_current_frame_still_requires_window_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            for allowed in (True, False):
                seen = []
                def authorize(kind, request):
                    seen.append((request['tool'], request['target_window']))
                    return dict(approved=allowed)
                tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp),authorize)
                tools._desktop_windows={'current-window'}
                tools._desktop_labels={'current-window':'Scratch editor'}
                frame='0123456789abcdef01234567'
                tools._desktop_state=dict(options=dict(window='current-window'),observation=frame)
                tools._desktop_observation=frame
                tools.desktop_observe=Mock(return_value=dict(observation='next'))
                def capture(ref):
                    return tools.execute(dict(id='read',function=dict(name='desktop_observe',arguments=dict(window=ref))))
                self.assertEqual(capture(frame)['ok'],allowed)
                self.assertEqual(seen,[('desktop_observe','Scratch editor')])
                self.assertFalse(capture('0123456789abcdef76543210')['ok'])
                if allowed:
                    tools.desktop_observe.assert_called_once_with(window='current-window')
                else:
                    tools.desktop_observe.assert_not_called()
                tools.close()

    def test_observing_by_title_requires_discovery_and_capture_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            for allow_list, allow_capture in ((False,True),(True,False),(True,True)):
                permissions=[]
                def approve(kind, request):
                    permissions.append((request['tool'],request['target_window']))
                    return dict(approved=allow_list if request['tool']=='desktop_windows' else allow_capture)
                tools=AgentTools(dict(workspace=tmp, extensions={'desktop':True}),Path(tmp),approve)
                tools._desktop_request=Mock(return_value=dict(windows=[dict(window='actual-token',title='Draft Notes')]))
                tools.desktop_observe=Mock(return_value=dict(observation='frame'))
                result=tools.execute(dict(id='one',function=dict(name='desktop_observe',arguments=dict(window='Draft Notes'))))
                self.assertEqual(result['ok'],allow_list and allow_capture)
                self.assertEqual(permissions,[('desktop_windows','')]+([('desktop_observe','Draft Notes')] if allow_list else []))
                if allow_list and allow_capture:
                    tools.desktop_observe.assert_called_once_with(window='actual-token')
                else:
                    tools.desktop_observe.assert_not_called()

    def test_control_name_resolves_only_on_a_unique_current_actionable_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp))
            field=dict(label='Typeface',control='msaa:0.4.7',actions=['set_value'])
            tools._desktop_state=dict(observation='now',controls=[dict(label='Typeface',role='Text',actions=[]),field])
            tools._desktop_action=Mock(return_value={'ok':True})
            tools.desktop_control('now','TYPEFACE','set_value','Serif')
            tools._desktop_action.assert_called_once_with('control','now',control=field['control'],action='set_value',text='Serif')
            with self.assertRaisesRegex(ValueError,'advertise'):
                tools.desktop_control('now','Typeface','invoke')
            tools._desktop_state['controls'].append(dict(field,control='msaa:0.4.9'))
            with self.assertRaisesRegex(ValueError,'Several'):
                tools.desktop_control('now','Typeface','set_value','Serif')
            self.assertEqual(tools._desktop_action.call_count,1)

    def test_observing_by_title_never_guesses_between_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools=AgentTools(dict(workspace=tmp,extensions={'desktop':True}),Path(tmp),lambda *args:dict(approved=True))
            tools.desktop_observe=Mock()
            tools._desktop_request=Mock(return_value=dict(windows=[dict(window='a',title='Draft Notes'),dict(window='b',title='Draft\u200b Notes')]))
            for title in ('Draft','Draft Notes','123456','abcdef012345abcdef012345'):
                result=tools.execute(dict(id='one',function=dict(name='desktop_observe',arguments=dict(window=title))))
                self.assertFalse(result['ok'])
            tools.desktop_observe.assert_not_called()
            self.assertEqual(tools._desktop_request.call_count,2)

    def test_text_search_preserves_native_title_and_token_with_zero_width_break(self):
        title='Research\u200b Notes'
        self.backend.windows=lambda:[(4,'owner',title)]
        result=self.session.dispatch('windows',dict(query='Research Notes'))
        self.assertEqual(len(result['windows']),1)
        self.assertEqual(result['windows'][0]['title'],title)
        self.assertEqual(result['windows'][0]['window'],self.window)

    def test_registry_and_denied_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def names(tools):
                return {d['function']['name'] for d in tools.definitions}
            config = dict(workspace=tmp)
            self.assertNotIn('desktop_windows', names(AgentTools(config, root)))
            config['extensions'] = {'desktop': True}
            seen = []
            tools = AgentTools(config, root, lambda kind, data: seen.append(kind) or {'approved': False})
            result = tools.execute(dict(id='t', function=dict(name='desktop_windows', arguments={})))
            self.assertFalse(result['ok'])
            self.assertEqual(seen, ['approval'])
            self.assertIsNone(getattr(tools, '_desktop', None))
            config['read_only'] = True
            limited = names(AgentTools(config, root))
            self.assertIn('desktop_observe', limited)
            self.assertNotIn('desktop_press', limited)
            config['_is_subagent'] = True
            self.assertNotIn('desktop_observe', names(AgentTools(config, root)))
            with self.assertRaises(ValueError):
                extensions_config(dict(desktop='true'))

    def test_local_profile_bounds_remote_configuration(self):
        from mana.agent.service import AgentService
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'state'
            data.mkdir()
            (data / 'extensions.json').write_text('{"desktop":true}')
            service = AgentService(None, data, [root])
            try:
                self.assertFalse(service.extensions['desktop'])
                with self.assertRaisesRegex(ValueError, 'trusted local'):
                    service.configure_extensions({'desktop': True})
            finally:
                service.close()
