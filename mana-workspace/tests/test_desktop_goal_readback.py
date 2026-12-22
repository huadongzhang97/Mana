import unittest
from types import SimpleNamespace
from unittest.mock import patch
import os

from mana.agent.completion import Completion
from mana.agent.desktop_goals import DesktopGoal
from mana.agent.desktop_keys import shortcut
from mana.agent.desktop_readback import _grid


class ReadbackTests(unittest.TestCase):
    def test_legacy_clipped_children_cannot_receive_input_or_supply_values(self):
        from mana.agent import desktop_accessibility as a
        field=dict(x=265,y=305,width=70,height=20,viewport=[110,160,300,300],
                   role='Spinner',label='Maximum brightness',control='msaa:root.1',
                   value='35',actions=['set_value'])
        def visible(rows):
            with patch.object(a.os,'name','nt'),patch.object(a,'_accessibility',side_effect=[[],rows]):
                return a.read_controls(1,None,'Editor',(100,100,300,250))
        rows=visible([field,dict(field,role='Text',control='other')])
        self.assertEqual(rows,[])
        self.assertEqual(rows.scroll_hints,[dict(label=field['label'],x=105,y=130,direction='down')])
        self.assertEqual(visible([dict(field,y=120)]).scroll_hints[0]['direction'],'up')
        self.assertFalse(visible([dict(field,disabled=True)]).scroll_hints)
        self.assertFalse(visible([dict(field,x=350)]).scroll_hints)
        g=DesktopGoal('Set maximum brightness to 35%')
        v=dict(ok=True,window='w',observation='x',scroll_hints=rows.scroll_hints,controls=rows)
        g.record('desktop_observe',{},v)
        self.assertTrue(g.pending())
        self.assertIn('desktop_scroll',v['goal_check'])
        v=dict(v,controls=visible([dict(field,y=215,value='60')]),scroll_hints=[])
        self.assertEqual(v['controls'][0]['width'],35)
        g.record('desktop_observe',{},v)
        self.assertIn('set_value',v['goal_check'])
        self.assertTrue(g.pending())
        v['controls'][0]['value']='35'
        g.record('desktop_observe',{},v)
        self.assertFalse(g.pending())

    def test_filter_text_requires_confirmed_target(self):
        g=DesktopGoal('Set maximum brightness to 35%')
        v=dict(ok=True,observation='v',window='w',application_search=dict(control='q'))
        g.record('desktop_observe',{},v)
        self.assertIn('control=q',g.before('desktop_type',dict(observation='v',text='brightness')))
        self.assertFalse(g.before('desktop_type',dict(observation='v',text='35')))
        self.assertFalse(g.before('desktop_control',dict(observation='v',control='q',action='set_value',text='brightness')))
        g.record('desktop_observe',{},dict(v,focused_control=dict(control='q')))
        self.assertFalse(g.before('desktop_type',dict(observation='v',text='brightness')))

    def test_file_picker_ids_stay_bound_to_visible_targets_in_dense_views(self):
        from mana.agent.state import desktop_model_view
        g=DesktopGoal('Export my image as PNG.')
        view=dict(ok=True,window='c',observation='x',parent_window='p',focused=True,
                  format_choices=dict(available=['bmp','jpg'],control='2'),
                  save_picker=dict(filename_control='0',confirm_control='1',file_list_controls=[]),
                  controls=[dict(control=str(i),role='Pane') for i in range(18)])
        g.record('desktop_observe',{},view)
        self.assertIn('PNG',view['goal_check'])
        packed=desktop_model_view(view)
        self.assertEqual([row[4] for row in packed['controls'][:4]],['0','1','2',None])
        self.assertTrue(g.pending())

    def test_navigation_field_requires_a_visible_search_cue(self):
        from PIL import Image
        from mana.agent import desktop_readback as reader
        rows=[dict(role='TreeItem',x=45,y=y) for y in (90,115)]
        field=dict(control='e',role='Edit',x=30,y=32,width=190,height=28,actions=['set_value'])
        self.assertEqual(reader.navigation_filter(rows+[field]),field)
        for invalid in [dict(field,value='private'),dict(field,y=91),dict(field,x=190),dict(field,actions=[])]:
            self.assertFalse(reader.navigation_filter(rows+[invalid]))
        frame=Image.new('L',(450,330),255)
        for cue,valid in [('Search…',True),('Filter settings',True),('personal value',False),('Results',False)]:
            with patch.object(reader,'_ocr',return_value=[dict(text=cue)]):
                self.assertEqual(bool(reader._filter_cue(frame,field)),valid)

    def test_confirm_save_requires_the_same_prompt_and_return_to_document(self):
        for button,child,parent,valid in [('Use original format','c','p',True),('Cancel','c','p',False),
                                          ('Replace','q','p',False),('Overwrite','c','z',False)]:
            c=Completion('In the desktop window save the document.')
            view=dict(window='p',observation='x',related_windows=[dict(window='c',focused=True)])
            c.record('desktop_press',dict(key='Ctrl+S'),dict(ok=True,after=view))
            self.assertNotIn('desktop_save',c.actions)
            c.record('desktop_click',{},dict(ok=True,input_window_id=child,target_control=dict(role='Button',label=button),
                                             after=dict(window=parent,observation='y',focused=True)))
            self.assertEqual('desktop_save' in c.actions,valid)

    def test_selection_readback_requires_confirmed_single_column(self):
        from PIL import Image, ImageDraw
        from mana.agent import desktop_readback as reader
        frame=Image.new('L',(600,220),255)
        draw=ImageDraw.Draw(frame)
        draw.rectangle((202,20,298,39),fill=46)
        draw.text((214,50),'123',fill=0)
        # OCR sees only the second column header. Confirm using the live third header.
        with patch.object(reader,'_ocr',return_value=[dict(text='B',x=300,y=18,width=10,height=12)]), \
                patch.object(reader,'_edges',side_effect=lambda im,v:[0,100,200,300,400] if v else [40,60,80,100,120,140]):
            self.assertTrue(_grid(frame,dict(value='C4:C20')))
            for row in [dict(value='C4:E9'),dict(value='C4:C9',focused=True),dict(value='E4:E20')]:
                self.assertFalse(_grid(frame,row))

    def test_grid_edits_invalidate_previous_save(self):
        c=Completion('Fill the "Source" column into "Target" column in the desktop window. Save document edits.')
        self.assertIn('desktop_save',c.expected)
        c.record('desktop_press',dict(key='Ctrl+S'),dict(ok=True,after=dict(window='a',observation='v')))
        self.assertIn('desktop_save',c.actions)
        c.record('desktop_press',dict(key='Ctrl+D'),dict(ok=True,after=dict(window='a',observation='g')))
        self.assertNotIn('desktop_save',c.actions)

    def test_changing_a_list_item_in_a_file_chooser_is_not_saving_a_document(self):
        for field,confirm in [('File name:', '&Save'),('文件名(&N):', '保存(S)')]:
            g=DesktopGoal('Create a file and save it in a folder.')
            def ui(key,role,label,x,y,w):
                return dict(control=key,role=role,label=label,x=x,y=y,width=w,height=20)
            rows=[ui('row','ListItem','old.md',0,40,500),ui('rename','Edit','Name',20,40,100),
                  ui('cap','Text',field,0,200,100),ui('entry','Pane',field,110,200,380),
                  ui('ok','Pane',confirm,310,250,65)]
            view=dict(ok=True,window='dlg',parent_window='doc',observation='1',controls=rows)
            g.record('desktop_observe',{},view)
            self.assertEqual(view['save_picker']['filename_control'],'entry')
            for key in ('row','rename','Name'):
                self.assertTrue(g.before('desktop_control',dict(observation='1',action='set_value',control=key)))
            self.assertFalse(g.before('desktop_click',dict(observation='1',control='entry')))
            g.record('desktop_click',{},dict(ok=True,input_window_id='dlg',after=view))
            self.assertTrue(g.pending())
            g.record('desktop_click',{},dict(ok=True,input_window_id='dlg',target_control={'label':confirm},
                                             after=dict(window='doc',observation='2',focused=True)))
            self.assertFalse(g.pending())

    def test_exhausted_format_list_is_bound_to_dialog_and_current_observation(self):
        from mana.agent.desktop_tools import _format_choices
        g=DesktopGoal('Export my drawing into SVG.')
        selector=dict(control='f',role='Pane',label='Type',x=5,y=15,width=40,height=9,
                      choice_labels=['Image (*.png)','Photo (*.jpg)'])
        view=dict(window='child',parent_window='document',focused=True,ok=True,
                  controls=[selector,dict(control='b',role='Button',label='Cancel')],
                  format_choices=_format_choices([selector]))
        first=dict(view,observation='a')
        g.record('desktop_observe',{},first)
        self.assertIn('Cancel control b',first['goal_check'])
        click=dict(observation='a',control='f')
        self.assertFalse(g.before('desktop_click',click))
        g.record('desktop_click',click,dict(ok=True,after=dict(view,observation='b')))
        for hit in (dict(control='f'),dict(x=15,y=18)):
            self.assertIn('SVG',g.before('desktop_click',dict(observation='b',**hit)))
        self.assertFalse(g.before('desktop_click',click))
        self.assertFalse(g.before('desktop_click',dict(observation='b',control='b')))
        self.assertFalse(g.before('desktop_press',dict(observation='b',key='Escape')))
        for label in ('All (*.*)','Unknown','Vector (*.svg)'):
            new=dict(selector,choice_labels=selector['choice_labels']+[label])
            after=dict(view,format_choices=_format_choices([new]),observation='next')
            g.record('desktop_observe',{},after)
            self.assertNotIn('goal_check',after)
            self.assertFalse(g.before('desktop_click',dict(observation='next',control='f')))
        self.assertFalse(DesktopGoal('Export my drawing into JPEG.')._unavailable_selector(view))

    def test_disabled_matching_value_does_not_confirm_an_active_bound(self):
        goal=DesktopGoal('Set the maximum rate to 90%')
        control=dict(role='Slider',label='Maximum rate',value='90',disabled=True)
        view=dict(window='w',observation='x',ok=True,focused=True,controls=[control],
                  visible_text=dict(text='Maximum rate: 90%'))
        goal.record('desktop_observe',{},view)
        self.assertTrue(goal.pending())
        self.assertIn('Disabled',view['goal_check'])
        control.pop('disabled')
        goal.record('desktop_observe',{},dict(view,observation='y'))
        self.assertFalse(goal.pending())

    def test_navigation_suggestion_is_grounded_in_current_visible_choices(self):
        goal=DesktopGoal('Set the maximum rate to 90%')
        option=dict(role='RadioButton',label='Compact',control='c',actions=['invoke'],y=288,height=10,value='On')
        other=dict(option,label='Expanded',control='e',value='Off')
        view=dict(window='w',parent_window='p',height=300,focused=True,observation='o',ok=True)
        for extra,present in [({},True),({'disabled':True},False),({'y':44},False),({'actions':[]},False)]:
            result=dict(view,controls=[option,dict(other,**extra)])
            goal.record('desktop_observe',{},result)
            self.assertEqual('Expanded' in result['goal_check'],present)

    def test_inactive_value_is_not_a_reason_to_save_a_dialog(self):
        goal=DesktopGoal('Set the maximum rate to 90%')
        option=dict(role='RadioButton',label='Compact',control='c',actions=['invoke'],y=288,height=10,value='On')
        view=dict(window='w',parent_window='p',height=300,focused=True,observation='o',ok=True,
                  controls=[option,dict(option,label='Expanded',control='e',value='Off'),
                            dict(role='Slider',disabled=True,label='',value='90'),
                            dict(role='Button',control='s',label='Save Enter',actions=['invoke'])])
        goal.record('desktop_observe',{},view)
        save=dict(observation='o',control='s',action='invoke')
        self.assertIn('Expanded',goal.before('desktop_control',save))
        self.assertIsNone(goal.before('desktop_control',save))
        self.assertTrue(goal.pending())
        goal.record('desktop_control',dict(action='set_value'),dict(ok=True,after=dict(view,
                    controls=[dict(role='Edit',label='Maximum rate',value='90')])))
        self.assertFalse(goal.pending())

    def test_escape_closing_dropdown_vs_cancelling_the_dialog(self):
        g=DesktopGoal('Export my drawing into an image.')
        chooser=dict(window='child',parent_window='editor',format_choices={'available':['tif','bmp']},
                     observation='x',focused=True)
        editor=dict(window='editor',observation='y',focused=True)
        g.record('desktop_observe',{},dict(chooser,ok=True))
        g.record('desktop_press',dict(key='Escape'),dict(input_window_id='child',ok=True,after=chooser))
        self.assertFalse(g.pending())
        g.record('desktop_press',dict(key='Escape'),dict(input_window_id='child',ok=True,after=editor))
        self.assertTrue(g.pending())
        g.record('desktop_observe',{},dict(chooser,ok=True))
        g.record('desktop_click',{},dict(input_window_id='child',target_control={'label':'Export'},ok=True,after=editor))
        self.assertFalse(g.pending())

    def test_fixed_format_picker_supersedes_cancel_only_on_confirmed_return(self):
        for variant in ('ok', 'wrong_dialog', 'other_doc', 'inactive', 'error', 'cancel', 'prompt', 'unchanged'):
            with self.subTest(variant=variant):
                g=DesktopGoal('Export my image as PNG.')
                doc=dict(window='document',observation='a',focused=True)
                g.record('desktop_observe',{},dict(ok=True,window='as',observation='b',
                         parent_window='document',format_choices=dict(available=['jpeg'])))
                g.record('desktop_press',dict(key='esc'),dict(ok=True,input_window_id='as',after=doc))
                self.assertTrue(g.pending())
                parent='second' if variant=='other_doc' else 'document'
                picker=dict(window='fixed',parent_window=parent,observation='c',focused=True,ok=True,
                            controls=[dict(control='1',role='Pane',label='File name:',x=1,y=10,width=50,height=12),
                                      dict(control='2',role='Pane',label='Save',x=3,y=40,width=20,height=12)])
                g.record('desktop_observe',{},picker)
                self.assertTrue(g.pending())
                after=dict(doc,window=parent,focused=variant!='inactive')
                if variant=='prompt':
                    after['related_windows']=[dict(window='overwrite',focused=True)]
                if variant=='unchanged':
                    after=picker
                g.record('desktop_click',dict(control='2',observation='c'),
                         dict(ok=variant!='error',input_window_id='wrong' if variant=='wrong_dialog' else 'fixed',
                              target_control=dict(label='Cancel' if variant=='cancel' else 'Save'),after=after))
                self.assertEqual(bool(g.pending()),variant!='ok')

    def test_requested_width_takes_precedence_over_consistent_but_wrong_width(self):
        for size in ('six digits', '6-digit codes'):
            g=DesktopGoal(f"Pad the 'Source' column with leading zeros to {size} in the 'Target' column")
            cols={'A':dict(header='Source',samples=['4','11'],populated_below=2),
                  'B':dict(header='Target',samples=['0004','0011'],populated_below=2)}
            view=dict(ok=True,window='a',observation='1',visible_grid=dict(columns=cols,address='A1'))
            g.record('desktop_observe',{},view)
            self.assertTrue(g.pending())
            cols['B']['samples']=['000004','000011']
            g.record('desktop_observe',{},view)
            self.assertFalse(g.pending())

    def test_undo_cycle_with_blinking_caret(self):
        from mana.agent.observations import DesktopCycles
        for history,expected in [(('one','two','one','two'),True),(('one','two','three','four'),False)]:
            cycles=DesktopCycles()
            for i,value in enumerate(history):
                edit=dict(role='Edit',control='f',value=value,actions=['set_value'])
                view=dict(title='document',window='w',observation=str(i+1),focused=True,
                          screen_digest='blink'+str(i),focused_control=edit)
                cycles.record('desktop_press',dict(key='Ctrl+Z',observation=str(i)),dict(ok=True,after=view))
            self.assertEqual(cycles.blocked('desktop_press',dict(key='Ctrl+Z',observation='4')),expected)
            self.assertFalse(cycles.blocked('desktop_press',dict(key='Escape',observation='4')))

    def test_range_entry_is_not_yet_a_grid_selection(self):
        g=DesktopGoal('Copy "Price" column into "Cost" column')
        cols={'E':dict(header='Price',samples=['83','5'],populated_below=2),
              'H':dict(header='Cost',samples=['',''],populated_below=0)}
        grid=dict(columns=cols,address='H3:H5',address_control='name',address_editing=True)
        r=dict(window='x',observation='f',visible_grid=grid,focused_control=dict(control='name'))
        receipt=dict(ok=True,after=r,field_entry=dict(state='value_confirmed'))
        g.record('desktop_control',{},receipt)
        self.assertTrue(receipt['field_entry']['selection_pending'])
        for key in ['Ctrl+V','ctrl+shift+end','Ctrl+D']:
            self.assertIn('address field',g.before('desktop_press',dict(key=key,observation='f')))
        self.assertFalse(g.before('desktop_press',dict(key='Enter',observation='f')))
        g.record('desktop_observe',{},dict(r,ok=True,observation='g',focused_control=dict(control='grid')))
        self.assertFalse(g.before('desktop_press',dict(key='Ctrl+D',observation='g')))

    def test_named_save_resolves_only_rejected_window_discovery(self):
        def run(*,task='Create and save the file "record.md".',label='保存(S)',target='record.md',
                denied=True, child='dialog', blocked=False):
            c = Completion(task)
            c.record('desktop_focus',dict(window='unrelated'),dict(ok=False,approval_denied=denied))
            def frame(window,**kw):
                return dict(window=window,observation='frame',focused=True,**kw)
            change=dict(ok=True,changed_fields=['text'],text_entry=dict(state='visible_text_contains_input'))
            c.record('desktop_type',dict(text='Body'),dict(change,after=frame('doc')))
            c=Completion(task,c.checkpoint())
            c.record('desktop_type',dict(text='record.md'),dict(change,after=frame('dialog',parent_window='doc')))
            related=[dict(window='overwrite',focused=True)] if blocked else []
            c.record('desktop_click',{},dict(ok=True,input_window_id=child,target_control=dict(label=label),
                    after=frame('doc',title=target+' — Text',related_windows=related)))
            return c
        c=run()
        self.assertIn('desktop_save',c.actions)
        self.assertNotIn('desktop_focus:unrelated',c.unresolved)
        for params in [dict(label='Save As…'),dict(target='*record.md'),dict(target='record.md.bak'),
                       dict(child='other'),dict(denied=False),dict(blocked=True),
                       dict(task='Focus both windows and save "record.md".')]:
            self.assertIn('desktop_focus:unrelated',run(**params).unresolved)

    def test_limit_and_start_are_distinct(self):
        c = Completion("Set maximum brightness to 45%.")
        r = dict(ok=True,window='x',observation='z',controls=[
            dict(role='CheckBox',control='u',label='Default brightness',value='On'),
            dict(role='Slider',control='v',label='Current brightness',value='45%'),
            dict(role='Slider',control='w',label='Maximum brightness',value='55%')])
        c.record('desktop_observe',{'window':'x'},r)
        self.assertTrue(c.correction_error('desktop_click',dict(observation='z',control='u')))
        self.assertFalse(c.correction_error('desktop_click',dict(observation='z',control='w')))
        self.assertTrue(c.desktop_goal.pending())
        c.record('desktop_click',dict(observation='z',control='v'),dict(ok=True,after=r))
        status, errors = c.remaining([],answer='done')
        self.assertEqual(status,'incomplete')
        self.assertTrue(any('maximum brightness' in s for s in errors))
        r['controls'][2]['value']='45%'
        c.record('desktop_observe',dict(window='x'),r)
        self.assertFalse(c.desktop_goal.pending())
        self.assertFalse(Completion(c.task,c.checkpoint()).desktop_goal.pending())
        self.assertTrue(Completion('Set maximum brightness to 88%.',c.checkpoint()).desktop_goal.pending())
        c.record('desktop_press',dict(key='Esc'),dict(ok=True,after=r))
        self.assertTrue(c.desktop_goal.pending())

    def test_scoped_minimum(self):
        g=DesktopGoal('将最小亮度设为15%')
        for label,ok in [('最大亮度',False),('最小亮度',True)]:
            g.record('desktop_observe',{},dict(ok=True,window='x',observation='y',
                controls=[dict(role='Edit',label=label,value='15')]))
            self.assertEqual(not g.pending(),ok)

    def test_stale_modal_and_wrong_quantity(self):
        g=DesktopGoal('Change the max brightness to 25%')
        r=dict(ok=True,observation='f',window='w',controls=[dict(role='Slider',label='Max brightness',value='25')],
               related_windows=[{'window':'modal','focused':True}])
        g.record('desktop_observe',{},r)
        self.assertTrue(g.pending())
        r['related_windows']=[]
        r['controls'][0]['label']='Max width'
        g.record('desktop_observe',{},r)
        self.assertTrue(g.pending())

    def test_wrong_column_empty_column_bad_samples(self):
        g=DesktopGoal("Pad the 'Account' column with leading zeros into the 'Result' column.")
        cols={'E':dict(header='Account',samples=['83','5'],populated_below=2),
              'H':dict(header='Result',samples=['',''],populated_below=0)}
        r=dict(window='x',observation='f',ok=True,visible_grid=dict(columns=cols,address='E4',address_control='a'))
        g.record('desktop_observe',{},r)
        self.assertTrue(g.pending())
        self.assertTrue(g.before('desktop_type',dict(observation='f',text='=E4')))
        self.assertTrue(g.before('desktop_type',dict(observation='f',text='H4',submit=True)))
        r['focused_control']=dict(control='a',role='Edit')
        self.assertFalse(g.before('desktop_type',dict(observation='f',text='H4',submit=True)))
        cols['H'].update(populated_below=2,samples=['00084','00005'])
        g.record('desktop_observe',{},r)
        self.assertTrue(g.pending())
        cols['H']['samples'][0]='00083'
        g.record('desktop_observe',{},r)
        self.assertFalse(g.pending())
        g.record('desktop_press',dict(key='Ctrl+Z'),dict(ok=True,after=dict(window='x',observation='t')))
        self.assertTrue(g.pending())

    def test_blank_is_not_a_grid(self):
        from PIL import Image
        self.assertIsNone(_grid(Image.new('L',(500,500),230),dict(value='A1')))

    def test_mnemonics_not_app_switching(self):
        self.assertEqual(shortcut('alt+f'),'Alt+F')
        with self.assertRaises(ValueError):
            shortcut('alt+tab')
        with self.assertRaises(ValueError):
            shortcut('alt+f4')

    @unittest.skipUnless(os.name=='nt','Win32 owner chain')
    def test_untitled_popup_owner_chain_must_be_same_process_and_visible(self):
        from mana.agent import desktop_windows as w
        pids={2:8,3:8,4:8}
        owners={2:3,3:4}
        gui=SimpleNamespace(IsWindowVisible=lambda h:True,
            GetWindowLong=lambda h,i:w.win32con.WS_POPUP if i==w.win32con.GWL_STYLE else 0,
            GetWindowText=lambda h:'Doc' if h==4 else '',GetWindow=lambda h,k:owners[h])
        with patch.object(w,'win32gui',gui),patch.object(w.win32process,'GetWindowThreadProcessId',lambda h:(1,pids[h])):
            title=w.WindowsDesktop.popup_title
            self.assertEqual(title(3),'Popup in Doc')
            self.assertEqual(title(2),'Nested popup (level 2) in Doc')
            pids[3]=9
            self.assertFalse(title(2))
            pids[3]=8
            owners[3]=2
            self.assertFalse(title(2))
            owners[3]=4
            gui.IsWindowVisible=lambda h:h!=3
            self.assertFalse(title(2))

    @unittest.skipUnless(os.name=='nt','Win32 owner chain')
    def test_transient_popup_requires_live_same_gui_thread_capture(self):
        from mana.agent import desktop_windows as w
        for variant in ('ok','other_thread','other_process','released','transparent',
                        'disabled','hidden','other_active','foreground_changed','owned','ordinary'):
            with self.subTest(variant=variant):
                extended=w.win32con.WS_EX_TOOLWINDOW
                if variant=='transparent':
                    extended|=w.win32con.WS_EX_TRANSPARENT
                if variant=='ordinary':
                    extended=0
                gui=SimpleNamespace(GetForegroundWindow=lambda:1 if variant!='foreground_changed' else 3,
                    IsWindowVisible=lambda h:variant!='hidden',IsWindowEnabled=lambda h:variant!='disabled',
                    GetWindow=lambda h,k:3 if variant=='owned' else 0,
                    GetWindowLong=lambda h,i:w.win32con.WS_POPUP if i==w.win32con.GWL_STYLE else extended)
                def ident(h):
                    return (10+int(h==2 and variant=='other_thread'),40+int(h==2 and variant=='other_process'))
                def query(thread,ptr):
                    ptr._obj.active=3 if variant=='other_active' else 1
                    ptr._obj.capture=0 if variant=='released' else 2
                    return thread==10
                with patch.object(w,'win32gui',gui), patch.object(w,'USER',SimpleNamespace(GetGUIThreadInfo=query)), \
                        patch.object(w.win32process,'GetWindowThreadProcessId',ident):
                    self.assertEqual(w.WindowsDesktop._captured_popup(2,1),variant=='ok')

    @unittest.skipUnless(os.name=='nt','Win32 owner chain')
    def test_owner_chain_not_just_popup_style(self):
        from mana.agent import desktop_windows as w
        pids={2:8,3:8,4:8}
        gui=SimpleNamespace(GetForegroundWindow=lambda:4,IsWindowVisible=lambda h:True,IsWindowEnabled=lambda h:True,
            GetWindowLong=lambda h,index:w.win32con.WS_POPUP if index==w.win32con.GWL_STYLE else 0,
            GetWindowText=lambda h:'',GetWindow=lambda h,key:h+1)
        engine=w.WindowsDesktop()
        with patch.object(w,'win32gui',gui),patch.object(engine,'identity',lambda h:((1,pids[h]),'')):
            self.assertTrue(engine.pointer_active(2))
            pids[3]=6
            self.assertFalse(engine.pointer_active(2))
            pids[3]=8
            gui.GetWindowText=lambda h:'Document'
            self.assertFalse(engine.pointer_active(2))

