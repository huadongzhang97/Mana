"""Task outcomes must survive changes of wording and a fresh observation ID."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from mana.agent.completion import Completion
from mana.agent.desktop_tools import definitions
from mana.agent.observations import DesktopCycles
from mana.agent.runtime import run_task
from mana.agent.tools import WorkspaceTools


def view(step, digest, window='w'):
    return dict(window=window, observation=f'v{step}', title='Panel', focused=True,
                screen_digest=digest, controls=[])


class OutcomeTests(unittest.TestCase):
    def test_drag_without_visual_change_survives_save_but_not_corrected_gesture(self):
        c=Completion('Draw an outline in the selected window.')
        def drag(pixels,window):
            c.record('desktop_drag',{},dict(ok=True,drag_region_change=dict(changed_pixels=pixels),
                                             after=view(1,'changed',window)))
        drag(0,'w')
        c=Completion(c.task,c.checkpoint())
        c.record('desktop_press',dict(key='Ctrl+S'),dict(ok=True,after=view(2,'saved')))
        drag(22,'other')
        self.assertTrue(any('drag' in k for k in c.remaining([],answer='Done.')[1]))
        drag(45,'w')
        self.assertFalse(c.remaining([],answer='Done.')[1])
        c=Completion('Select a folder in the panel.')
        drag(0,'w')
        self.assertFalse(c.desktop_goal.pending())

    def test_empty_search_is_not_a_deletion_receipt(self):
        c=Completion('Remove all matching records in this window.')
        c.record('desktop_control',dict(action='set_value'),dict(ok=True,after=view(2,'search')))
        g=Completion(c.task,c.checkpoint()).desktop_goal
        self.assertTrue(g.unverified_absence('There are no matching records.'))
        self.assertTrue(g.unverified_absence('没有找到匹配的内容。'))
        self.assertFalse(g.unverified_absence('The records are visible.'))
        g.record('desktop_click',{},dict(ok=True,target_control=dict(label='Remove'),after=view(3,'changed')))
        self.assertFalse(g.unverified_absence('There are no remaining records.'))
        self.assertFalse(Completion('Search the records.').desktop_goal.unverified_absence('No results.'))

    def desktop_reply(self, final, cached=False, remote=False, pending=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/'run'
            out.mkdir()
            tools=WorkspaceTools(root,out)
            tools.definitions=definitions(False)
            if pending:
                tools.plan=[dict(status='completed',step='Identify panel'),
                            dict(status='in_progress',step='Check view')]
            calls=[]
            def execute(call):
                calls.append(call)
                state=dict(view(len(calls),str(len(calls))),options=dict(window='w'))
                tools._desktop_state=state
                return dict(ok=True,changed_fields=['controls'],after=state)
            tools.execute=execute
            def frame(text):
                return dict(text=text,output_includes_eos=True,finish_reason='eos',output_tokens=20)
            tool='<tool_call>{"name":"desktop_click","arguments":{"x":10,"y":20,"observation":"v1"}}</tool_call>'
            engine=Mock(spec=['generate_tools'])
            engine.generate_tools.side_effect=[frame(tool),frame(tool),frame(tool if final is None else final)]
            result=run_task(engine,dict(task='Change the view in this window.',max_tokens=256,
                                        max_steps=3,subagents_enabled=False,
                                        model=dict(external_api=remote,settings=dict(prefix_cache=cached))),tools,out)
            self.assertEqual(len(calls),2)
            self.assertTrue(engine.generate_tools.call_args_list[1].args[2])
            if pending:
                msg=engine.generate_tools.call_args_list[1].args[0]
                self.assertTrue(any('Check view' in m.get('content','') and 'update_plan' in m.get('content','')
                                    and 'Identify panel' not in m.get('content','') for m in msg))
            expected=engine.generate_tools.call_args_list[1].args[2] if cached and not remote else []
            self.assertEqual(engine.generate_tools.call_args.args[2],expected)
            self.assertEqual(result['steps'],3)
            return result

    def test_open_plan_is_flagged_before_last_turn_and_not_silently_promoted(self):
        result=self.desktop_reply('I changed the view.',cached=True,pending=True)
        self.assertEqual(result['status'],'incomplete')
        self.assertIn('Check view',result['error'])
        self.assertNotIn('Identify panel',result['error'])
        self.assertFalse(result['final_answer'])

    def test_cached_desktop_closeout_keeps_the_prompt_but_never_sends_input(self):
        self.assertEqual(self.desktop_reply('I changed the view.',cached=True)['status'],'completed')
        for remote in (True,False):
            self.assertEqual(self.desktop_reply(None,cached=True,remote=remote)['status'],'step_limit')

    def test_terminal_desktop_turn_can_close_a_verified_change(self):
        r=self.desktop_reply('I changed the view.')
        self.assertEqual((r['status'],r['final_answer']),('completed','I changed the view.'))

    def test_terminal_desktop_turn_delivers_a_blocker_without_claiming_success(self):
        for message in ['BLOCKED\nThe external source is missing.', 'BLOCKED\r\n无法获取输入。',
                        'I could not automatically adjust the view.', '无法自动调整显示。']:
            r=self.desktop_reply(message)
            self.assertEqual((r['status'],r['final_answer']),('incomplete',''))
            self.assertEqual(r['error'],message.splitlines()[-1])

    def test_terminal_desktop_turn_rejects_unexecuted_tool_proposals(self):
        r=self.desktop_reply(None)
        self.assertEqual(r['status'],'step_limit')
        self.assertTrue(r['error'])
        self.assertFalse(r['final_answer'])

    def test_declared_failure_after_successful_input(self):
        c = Completion('Change the theme in this window.')
        c.record('desktop_click', {}, dict(ok=True, after=view(1,'a')))
        for text in ('I am unable to change the theme.', 'I could not complete the requested action.',
                     'The panel was locked, so I was unable to change the theme. You can do it manually.',
                     'That dialog closed, therefore I could not export the file.',
                     '对话框打不开，所以我无法更改主题。',
                     '我没能完成修改。', '我无法更改这个设置。', '操作失败。'):
            with self.subTest(text=text):
                self.assertTrue(c.remaining([], answer=text)[1])
        self.assertFalse(c.remaining([],answer='I could not change it at first. I then changed it successfully.')[1])
        self.assertFalse(c.remaining([],answer='It was locked, so I could not export at first. I then exported it.')[1])

    def test_quoted_examples_are_not_outcomes(self):
        for task, text in [('Explain this error.', 'I cannot complete this action.'),
                           ('Translate this message.', '我无法完成操作。'),
                           ('Read the message.', '> I cannot complete the change.'),
                           ('Summarize this.', 'The log says "I could not complete the task."')]:
            self.assertFalse(Completion(task).remaining([],answer=text)[1])

    def test_tool_discovery_is_not_a_receipt(self):
        c=Completion('Enable notifications in the application.')
        c.record('search_tools',{},dict(ok=True))
        c.record('update_plan',{},dict(ok=True))
        c.record('desktop_focus',{},dict(ok=True))
        self.assertTrue(c.remaining([],answer='Done.')[1])
        c.record('desktop_click',{},dict(ok=True,after=view(1,'b')))
        self.assertFalse(Completion(c.task,c.checkpoint()).remaining([],answer='Done.')[1])

    def test_no_action_replies(self):
        for text in ('Done. I completed the requested action.', 'I could not complete the action.', '已完成修改。'):
            self.assertTrue(Completion('Change the font.').remaining([],answer=text)[1])
        self.assertFalse(Completion('How do I change the font?').remaining([],answer='Open preferences.')[1])

    @staticmethod
    def detect(states, windows=None, jitter=0):
        detector=DesktopCycles()
        periods=[]
        for i,s in enumerate(states,1):
            pt = [10, 85, 120][(i-1)%3] + (jitter if i>3 else 0)
            period=detector.record('desktop_click',dict(x=pt,y=21,observation=f'v{i-1}'),
                                   dict(ok=True,after=view(i,s,windows[i-1] if windows else 'w')))
            if period:periods.append(period)
        return detector,periods

    def test_repeated_three_step_cycle_with_one_transient_frame(self):
        d,periods=self.detect('ABCAXC',jitter=4)
        self.assertEqual(periods,[3])
        self.assertFalse(d.blocked('desktop_click',dict(observation='v3',x=10,y=21)))
        self.assertFalse(d.blocked('desktop_click',dict(observation='v6',x=65,y=21)))
        self.assertTrue(d.blocked('desktop_click',dict(observation='v6',x=10,y=21)))
        d.record('desktop_observe',{},dict(ok=True,**view(7,'C')))
        self.assertTrue(d.blocked('desktop_click',dict(observation='v7',x=10,y=21)))
        d.record('desktop_observe',{},dict(ok=True,**view(8,'changed')))
        self.assertFalse(d.blocked('desktop_click',dict(observation='v8',x=10,y=21)))

    def test_real_progress_window_switch_or_different_input(self):
        self.assertFalse(self.detect('ABCDEFABC')[1])
        self.assertFalse(self.detect('ABCABC',windows='111222')[1])
        self.assertFalse(self.detect('ABCABC',jitter=50)[1])
        d,_=self.detect('ABCABC')
        d.reset()
        self.assertFalse(d.blocked('desktop_click',dict(observation='v6',x=10,y=21)))

    def test_recreated_popup_protects_only_against_dismissive_focus(self):
        d=DesktopCycles()
        for i in range(3):
            popup=dict(window=f'pop{i}',title='Choices',focused=False)
            opening=dict(view(3*i+1,'owner'),related_windows=[popup])
            d.record('desktop_click',dict(observation=f'v{3*i}',control='button'),dict(ok=True,after=opening))
            d.record('desktop_observe',{},dict(opening,ok=True,observation=f'v{3*i+2}'))
            attempt=dict(window=popup['window'])
            self.assertFalse(d.blocked('desktop_observe',attempt))
            self.assertFalse(d.blocked('desktop_focus',dict(window='other')))
            self.assertEqual(d.blocked('desktop_focus',attempt),i==2)
            if i<2:
                period=d.record('desktop_focus',attempt,dict(ok=False,target_window_id=popup['window'],
                                 after=dict(view(3*i+3,'owner'),related_windows=[])))
                self.assertEqual(period,2 if i==1 else None)
        d.record('desktop_observe',{},dict(ok=True,**view(10,'choice',popup['window'])))
        self.assertFalse(d.blocked('desktop_focus',attempt))

    def test_distinct_parent_states_do_not_block_new_popup(self):
        d=DesktopCycles()
        for i in range(4):
            popup=dict(window=f'p{i}',title='Choices',focused=False)
            opening=dict(view(i,'owner'+str(i)),related_windows=[popup])
            d.record('desktop_click',dict(observation=f'v{i}',control='button'),dict(ok=True,after=opening))
            self.assertFalse(d.blocked('desktop_focus',dict(window=popup['window'])))
            self.assertIsNone(d.record('desktop_focus',{},dict(ok=False,target_window_id=popup['window'],
                                                            after=view(i+1,'owner'+str(i)))))

    def test_closed_popup_does_not_leave_permanent_focus_requirement(self):
        c=Completion('Change the selected option in this window.')
        c.record('desktop_focus',dict(window='old'),dict(ok=False,target_window_id='old',
                 popup_dismissed=True,after=view(1,'parent')))
        self.assertTrue(c.remaining([],answer='Done.')[1])
        c.record('desktop_observe',{},dict(view(2,'parent'),ok=True))
        self.assertTrue(c.remaining([],answer='Done.')[1])
        c.record('desktop_click',{},dict(ok=True,input_window_id='new',changed_fields=['controls'],
                 after=view(3,'updated')))
        self.assertFalse(c.remaining([],answer='Done.')[1])

    def test_different_route_can_clear_the_stall(self):
        c=Completion('Change a setting in this window.')
        c.record('desktop_click',{},dict(ok=True,desktop_cycle=3,after=view(2,'x')))
        self.assertTrue(c.remaining([],answer='Done.')[1])
        c.record('desktop_click',{},dict(ok=True,changed_fields=['controls'],after=view(3,'y')))
        self.assertFalse(c.remaining([],answer='Done.')[1])

    def test_runtime_suppresses_repeated_inputs_before_delivery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/'run'
            out.mkdir()
            tools=WorkspaceTools(root,out)
            tools.definitions=definitions(False)
            calls=[]
            def execute(call):
                calls.append(call)
                n=len(calls)
                return dict(ok=True,changed_fields=['controls'],after=view(n,'ABC'[(n-1)%3]))
            tools.execute=execute
            def frame(n):
                args=dict(x=[10,85,120][(n-1)%3],y=21,observation=f'v{min(n-1,6)}')
                text='<tool_call>'+json.dumps(dict(name='desktop_click',arguments=args))+'</tool_call>'
                return dict(text=text,output_includes_eos=True,finish_reason='eos',output_tokens=30)
            engine=Mock(spec=['generate_tools'])
            engine.generate_tools.side_effect=[frame(i) for i in [1,2,3,4,5,6,7,7]]
            result=run_task(engine,dict(task='Change the view in this window.',max_tokens=256,
                                        max_steps=10,subagents_enabled=False),tools,out)
            self.assertEqual(result['status'],'incomplete',result.get('error'))
            self.assertEqual(len(calls),6)
            self.assertEqual(result['steps'],8)
