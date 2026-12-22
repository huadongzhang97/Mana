import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw
from mana.agent.completion import Completion
from mana.agent.deliverables import workbook_delivery
from mana.agent.observations import ReadProgress
from mana.agent.screen_regions import solid_regions
from mana.platform.chat_tools import available_routes, requests_navigation


class ReceiptGroundingTests(unittest.TestCase):
    def test_local_lookup_still_requires_evidence_for_short_replies(self):
        for task in ('从工作区 reports 的资料里查出最终版本，只给我编号。',
                     'Read the latest note in my workspace. Only return the date.',
                     '请帮我查看工作区的周报，只输出日期。'):
            self.assertTrue(requests_navigation(task,available_routes({})))
            self.assertFalse(requests_navigation(task,[]))
            check=Completion(task)
            for tool,result in [('list_files',dict(ok=True,entries=[])),
                                ('read_file',dict(ok=False,approval_denied=True)),
                                ('read_file',dict(ok=True,skipped=True))]:
                check.record(tool,dict(path='reports/summary.md'),result)
                self.assertTrue(check.remaining([],answer='v123')[1])
            check=Completion(task)
            check.record('read_file',dict(path='summary.md'),dict(ok=True,path='summary.md',content='v123'))
            self.assertFalse(check.remaining([],answer='v123')[1])

    def test_local_lookup_does_not_read_for_pasted_or_hypothetical_tasks(self):
        from mana.agent.deliverables import workspace_lookup
        for task in ('解释如何在工作区查看文件', '不要读取工作区文档，只给我示例。',
                     '从工作区文件查出日期，但不用访问本地文件', 'How can I read a file in the workspace?',
                     'Quote this paragraph:\n\nRead a file in my workspace.',
                     '在工作区保存本周资料.json','Check two windows and save notes.json in the workspace.'):
            self.assertFalse(workspace_lookup(task),task)

    def test_single_revision_constraint_is_conditional_and_agnostic_to_entity_names(self):
        from mana.agent.deliverables import version_conflict
        rows=[dict(sku='P-28',version=4,price=37),dict(sku='P-28',version=6,price=42)]
        task='Keep only the latest version of each item.'
        self.assertIn('Rows 1 and 2',version_conflict(task, dict(records=rows)))
        self.assertIsNone(version_conflict('Keep all versions and mark the latest version of each item.',rows))
        self.assertIsNone(version_conflict('Export a price list.',rows))
        self.assertIsNone(version_conflict(task,[rows[0],dict(rows[1],sku='P-29')]))
        self.assertIsNone(version_conflict(task,[rows[0],dict(rows[1],version=4)]))

    def test_reading_uses_a_small_discoverable_catalog_until_guidance_changes(self):
        from mana.agent.tool_catalog import ToolCatalog, DESKTOP
        from mana.agent.protocol import function
        names=DESKTOP|{'list_files','read_file','create_file','replace_text','update_plan'}
        defs=[function(n,n,{},[]) for n in sorted(names | {'tool_'+str(i) for i in range(40)})]
        task='Compare the two desktop windows. Save prices.json in the workspace.'
        catalog=ToolCatalog(defs,task=task)
        transcript=[dict(role='assistant',tool_calls=[dict(function=dict(name='desktop_observe'))])]
        def visible(c):return {d['function']['name'] for d in c.visible(transcript)}
        self.assertEqual(catalog.screen_outputs,['prices.json'])
        self.assertTrue({'create_file','desktop_observe','desktop_windows','search_tools'}<=visible(catalog))
        self.assertFalse({'desktop_type','desktop_click','list_files'} & visible(catalog))
        self.assertIn('desktop_type',catalog.search('desktop_type')['newly_available'])
        self.assertIn('desktop_type',visible(catalog))
        self.assertTrue(DESKTOP<=visible(ToolCatalog(defs,task='Inspect the desktop window and click Save.')))
        self.assertTrue(DESKTOP<=visible(ToolCatalog(defs,task=task,mode='full')))
        transcript.append(dict(role='user',mana_guidance_id='new',content='Now edit the document'))
        self.assertTrue(DESKTOP<=visible(catalog))
        self.assertFalse(catalog.screen_outputs)

    def test_capture_is_not_a_delivery_and_workspace_edits_are_retained(self):
        from types import SimpleNamespace
        from mana.agent.context import sync_task_state
        tools=SimpleNamespace(artifacts=[dict(name='p.png',display_name='screen.png',observation_capture=True)],
            _desktop_state=dict(options=dict(window='one'),observation='view'),
            catalog=SimpleNamespace(screen_outputs=['saved.txt','pending.csv']),
            changes=[dict(status='applied',path='saved.txt'),dict(status='prepared',path='pending.csv')])
        with tempfile.TemporaryDirectory() as tmp:
            sync_task_state([],tools,Path(tmp))
            state=json.loads((Path(tmp)/'task-state.json').read_bytes())
        self.assertNotIn('already_attached',state)
        self.assertEqual([item['written_this_task'] for item in state['workspace_outputs']],[True,False])

    def test_unknown_window_lookup_recovers_only_for_reads_after_fresh_content(self):
        task='Inspect the desktop windows and compare their labels.'
        missing=dict(ok=False,invalid_desktop_target=True)
        fresh=dict(ok=True,window='valid',observation='current',controls=[dict(label='ABC')])
        def attempt(t,bad):
            c=Completion(t)
            c.record('desktop_focus',dict(window='12345'),bad)
            self.assertTrue(c.unresolved)
            c=Completion(c.task,c.checkpoint())
            c.record('desktop_windows',{},dict(ok=True,windows=[]))
            c.record('desktop_observe',dict(window='valid'),dict(fresh,controls=[]))
            self.assertTrue(c.unresolved)
            c.record('desktop_observe',dict(window='valid'),fresh)
            return c.unresolved
        self.assertFalse(attempt(task,missing))
        for other in (' Focus the window.', ' Click the button.', ' Read window 12345.'):
            self.assertTrue(attempt(task+other,missing))
        for bad in [dict(ok=False),dict(missing,approval_denied=True),
                    dict(missing,target_window_id='12345'),dict(missing,after=fresh)]:
            self.assertTrue(attempt(task,bad))

    def test_json_delivery_must_agree_with_stated_total(self):
        from mana.agent.tools import WorkspaceTools
        from mana.agent.deliverables import workspace_delivery
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'costs.json'
            task='Save costs.json in the workspace and report the total.'
            tools=WorkspaceTools(Path(tmp),Path(tmp)/'logs')
            path.write_text('{"grand_total":1040.50}',encoding='utf8')
            self.assertFalse(workspace_delivery(task,tools,answer='Total cost: 1,040.50.'))
            self.assertTrue(workspace_delivery(task,tools,answer='Total cost: 1,040.51.'))
            self.assertTrue(workspace_delivery(task,tools,answer='合计费用 **800** 元。'))
            self.assertFalse(workspace_delivery(task,tools,answer='ID 12, batch 40'))
            path.write_text('{"grand_total":12,"total_items":5}',encoding='utf8')
            self.assertFalse(workspace_delivery(task,tools,answer='Total: 5'))
            path.write_text('{"cost":42,"cost":99}',encoding='utf8')
            self.assertTrue(workspace_delivery(task,tools,answer='Total: 99'))

    def test_unchanged_successful_test_is_progress_again_after_an_edit(self):
        progress=ReadProgress()
        def run(i):
            return progress.record(i,'run_command',{'name':'test'},
                dict(ok=True,exit_code=0,status='completed',output='pass',elapsed=i))
        self.assertEqual(run(1),0)
        self.assertEqual(run(2),1)
        progress.record(3,'replace_text',{},dict(ok=True))
        self.assertEqual(run(4),0)

    def test_written_paths_and_test_result_survive_context_turnover(self):
        from mana.agent.context import sync_task_state
        from types import SimpleNamespace
        tools=SimpleNamespace(changes=[dict(status='applied',path='example.html'),
                                       dict(status='prepared',path='unfinished.js')])
        with tempfile.TemporaryDirectory() as d:
            rows=sync_task_state([],tools,Path(d),tests_passed=True)
            self.assertIn('example.html',rows[0]['content'])
            self.assertNotIn('unfinished.js',rows[0]['content'])
            self.assertFalse(sync_task_state(rows,tools,Path(d),tests_passed=False))

    def test_document_delivery_resolves_only_rejected_text_placeholder(self):
        task = 'Create and attach costs.xlsx.'
        c = Completion(task)
        args = dict(path='costs.xlsx',content='placeholder')
        bad = dict(ok=False,unsupported_document_format=True)
        c.record('create_file',args,bad)
        self.assertTrue(c.remaining([])[1])
        item=dict(display_name='costs.xlsx',name='file-test.xlsx',bytes=5000)
        for other in [dict(item,display_name='other.xlsx'),dict(item,bytes=0),{}]:
            c.record('create_document',{},dict(ok=True,artifact=other))
            self.assertTrue(c.remaining([])[1])
        c.record('create_document',{},dict(ok=True,artifact=item))
        self.assertFalse(c.remaining([])[1])
        for t,failure in [(task,dict(ok=False,approval_denied=True)),('Save costs.xlsx in the workspace.',bad)]:
            c=Completion(t)
            c.record('create_file',args,failure)
            c.record('create_document',{},dict(ok=True,artifact=item))
            self.assertTrue(c.remaining([])[1])

    def test_archived_static_windows_keep_exact_rows_without_stale_actions(self):
        from mana.agent.context import archived_window_text
        def panel(title, call, label):
            return dict(role='tool',name='desktop_observe',tool_call_id=call,
                        content=json.dumps(dict(ok=True,window=title,title=title,
                            text_source='accessibility_labels',controls=[[label,'Text',9,42]])))
        left = panel('Left','a','A-3 = 45.50')
        right = panel('Right','b','A-3 = 41.75')
        history = archived_window_text([left,right],[right])
        self.assertEqual(history,{'Left':dict(title='Left',labels=['A-3 = 45.50'])})
        marker = dict(role='assistant',mana_compaction=True,mana_window_text=history)
        self.assertEqual(len(archived_window_text([marker,right],[])),2)
        self.assertFalse(archived_window_text([marker,panel('Left','c','x'*900)],[]))
        changed=dict(role='tool',name='desktop_click',tool_call_id='d',
                     content=json.dumps(dict(ok=True,after=dict(window='Left'))))
        self.assertFalse(archived_window_text([marker,changed],[]))

    def test_noisy_ocr_does_not_erase_short_static_rows_on_a_second_compaction(self):
        from mana.agent.context import ContextManager, archived_window_text, static_panel
        from mana.agent.state import desktop_model_view
        labels=['Floor 3','Suite 201','A-937 = 16.45']
        view=desktop_model_view(dict(ok=True,title='Building',window='w1',observation='old-control',
            controls=[dict(role='Pane',label=s,x=1,y=i*24,width=160,height=20)
                      for i,s in enumerate(labels)],
            visible_text=dict(blocks=[dict(text='A 93I',x=1,y=48,width=80,height=12)]),
            artifact={'blob':'x'*2500}))
        self.assertIn('visible_text',view)
        self.assertEqual(static_panel(view)['labels'],labels)
        self.assertFalse(static_panel(dict(view,controls_truncated=True)))
        self.assertFalse(static_panel(dict(view,controls=[['OK','Pane',1,1,'a',['click']]])))
        original=dict(role='tool',name='desktop_observe',tool_call_id='one',content=json.dumps(view))
        class Engine:
            def count_tools(self, messages, definitions):
                return sum(len(m['content']) for m in messages)
        rows=[dict(role='system',content=''),dict(role='user',content='compare'),
              dict(role='assistant',content=''),original,
              dict(role='assistant',content=''),dict(role='tool',name='desktop_windows',
              tool_call_id='two',content='New panel')]
        with tempfile.TemporaryDirectory() as tmp:
            manager=ContextManager(Engine(),dict(task='compare',model=dict(settings=dict(context=2200)),
                context_management=dict(mode='rules',keep_rounds=3)),None,Path(tmp),
                lambda *a,**k:None,lambda *a:None,lambda:None)
            compact,_=manager.fit(rows,[],180,5000)
        self.assertEqual(archived_window_text(compact,[])['w1']['labels'],labels)
        self.assertFalse(archived_window_text(compact,compact))
        self.assertNotIn('old-control',compact[3]['content'])
        self.assertIn('A 93I',original['content'])
        self.assertTrue(all(s in compact[3]['content'] for s in labels))

    def test_static_panel_keeps_unmatched_text_and_original_receipts(self):
        from mana.agent.state import desktop_model_view
        controls=[dict(role='Text',label='Item '+str(i),x=10,y=20*i,width=100,height=18,actions=[])
                  for i in range(3)]
        block=dict(text='Item 1',x=12,y=21,width=50,height=14)
        view=dict(controls=controls,visible_text=dict(blocks=[block],text='Item 1'))
        compact=desktop_model_view(view)
        self.assertNotIn('visible_text',compact)
        self.assertEqual([r[0] for r in compact['controls']],['Item 0','Item 1','Item 2'])
        self.assertEqual(view['visible_text']['blocks'][0]['text'],'Item 1')
        for y,text in [(44,'Item 1'),(21,'-1'),(21,'Other')]:
            block.update(y=y,text=text)
            view['visible_text']['text']=text
            self.assertIn('visible_text',desktop_model_view(view))
        block.update(y=21,text='Item 1')
        view['visible_text']['text']='Item 1'
        controls[0]['actions']=['click']
        self.assertIn('visible_text',desktop_model_view(view))

    def test_rejected_browser_action_with_new_refs_still_has_a_bound(self):
        from mana.agent.observations import BrowserFailures
        guard=BrowserFailures()
        def attempt(ref,text='North',label='Region',ok=False):
            view=dict(url='https://example.org',text='Form',elements=[dict(ref=ref,tag='select',text=label)])
            guard.record('browser_snapshot',{},dict(ok=True),view)
            guard.record('browser_press',dict(ref=ref,key='Tab'),dict(ok=True),view)
            return guard.record('browser_fill',dict(ref=ref,text=text),dict(ok=ok,error='invalid'),view)
        self.assertEqual(1,attempt('e1'))
        self.assertEqual(2,attempt('e4'))
        self.assertEqual(3,attempt('e7'))
        self.assertEqual(1,attempt('e9',text='South'))
        self.assertEqual(0,attempt('e10',ok=True))
        self.assertEqual(1,attempt('e11'))
        self.assertEqual(1,attempt('e12',label='Area'))
        guard.record('browser_click',{},dict(ok=True,form_submission=True),{'url':'x'})
        self.assertEqual(1,attempt('e13'))

    def test_named_outputs_and_test_commands_route_only_as_workspace_intent(self):
        routes=available_routes({})
        for request in ('Build a helper in tool.py in the workspace and run the configured checks.',
                        'Write a script named stats.js. Run its tests.',
                        'Create and attach forecast.xlsx.', '请在工作区生成本月一个汇总表'):
            self.assertTrue(requests_navigation(request,routes),request)
            self.assertFalse(requests_navigation(request,[]),request)
        for request in ('Explain how to build x.html in the workspace.',
                        'Write a tutorial for editing files in a workspace.',
                        'Write a script named stats.js. Do not run tests.',
                        'Write a reply in English.', '帮我写示例，不要修改工作区', 'Write a poem about my workspace.',
                        'Here is an excerpt:\n\nCreate and attach results.xlsx.'):
            self.assertFalse(requests_navigation(request,routes),request)

    def test_wrong_formula_placement_is_actionable_before_publication(self):
        from mana.agent.deliverables import verify_workbook_spec
        task='Create and attach costs.xlsx. On a sheet named Costs, D3 must have a live SUM formula.'
        sheet={'name':'Costs','rows':[[1,2,3,'=SUM(A1:C1)']]}
        with self.assertRaisesRegex(ValueError,'D3 .*row 3, column 4'):
            verify_workbook_spec(task,'costs.xlsx',dict(sheets=[sheet]))
        verify_workbook_spec(task,'independent.xlsx',dict(sheets=[sheet]))
        sheet['rows'].extend([[],[None,None,None,'=SUM(A1:C1)']])
        verify_workbook_spec(task,'costs.xlsx',dict(sheets=[sheet]))

    def test_explicit_live_document_actions_route_while_advice_stays_in_chat(self):
        from mana.platform.chat_tools import explicit_desktop_task
        for action in ('Export the current drawing into SVG.','Please save my active workbook',
                       'Could you export the currently open presentation?', '请把当前文档另存到桌面。',
                       '帮我导出当前打开的表格','能否打印一下正在编辑的文档'):
            self.assertTrue(explicit_desktop_task(action),action)
        for question in ('How can I export the active drawing?', 'Please describe how to save my active workbook.',
                         'Export the attached document', 'Export the current document? Explain the steps only.',
                         '保存当前文档要怎么做？','帮我写一个导出表格的脚本','请把当前文档导出步骤解释一下'):
            self.assertFalse(explicit_desktop_task(question),question)

    def test_identifier_spacing_needs_pixel_evidence(self):
        from mana.agent.window_text import labelled_identifier
        words=[dict(text='Confirmed',x=0,right=50),dict(text='GX-A3',x=61,right=98),
               dict(text='2P',x=101,right=114)]
        self.assertEqual(labelled_identifier({'height':16},words),'GX-A32P')
        words[-1]['x']=109
        self.assertIsNone(labelled_identifier({'height':16},words))

    def test_requested_format_only_changes_grounded_unambiguous_identifier_lists(self):
        from mana.platform.exact_output import identifier_format, render
        req='Return only the two codes, comma separated with no spaces.\n7 cat T24\n9 fish K45'
        fmt=identifier_format(req)
        self.assertEqual(render(req,'Here they are:\n1. **T24** (Row 7)\n2. **K45** (Row 9)',fmt),'T24,K45')
        for bad in ('T24\nK99','T24','T24\nK45\nZZZ','K45 or T24'):
            self.assertEqual(render(req,bad,fmt),bad)
        self.assertIsNone(identifier_format('Explain the two codes.'))
        wrapped='Search notes.\n\nResult:\n\n```\napproved T24\napproved K45\n```'
        self.assertEqual(render(req+'\napproved T24\napproved K45',wrapped,fmt),'T24,K45')

    def test_in_message_extraction_can_answer_directly_and_external_requests_keep_tools(self):
        from mana.platform.chat_tools import prepare_request, TOOL
        data='Find the labels. Return only the two codes.\n1 selected AA-2\n2 selected BC-3'
        for request, requires_tools in [(data,False),(data.replace('labels','labels in the file'),True),
                                        ('Find current values in the database. Return only the two codes.',True)]:
            payload={'messages':[{'role':'user','content':request}]}
            prepare_request(payload,[TOOL])
            self.assertEqual('tools' in payload,requires_tools)
    def test_fragment_of_a_labelled_ocr_code_is_not_evidence(self):
        from mana.agent.evidence import confirmation_codes
        self.assertEqual(set(),confirmation_codes({'visible_text':{'text':'Confirmed A BC-0442'}}))
        self.assertEqual({'ABC-0442'},confirmation_codes({'visible_text':{'text':'Confirmed ABC-0442'}}))
        self.assertEqual(set(),confirmation_codes({'visible_text':{'text':'Confirmed ABC-0442','verified_codes':[]}}))

    def test_formula_in_wrong_cell_prevents_completion(self):
        from unittest.mock import Mock
        tools=Mock(artifacts=[dict(name='file-abc.xlsx',display_name='costs.xlsx')])
        task='Create and attach costs.xlsx. On a sheet named Costs, D3 must have a live SUM formula.'
        tools.inspect_document.return_value=dict(sheets=[dict(name='Costs',rows=[[1,2,3,'=SUM(A1:C1)']])])
        self.assertTrue(workbook_delivery(task,tools))
        tools.inspect_document.return_value['sheets'][0]['rows'].extend([[],[None,None,None,'=SUM(A1:C1)']])
        self.assertFalse(workbook_delivery(task,tools))
        tools.artifacts=[]
        self.assertTrue(workbook_delivery(task,tools))
        self.assertFalse(workbook_delivery('Explain this costs.xlsx formula',tools))

    def test_new_input_invalidates_previous_confirmation(self):
        check=Completion('Click the desktop window and report the confirmation code')
        check.record('desktop_click',{},dict(ok=True,after=dict(observation='first',
            visible_text={'text':'Confirmation code: TURQUOISE'})))
        self.assertFalse(check.remaining([],answer='TURQUOISE')[1])
        check.record('desktop_click',{},dict(ok=True))
        self.assertTrue(check.remaining([],answer='TURQUOISE')[1])

    def test_connected_service_routes_only_when_available(self):
        policy = dict(tools=['mcp_list_tools','mcp_call'],mcp_servers=['inventory'])
        query = 'Use the inventory MCP service to check the current balance.'
        self.assertTrue(requests_navigation(query,available_routes(policy)))
        self.assertFalse(requests_navigation('Explain the inventory MCP service.',available_routes(policy)))
        self.assertFalse(requests_navigation(query,available_routes(dict(policy,disabled=['mcp_call']))))

    def test_new_observation_token_with_same_evidence(self):
        reads = ReadProgress()
        receipt = dict(ok=True,title='Editor',observation='first',screen_digest='123')
        def step(n, receipt, **args):
            return reads.finish_round([reads.record(n,'desktop_observe',dict(window='w',**args),receipt)])
        self.assertEqual(step(1,receipt),0)
        self.assertEqual(step(2,dict(receipt,observation='next'),query='unmatched'),1)
        self.assertEqual(step(3,dict(receipt,screen_digest='456')),0)

    def test_current_lookup_uses_time_and_status(self):
        check = Completion('Look up the latest approved revision')
        rows = [dict(at=t,status=s,revision=r) for t,s,r in
                [(7,'approved','rev-abc'),(12,'draft','rev-def'),(9,'approved','rev-ghi')]]
        source=dict(ok=True,path='changes.jsonl',start_line=1,content='\n'.join(map(json.dumps,rows)))
        check.record('read_file',{},source)
        self.assertTrue(check.remaining([],answer='rev-abc')[1])
        self.assertFalse(check.remaining([],answer='rev-ghi')[1])
        check.record('replace_text',{'path':'changes.jsonl'},dict(ok=True))
        self.assertFalse(check.ledger)

    def test_window_exact_message_includes_tail(self):
        check=Completion('Read the desktop window and give the exact text of its latest message')
        check.record('desktop_observe',{},dict(ok=True,observation='obs',controls=[
            dict(label='08:15 Eve: Ticket opened\n08:24 Jay: Ticket closed ID-6713')]))
        self.assertTrue(check.remaining([],answer='08:24 Jay: Ticket closed')[1])
        self.assertFalse(check.remaining([],answer='08:24 Jay: Ticket closed ID-6713')[1])

    def test_region_points_land_on_their_original_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'panel.png'
            img=Image.new('RGB',(600,400),'white')
            draw=ImageDraw.Draw(img)
            draw.polygon([(32,25),(95,125),(10,125)],fill='red')
            draw.ellipse((300,40,380,120),fill='blue')
            draw.rectangle((320,200,398,245),fill='blue')
            img.save(path)
            regions=solid_regions(path)
            self.assertEqual({(r['colour'],r['outline']) for r in regions},
                             {('red','triangle'),('blue','ellipse'),('blue','rectangle')})
            for r in regions:
                self.assertNotEqual(img.getpixel((r['x'],r['y'])),(255,255,255))
