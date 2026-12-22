"""Cross-family native tool protocol and engine boundary regression tests."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from mana.agent.native_protocols import native_protocol,parse_response
from mana.agent.protocol import tool_definitions
from mana.agent.adapters import AgentEngine
from mana.agent.openai_protocol import parse_completion
from mana.serving.engines import ChatEngine
from mana_engine.serving.engines import HFChat
from mana_engine.serving.text import ThinkStream

DEFS=tool_definitions(extended=True)
def frame(protocol,name='read_file',key='path',value='a.txt',string=True):
    if protocol=='glm':return '<tool_call>'+name+'<arg_key>'+key+'</arg_key><arg_value>'+value+'</arg_value></tool_call>'
    if protocol=='minimax':return '<minimax:tool_call><invoke name="'+name+'"><parameter name="'+key+'">'+value+'</parameter></invoke></minimax:tool_call>'
    if protocol=='mimo':return '<tool_call><function='+name+'><parameter='+key+'>'+value+'</parameter></function></tool_call>'
    prefix='｜DSML｜ ' if protocol=='dsml41' else '｜DSML｜'
    block='calls' if protocol=='dsml41' else 'tool_calls'
    return '<'+prefix+block+'><'+prefix+'invoke name="'+name+'"><'+prefix+'parameter name="'+key+'" string="'+str(string).lower()+'">'+value+'</'+prefix+'parameter></'+prefix+'invoke></'+prefix+block+'>'
PROTOCOLS=['glm','minimax','dsml','dsml41','mimo']

class NativePathTests(unittest.TestCase):
    def test_native_history_orders_results_and_harmony_keeps_every_call(self):
        from mana.agent.native_protocols import native_messages
        calls=[dict(id=k,type='function',function=dict(name='read_file',arguments=dict(path=k))) for k in ['a','b']]
        messages=[dict(role='assistant',content='',reasoning_content='inspect',tool_calls=calls),
                  dict(role='tool',tool_call_id='b',content='result_b'),dict(role='tool',tool_call_id='a',content='result_a')]
        original=copy.deepcopy(messages)
        for protocol in PROTOCOLS:
            rows=native_messages(messages,protocol)
            self.assertEqual([x['tool_call_id'] for x in rows[1:]],['a','b'])
        rows=native_messages(messages,'harmony')
        self.assertEqual([r['role'] for r in rows],['assistant','tool','assistant','tool'])
        self.assertEqual(rows[0]['thinking'],'inspect')
        self.assertEqual(rows[2]['tool_calls'][0]['id'],'b')
        self.assertEqual(messages,original)
        with self.assertRaises(ValueError):native_messages(messages[:2],'harmony')

    def test_read_file_content_is_source_not_numbered_display(self):
        from mana.agent.tools import WorkspaceTools
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'work';root.mkdir()
            (root/'x.py').write_bytes(b'def f():\r\n    return 1\r\n')
            tools=WorkspaceTools(root,Path(tmp)/'run')
            r=tools.read_file('x.py')
            self.assertEqual(r['content'],'def f():\n    return 1\n')
            self.assertEqual(r['content_format'],'plain_text')
            part=tools.read_file('x.py',start_line=2,max_lines=1)
            self.assertEqual(part['content'],'    return 1\n')
            self.assertEqual(part['start_line'],2)
            self.assertEqual(part['returned_lines'],1)

    def test_harmony_recipient_can_continue_the_prefilled_assistant_header(self):
        from mana.agent.harmony import tool_text
        raw=' to=functions.read_file<|channel|>commentary<|message|>{"path":"x"}<|call|>'
        _,calls=parse_response(tool_text(raw,DEFS,allow_final=True),DEFS,'harmony')
        self.assertEqual(calls[0]['function']['arguments'],{'path':'x'})

    def test_activity_includes_hidden_reasoning_without_executing_or_exposing_it(self):
        raw='<think>internal reasoning</think>'+frame('minimax')
        def generate(rows,tokens,emit,tools=None):
            emit(raw)
            return dict(text=raw,output_tokens=30,finish_reason='stop')
        engine=SimpleNamespace(protocol_prefix=Mock(return_value=''),generate=generate)
        activity=[];visible=[]
        r=AgentEngine(engine,'minimax').generate_tools([],100,DEFS,on_token=visible.append,on_progress=activity.append)
        self.assertEqual(activity[0]['received_characters'],len(raw))
        self.assertNotIn('internal reasoning',''.join(visible))
        self.assertEqual(parse_response(r['text'],DEFS,'minimax')[1][0]['function']['name'],'read_file')

    def test_family_mapping_covers_six_families_and_v41(self):
        self.assertEqual([native_protocol(x) for x in ['qwen','gpt-oss','deepseek','deepseek41','minimax','mimo','glm']],
                         ['native','harmony','dsml','dsml41','minimax','mimo','glm'])
    def test_literal_code_arguments_and_typed_arrays(self):
        for protocol in PROTOCOLS:
            with self.subTest(protocol=protocol):
                value='    a < b & c\nnext'
                _,calls=parse_response(frame(protocol,value=value),DEFS,protocol)
                self.assertEqual(calls[0]['function']['arguments']['path'],value)
                value='[{"step":"read","status":"pending"}]'
                _,calls=parse_response(frame(protocol,'update_plan','steps',value,False),DEFS,protocol)
                self.assertEqual(calls[0]['function']['arguments']['steps'][0]['step'],'read')
    def test_literal_boundary_newlines_follow_the_model_template(self):
        value='\n    return 1\n'
        for protocol in PROTOCOLS:
            with self.subTest(protocol=protocol):
                _,calls=parse_response(frame(protocol,value=value),DEFS,protocol)
                self.assertEqual(calls[0]['function']['arguments']['path'],value)
        from mana.agent.protocol import parse_calls
        _,calls=parse_calls(frame('mimo',value='\n'+value+'\n'),DEFS)
        self.assertEqual(calls[0]['function']['arguments']['path'],value)
    def test_unknown_tools_and_arguments_are_never_accepted(self):
        for protocol in PROTOCOLS:
            for body in [frame(protocol,name='fake'),frame(protocol,key='unexpected'),frame(protocol,'update_plan','steps','broken',False)]:
                with self.subTest(protocol=protocol,body=body),self.assertRaises(ValueError):parse_response(body,DEFS,protocol)
    def test_incomplete_or_trailing_calls_reject_whole_turn(self):
        for protocol in PROTOCOLS:
            text=frame(protocol)
            for invalid in [text[:-1],text+text[:-1],text+' fabricated result',text[text.rfind('</'):]]:
                with self.subTest(protocol=protocol),self.assertRaises(ValueError):parse_response(invalid,DEFS,protocol)
    def test_dsml_string_type_not_coerced(self):
        for protocol in ['dsml','dsml41']:
            with self.assertRaises(ValueError):parse_response(frame(protocol,string=False),DEFS,protocol)
    def test_duplicate_parameters_and_json_keys(self):
        for protocol in PROTOCOLS:
            text=frame(protocol,'update_plan','steps','[{"step":"x","step":"y","status":"pending"}]',False)
            with self.subTest(protocol=protocol),self.assertRaises(ValueError):parse_response(text,DEFS,protocol)
        text=frame('glm').replace('</tool_call>','<arg_key>path</arg_key><arg_value>b</arg_value></tool_call>')
        with self.assertRaises(ValueError):parse_response(text,DEFS,'glm')
    def test_multiple_calls_validated_before_return(self):
        for protocol in PROTOCOLS:
            text=frame(protocol)+frame(protocol,value='b.txt')
            self.assertEqual(len(parse_response(text,DEFS,protocol)[1]),2)
            with self.assertRaises(ValueError):parse_response(text+frame(protocol,name='fake'),DEFS,protocol)
    def test_plain_final_responses(self):
        for protocol in PROTOCOLS:self.assertEqual(parse_response('Completed.',DEFS,protocol),('Completed.',[]))
    def test_native_output_token_limit_never_executes_partial_call(self):
        for protocol in PROTOCOLS:
            result=parse_completion(dict(text=frame(protocol),agent_protocol=protocol,finish_reason='length'),DEFS)
            self.assertEqual(result['tool_calls'],[])
    def test_api_uses_same_parsers_and_serializes_arguments(self):
        for protocol in PROTOCOLS:
            result=parse_completion(dict(text=frame(protocol),agent_protocol=protocol),DEFS)
            self.assertEqual(result['finish_reason'],'tool_calls')
            self.assertEqual(json.loads(result['tool_calls'][0]['function']['arguments']),{'path':'a.txt'})
    def test_thinking_never_becomes_a_tool_execution(self):
        for protocol in PROTOCOLS:
            stream=ThinkStream(lambda x:None,'<think>')
            result=stream.finish(dict(text=frame(protocol)+'</think>Done'))
            self.assertEqual(parse_response(result['text'],DEFS,protocol),('Done',[]))
    def test_end_markers_removed_for_all_families(self):
        for marker in ['[e~[','<|im_end|>','<｜end▁of▁sentence｜>']:
            r=ThinkStream(lambda x:None).finish(dict(text='Done'+marker))
            self.assertEqual(r['text'],'Done')
    def test_adapter_native_renders_tools_for_every_non_qwen_family(self):
        for family in ['deepseek','deepseek41','minimax','mimo','glm']:
            e=SimpleNamespace(protocol_prefix=Mock(return_value=''),generate=Mock(return_value=dict(text='Done',output_tokens=2)))
            a=AgentEngine(e,family);messages=[dict(role='user',content='task')]
            self.assertEqual(a.generate_tools(messages,100,DEFS)['text'],'Done')
            self.assertEqual(e.generate.call_args.kwargs['tools'],DEFS)
            self.assertEqual(e.generate.call_args.args[0],messages)
    def test_explicit_eos_at_budget_boundary_is_complete(self):
        engine=SimpleNamespace(protocol_prefix=Mock(return_value=''),generate=Mock(return_value=dict(text='done',output_tokens=100,finish_reason='stop')))
        result=AgentEngine(engine,'minimax').generate_tools([],100,DEFS)
        self.assertEqual(result['finish_reason'],'stop')

    def test_gguf_agent_prompt_count_includes_tools(self):
        model=SimpleNamespace(inspect_prompt=Mock(return_value={'input_tokens':123}))
        engine=ChatEngine(model,'gguf',{})
        a=AgentEngine(engine,'glm')
        self.assertEqual(a.count_tools([],DEFS),123)
        self.assertEqual(model.inspect_prompt.call_args.kwargs['tools'],DEFS)
    def test_gguf_chat_propagates_tools_to_count_and_generate(self):
        m=SimpleNamespace(inspect_prompt=Mock(return_value={'input_tokens':30}),job={'context':2048},generate=Mock(return_value={}))
        ChatEngine(m,'gguf',{}).generate([],10,lambda x:None,tools=DEFS)
        self.assertEqual(m.inspect_prompt.call_args.kwargs['tools'],DEFS)
        self.assertEqual(m.generate.call_args.kwargs['tools'],DEFS)
    def test_deepseek_native_encoding_serializes_history_without_mutation(self):
        from mana_engine.adapters.deepseek.deepseek import DeepSeekTokenizer
        t=DeepSeekTokenizer.__new__(DeepSeekTokenizer);t.thinking=False;t.tokenizer=Mock()
        t.tokenizer.encode.return_value.ids=[1]
        messages=[dict(role='user',content='test'),dict(role='assistant',content='',tool_calls=[
         dict(id='a',type='function',function=dict(name='read_file',arguments=dict(path='x')))]),
         dict(role='tool',tool_call_id='a',content='result')]
        before=copy.deepcopy(messages);_,rendered=t.encode('',messages=messages,tools=DEFS)
        self.assertEqual(messages,before)
        self.assertIn('parameter name="path" string="true">x',rendered)
        self.assertIn('<tool_result>result</tool_result>',rendered)
        self.assertIn('Available Tool Schemas',rendered)

if __name__=='__main__':unittest.main()
