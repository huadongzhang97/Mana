import unittest
from mana_engine.serving.text import harmony_text,HarmonyStream,PlainStream,ThinkStream

RAW='<|channel|>analysis<|message|>先思考。<|end|><|start|>assistant<|channel|>final<|message|>答案是四。<|return|>'
class ServingTextTests(unittest.TestCase):
 def test_gpt_channels_are_not_reinserted_as_assistant_prompt_control_tokens(self):
  self.assertEqual(harmony_text(RAW),dict(content='答案是四。',reasoning_content='先思考。'))
 def test_every_single_character_stream_split_preserves_content_and_reasoning(self):
  packets=[];stream=HarmonyStream(packets.append)
  for char in RAW:stream.feed(char)
  self.assertEqual(''.join(p['text'] for p in packets if p['event']=='delta'),'答案是四。')
  self.assertEqual(''.join(p['text'] for p in packets if p['event']=='reasoning'),'先思考。')
  result=stream.finish(dict(text=RAW,output_tokens=64))
  self.assertEqual(result['text'],'答案是四。');self.assertEqual(result['output_tokens'],64)
 def test_incomplete_headers_never_leak(self):
  for raw in ('<|chan','<|channel|>ana','<|channel|>analysis<|mess'):
   self.assertEqual(harmony_text(raw)['content'],'')
 def test_plain_protocol_and_literal_trailing_angle_survive_streaming(self):
  for raw,expected in [('</think>答案<|im_end|>','答案'),('write <','write <'),('<think>分析</think>答案','<think>分析</think>答案')]:
   packets=[];stream=PlainStream(packets.append)
   for char in raw:stream.feed(char)
   result=stream.finish(dict(text=raw))
   self.assertEqual(result['text'],expected)
   self.assertEqual(''.join(p['text'] for p in packets),expected)
 def test_reasoning_opened_by_prompt_is_not_replayed_as_final_answer(self):
  packets=[];stream=ThinkStream(packets.append,prefix='<think>')
  raw='先分析</think>最终答案'
  for char in raw:stream.feed(char)
  result=stream.finish(dict(text=raw))
  self.assertEqual(result['text'],'最终答案');self.assertEqual(result['reasoning_content'],'先分析')
  self.assertEqual(''.join(p['text'] for p in packets if p['event']=='delta'),'最终答案')
  self.assertEqual(''.join(p['text'] for p in packets if p['event']=='reasoning'),'先分析')
 def test_plain_text_is_preserved(self):
  self.assertEqual(harmony_text('ordinary answer')['content'],'ordinary answer')
if __name__=='__main__':unittest.main()
