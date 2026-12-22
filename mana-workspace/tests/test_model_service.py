"""HTTP/streaming/lifecycle boundaries, independent of model hardware."""
import http.client,json,queue,tempfile,threading,time,unittest
import sqlite3
from pathlib import Path
from unittest.mock import Mock,patch
from mana.serving.service import Conversations,ModelManager,make_worker_server,validate_messages,validate_settings,result_metrics
from mana.serving.catalog import discover
import struct


def qwen_fixture(path, *, routed=True, **overrides):
    """Small GGUF image for workspace discovery with no backend test imports."""
    from mana_engine.core.gguf_index import FORMATS

    def string(text):
        data = text.encode()
        return struct.pack("<Q", len(data)) + data

    meta = {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 8,
            "qwen4exp.expert_used_count": 8, "qwen4exp.context_length": 8192, **overrides}
    tensors = [(f"blk.0.ffn_{role}_exps.weight", 8, kind)
               for role, kind in (("gate", 16), ("up", 19), ("down", 23))]
    if not routed:
        tensors = [("token_embd.weight", 1, 1)]
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for name, value in meta.items():
        header += string(name) + (struct.pack("<I", 8) + string(value)
                                  if isinstance(value, str) else struct.pack("<II", 4, value))
    offset = 0
    for name, experts, kind in tensors:
        block, width, _ = FORMATS[kind]
        header += string(name) + struct.pack("<IQQQIQ", 3, 256, 256, experts, kind, offset)
        offset += (256 * 256 * experts // block * width + 31) // 32 * 32
    path.write_bytes(header + bytes(-len(header) % 32 + offset))


class FakeManager:
 def __init__(self):self.models=[dict(id='local',name='model')];self.current=self.models[0];self.finished=0;self.stopped=0;self.cancelled=0
 def snapshot(self):return dict(state='ready',model=self.current,busy=False)
 def begin(self,body):
  validate_messages(body['messages'])
  q=queue.Queue()
  for e in [dict(event='delta',text='中文'),dict(event='result',result=dict(text='中文',input_tokens=4096,generated_tokens=2,decode_toks_per_s=12.5,ttft_ms=1234,decode_expert_read_bytes=128))]:q.put(e)
  return q
 def finish(self,events=None):self.finished+=1
 def stop_generation(self):self.cancelled+=1
 def stop(self):self.stopped+=1
 def logs(self):return 'log'
 def refresh(self):return self.models

class StudioTests(unittest.TestCase):
 def test_next_request_waits_for_cancel_ack_without_reusing_old_stream(self):
  manager=ModelManager(Path(self.tmp.name)/'worker-drain',[])
  manager.current=dict(id='fixture',name='Fixture')
  manager.state='ready';proc=manager.proc=Mock()
  old=manager._begin_request()
  manager.interrupt_generation(old)
  with self.assertRaisesRegex(ValueError,'cancelled request'):
   manager.wait_for_cancelled_stream(timeout=.001)
  proc.stdin.write.assert_not_called()
  body=dict(messages=[dict(role='user',content='hello')])
  def ack():
   manager._worker_event(proc,dict(event='delta',text='retired'))
   manager._worker_event(proc,dict(event='cancelled'))
  thread=threading.Timer(.05,ack)
  thread.start()
  try:new=manager.begin(body)
  finally:thread.join()
  self.assertIsNot(new,old)
  self.assertTrue(new.empty())
  proc.stdin.write.assert_called_once()
  manager.finish(old)
  self.assertTrue(manager.busy)
  with self.assertRaises(ValueError):manager.begin(body)
  manager.finish(new)

 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.db=Conversations(Path(self.tmp.name)/'chats.sqlite')
 def tearDown(self):self.tmp.cleanup()
 def test_chat_operations_close_connections_without_garbage_collection(self):
  connections=[]
  connect=self.db.connect
  def track():
   db=connect()
   connections.append(db)
   return db
  with patch.object(self.db,'connect',side_effect=track):
   row=self.db.put({'messages':[]})
   self.assertEqual(self.db.all(),[row])
   self.db.delete(row['id'])
   with self.assertRaises(sqlite3.Error):
    self.db.delete(object())
  self.assertEqual(len(connections),4)
  for db in connections:
   with self.assertRaises(sqlite3.ProgrammingError):
    db.execute('SELECT 1')
 def test_interrupt_preserves_residency_and_drains_old_request(self):
  manager=ModelManager(Path(self.tmp.name)/'workers',[])
  manager.current={'id':'fixture'};manager.state='ready';manager.proc=Mock()
  manager.ownership_path=Path(self.tmp.name)/'ownership.json'
  marker=manager.ownership_path.with_name('generation.cancel')
  manager.reserve_agent('job');events=manager.agent_request([],10,[],'job')
  with patch.object(manager,'load') as load, patch.object(manager,'_stop') as stop:
   manager.interrupt_generation(events,owner='stale');manager.interrupt_generation(queue.Queue(),owner='job')
   self.assertFalse(marker.exists())
   manager.interrupt_generation(events,owner='job')
   self.assertTrue(marker.exists());self.assertEqual(events.get_nowait()['event'],'cancelled')
   manager.finish(events);self.assertTrue(manager.busy)
   manager._worker_event(manager.proc,dict(event='delta',text='old'))
   self.assertTrue(events.empty())
   with self.assertRaises(ValueError):manager.agent_request([],10,[],'job')
   manager._worker_event(manager.proc,dict(event='request_error',message='cancelled'))
   self.assertFalse(manager.busy);self.assertEqual(manager.snapshot()['state'],'ready')
   new=manager.agent_request([],10,[],'job')
   self.assertFalse(marker.exists());self.assertIsNot(new,events)
   manager.finish(events);manager.interrupt_generation(events,owner='job')
   self.assertTrue(manager.busy);self.assertFalse(manager.stopping)
   manager._worker_event(manager.proc,dict(event='result',result={'text':'new'}))
   self.assertEqual(new.get_nowait()['result']['text'],'new');self.assertTrue(events.empty())
   manager.finish(new)
   load.assert_not_called();stop.assert_not_called()
 def test_stream_disconnect_interrupts_prefill_before_any_model_output(self):
  manager=ModelManager(Path(self.tmp.name)/'stream-workers',[])
  manager.current={'id':'fixture','name':'Fixture','settings':{}}
  manager.state='ready';proc=manager.proc=Mock()
  manager.ownership_path=Path(self.tmp.name)/'ownership.json'
  marker=manager.ownership_path.with_name('generation.cancel')
  with patch.object(manager,'_stop') as stop, patch.object(manager,'load') as reload:
   with make_worker_server(manager,self.db,port=0) as server:
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
     conn=http.client.HTTPConnection(*server.server_address,timeout=5)
     conn.request('POST','/v1/chat/completions',json.dumps({'stream':True,'messages':[{'role':'user','content':'Hello'}]}),{'Content-Type':'application/json'})
     response=conn.getresponse()
     self.assertEqual(response.status,200);self.assertIn(b'chat.completion.chunk',response.readline())
     response.close();conn.close()
     end=time.monotonic()+4
     while not marker.exists() and time.monotonic()<end:time.sleep(.02)
     self.assertTrue(marker.exists());self.assertIs(manager.proc,proc)
     self.assertTrue(manager.stopping);self.assertTrue(manager.busy)
     manager._worker_event(proc,dict(event='result'))
     self.assertFalse(manager.busy);self.assertEqual(manager.state,'ready')
     reload.assert_not_called();stop.assert_not_called()
    finally:server.shutdown()
 def test_each_backend_metrics_keep_token_and_decode_read_scopes(self):
  minimax=result_metrics(dict(prompt_tokens=4096,output_tokens=64,decode_stats={'expert_read_bytes':7},prefix_cache={'reused_tokens':3000},request_stats={'expert_read_bytes':999}))
  self.assertEqual((minimax['input_tokens'],minimax['expert_read_bytes'],minimax['reused_prompt_tokens']),(4096,7,3000))
  qwen=result_metrics(dict(prompt_token_ids=[1,2],generated_token_ids=[3],output_tokens=1,expert_read_bytes=8,request_expert_read_bytes=888))
  self.assertEqual((qwen['input_tokens'],qwen['output_tokens'],qwen['expert_read_bytes']),(2,1,8))
  self.assertIsNone(result_metrics(dict(request_expert_read_bytes=999))['expert_read_bytes'])
 def test_database_roundtrip_update_delete_and_text_payload(self):
  r=self.db.put(dict(title='title',messages=[dict(role='user',content='<script>alert(1)</script>')]))
  self.assertEqual(self.db.all()[0]['messages'][0]['content'],'<script>alert(1)</script>')
  r['title']='new';self.db.put(r);self.assertEqual(len(self.db.all()),1);self.assertEqual(self.db.all()[0]['title'],'new')
  self.db.delete(r['id']);self.assertEqual(self.db.all(),[])
 def test_invalid_resources_and_conversations_rejected(self):
  for body in [dict(context=True),dict(gpu_gib=float('nan')),dict(ram_gib=-1),dict(prefix_cache=1),dict(command='anything')]:
   with self.assertRaises(ValueError):validate_settings(body)
  for rows in [[],[dict(role='tool',content='x')],[dict(role='user',content=['image'])],[dict(role='assistant',content='x')]]:
   with self.assertRaises(ValueError):validate_messages(rows)
 def test_context_limit_uses_local_weight_metadata(self):
  root=Path(self.tmp.name)/'models'
  gguf=root/'Qwen-local';gguf.mkdir(parents=True)
  qwen_fixture(gguf/'weights.gguf',**{'qwen4exp.context_length':1048576})
  hf=root/'MiniMax-local';hf.mkdir();(hf/'data.safetensors').touch()
  (hf/'config.json').write_text(json.dumps(dict(text_config=dict(max_position_embeddings=65536))))
  limits={m['name']:m['context_limit'] for m in discover([root])}
  self.assertEqual(limits,{'Qwen-local':1048576,'MiniMax-local':65536})
 def test_model_discovery_excludes_drafts_and_distinguishes_original(self):
  root=Path(self.tmp.name)
  for name in ('EAGLE3-gpt-oss-120b','MiniMax-M2.7-Safetensors-FP8'):
   folder=root/name;folder.mkdir();(folder/'model.safetensors').write_bytes(b'123')
  rows=discover([root]);self.assertEqual(len(rows),1);self.assertEqual(rows[0]['format'],'safetensors');self.assertEqual(rows[0]['bytes'],3)
 def test_folder_selection_refreshes_persists_and_can_be_cleared(self):
  root=Path(self.tmp.name)
  library=root/'我的 模型'
  checkpoint=library/'Qwen-tiny-GGUF'
  variant=checkpoint/'UD-Q4_K_XL'
  variant.mkdir(parents=True)
  (variant/'weights.gguf').write_bytes(b'fixture')
  worker=root/'state'/'workers'
  with patch.dict('os.environ',{'MANA_MODEL_ROOTS':''}):
   manager=ModelManager(worker)
   self.assertEqual(manager.roots,[])
   self.assertEqual(manager.models,[])
   manager.set_folders([str(library),str(variant),str(library)])
   self.assertEqual(len(manager.models),1)
   self.assertEqual(manager.roots,[str(library),str(variant)])
   restored=ModelManager(worker)
   self.assertEqual(restored.models,manager.models)
   with self.assertRaises(ValueError):restored.set_folders([str(root/'missing')])
   with self.assertRaises(ValueError):restored.set_folders([str(variant/'weights.gguf')])
   self.assertEqual(ModelManager(worker).roots,manager.roots)
   # A launch override applies to this instance and leaves saved folders intact.
   self.assertEqual(ModelManager(worker,[root]).roots,[str(root)])
   with patch.dict('os.environ',{'MANA_MODEL_ROOTS':str(root)}):
    self.assertEqual(ModelManager(worker).roots,[str(root.resolve())])
   restored.set_folders([])
   self.assertEqual(ModelManager(worker).models,[])
 def test_saved_detachable_directory_can_be_offline(self):
  root=Path(self.tmp.name)
  medium=root/'removable'
  medium.mkdir()
  worker=root/'state'/'workers'
  with patch.dict('os.environ',{'MANA_MODEL_ROOTS':''}):
   manager=ModelManager(worker,[])
   manager.set_folders([str(medium)])
   medium.rmdir()
   restored=ModelManager(worker)
   self.assertEqual(restored.models,[])
   self.assertEqual(restored.roots,[str(medium)])
   second=root/'second';second.mkdir()
   restored.set_folders([str(medium),str(second)])
   ckpt=medium/'Qwen-fixture';ckpt.mkdir(parents=True)
   (ckpt/'model.gguf').write_bytes(b'x')
   self.assertEqual(len(restored.refresh()),1)
 def test_arbitrarily_named_checkpoint_and_folder_browser(self):
  from mana.serving.model_folders import browse_folders
  parent=Path(self.tmp.name)
  model=parent/'weights here';model.mkdir()
  (model/'Qwen-fixture-Q4.gguf').write_bytes(b'x')
  self.assertEqual(discover([model])[0]['family'],'qwen')
  listing=browse_folders(str(parent))
  self.assertIn(str(model),listing['directories'])
  self.assertEqual(browse_folders(str(model))['directories'],[])
  self.assertEqual(browse_folders(str(model))['parent'],str(parent))
  self.assertTrue(browse_folders(None)['directories'])
  with self.assertRaises(ValueError):browse_folders('relative/folder')
 def test_qwen_catalog_requires_gguf_and_does_not_advertise_old_mtp(self):
  root=Path(self.tmp.name)
  for name in ('Qwen-old-FP8','Qwen-new-Q4'):
   folder=root/name;folder.mkdir();(folder/'qwen.json').write_text('{}')
   if 'Q4' in name:qwen_fixture(folder/'model.gguf')
  with patch('mana_engine.dependencies.missing',return_value={}):
   rows={r['name']:r for r in discover([root])}
  self.assertFalse(rows['Qwen-old-FP8']['available'])
  self.assertTrue(rows['Qwen-new-Q4']['available'])
  self.assertEqual(rows['Qwen-new-Q4']['format'],'gguf')
  self.assertFalse(any(r['speculative'] for r in rows.values()))
 def test_dense_only_checkpoint_is_disabled_until_full_weights_are_available(self):
  root=Path(self.tmp.name)/'models'
  candidate=root/'Qwen-legacy-FP8';candidate.mkdir(parents=True)
  path=candidate/'target-dense.gguf'
  qwen_fixture(path, routed=False)
  manager=ModelManager(Path(self.tmp.name)/'worker',[root])
  entry,=manager.models
  self.assertFalse(entry['available'])
  self.assertIn('no routed expert weights',entry['note'])
  with self.assertRaisesRegex(ValueError,'no routed expert weights'):
   manager.load(entry['id'],{})
  self.assertIsNone(manager.proc)
  qwen_fixture(path)
  with patch('mana_engine.dependencies.missing',return_value={}):
   restored,=manager.refresh()
  self.assertEqual(restored['id'],entry['id'])
  self.assertTrue(restored['available'])
 def test_requests_fail_before_sending_invalid_model_parameters(self):
  manager=ModelManager(Path(self.tmp.name)/'worker',roots=[])
  for body in [[],dict(messages=[dict(role='user',content='x')],stream=1),
               dict(messages=[dict(role='user',content='x')],temperature=.7)]:
   with self.assertRaises(ValueError):manager.begin(body)
 def run_http(self,key=None):
  m=FakeManager();server=make_worker_server(m,self.db,port=0,api_key=key)
  threading.Thread(target=server.serve_forever,daemon=True).start()
  self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
  return m,server
 def request(self,server,method,path,body=None,headers=None):
  c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
  data=json.dumps(body).encode() if body is not None else None
  h={'Content-Type':'application/json',**(headers or {})};c.request(method,path,data,h)
  r=c.getresponse();result=(r.status,r.read().decode());c.close();return result
 def test_auth_origin_static_and_sqlite_api(self):
  m,s=self.run_http('test-key')
  for path in ('/', '/agent', '/index.html', '/app.js', '/agent.js', '/agent.css', '/icon.png', '/i18n.js'):
   for auth in ({}, {'Authorization':'Bearer test-key'}):
    self.assertEqual(self.request(s,'GET',path,headers=auth)[0],404,path)
  self.assertEqual(self.request(s,'GET','/api/status')[0],401)
  headers={'Authorization':'Bearer test-key'}
  self.assertEqual(self.request(s,'GET','/api/status',headers=headers)[0],200)
  self.assertEqual(self.request(s,'POST','/api/chats',dict(messages=[]),{**headers,'Origin':'http://unrelated.example'})[0],403)
  code,text=self.request(s,'POST','/api/chats',dict(messages=[],title='saved'),headers)
  self.assertEqual(code,200);key=json.loads(text)['id']
  self.assertEqual(self.request(s,'DELETE','/api/chats/'+key,headers=headers)[0],200)
 def test_stream_has_standard_chunks_final_usage_and_native_metrics(self):
  m,s=self.run_http()
  code,text=self.request(s,'POST','/v1/chat/completions',dict(messages=[dict(role='user',content='x')],stream=True,max_tokens=2))
  self.assertEqual(code,200)
  packets=[json.loads(line[6:]) for line in text.splitlines() if line.startswith('data: ') and line!='data: [DONE]']
  self.assertTrue(all(p['object']=='chat.completion.chunk' for p in packets))
  self.assertEqual(packets[0]['choices'][0]['delta']['role'],'assistant')
  self.assertEqual(packets[-1]['usage']['prompt_tokens'],4096)
  self.assertEqual(packets[-1]['mana']['decode_tokens_per_second'],12.5)
  self.assertEqual(packets[-1]['choices'][0]['finish_reason'],'length')
  self.assertIn('data: [DONE]',text)
 def test_invalid_selection_is_tagged_before_fallback_for_both_transports(self):
  import io
  from mana.serving import worker
  tools=[dict(type='function',function=dict(name='use_workspace_tools',parameters=dict(type='object',properties={}))) ]
  messages=[dict(role='user',content='Inspect')]
  request=dict(command='tool_completion',tools=tools,messages=messages,max_tokens=32)
  xml='<tool_call><function=use_workspace_tools><parameter=action>inspect</parameter></function></tool_call>'
  spec=Path(self.tmp.name)/'model.json'
  spec.write_text('{"family":"qwen"}',encoding='utf-8')
  output=io.StringIO()
  with patch('sys.argv',['worker',str(spec)]),patch('sys.stdin',io.StringIO(json.dumps(request)+'\n')),patch('sys.stdout',output),patch.object(worker,'with_engine',lambda _,serve:serve(object())),patch('mana.agent.adapters.AgentEngine') as adapter:
   adapter.return_value.generate_tools.return_value=dict(text=xml,agent_protocol='native',prompt_tokens=9,output_tokens=7)
   worker.main()
  event=json.loads(output.getvalue().splitlines()[-1])
  self.assertEqual(event['event'],'request_error')
  self.assertEqual(event['code'],'invalid_tool_call')
  self.assertIn('action',event['message'])
  manager,server=self.run_http()
  for stream in (True,False):
   events=queue.Queue()
   events.put(event)
   with patch.object(manager,'begin',return_value=events):
    code,text=self.request(server,'POST','/v1/chat/completions',dict(messages=messages,stream=stream))
   packet=json.loads(next(x[6:] for x in text.splitlines() if '"error"' in x)) if stream else json.loads(text)
   self.assertEqual(code,200 if stream else 503)
   self.assertEqual(packet['code'],'invalid_tool_call')
   self.assertEqual(packet['usage'],dict(prompt_tokens=9,completion_tokens=7,total_tokens=16))
  self.assertEqual(manager.finished,2)
 def test_cancel_loading_terminates_owned_worker_tree_without_close_wait(self):
  manager=ModelManager(Path(self.tmp.name)/'worker',roots=[])
  proc=Mock();proc.pid=123456;proc.poll.return_value=None
  manager.proc=proc;manager.state='loading';manager.current={'id':'test'}
  with patch('mana.serving.service.subprocess.run') as run:
   manager.stop()
  proc.stdin.write.assert_not_called()
  self.assertEqual(manager.snapshot()['state'],'idle')
  if __import__('os').name=='nt':
   self.assertEqual(run.call_args.args[0],['taskkill','/PID','123456','/T','/F'])
  else:proc.terminate.assert_called_once()
 def test_logs_include_only_the_owned_backend_directory(self):
  manager=ModelManager(Path(self.tmp.name)/'worker',roots=[])
  own=Path(self.tmp.name)/'worker'/'own';own.mkdir()
  manager.logfile=own/'worker.log';manager.logfile.write_text('worker')
  (own/'qwen.log').write_text('native ready')
  (own/'nested').mkdir();(own/'nested'/'native.log').write_text('prefill')
  (own.parent/'unrelated.log').write_text('must not appear')
  value=manager.logs()
  self.assertIn('native ready',value);self.assertIn('prefill',value)
  self.assertNotIn('must not appear',value)
 def test_openai_model_listing_has_standard_fields(self):
  _,s=self.run_http()
  code,text=self.request(s,'GET','/v1/models');self.assertEqual(code,200)
  model=json.loads(text)['data'][0]
  self.assertEqual((model['id'],model['object'],model['created'],model['owned_by']),('local','model',0,'mana'))
 def test_nonstream_metrics_and_unload(self):
  m,s=self.run_http()
  code,text=self.request(s,'POST','/v1/chat/completions',dict(messages=[dict(role='user',content='x')]))
  self.assertEqual(code,200);r=json.loads(text);self.assertEqual(r['choices'][0]['message']['content'],'中文')
  self.assertEqual(r['usage']['total_tokens'],4098)
  self.assertEqual(self.request(s,'POST','/api/stop',{})[0],200);self.assertEqual((m.stopped,m.cancelled),(0,1))
  self.assertEqual(self.request(s,'POST','/api/models/unload',{})[0],200);self.assertEqual(m.stopped,1)

if __name__=='__main__':unittest.main()
