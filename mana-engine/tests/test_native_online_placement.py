import unittest
from unittest.mock import Mock
from types import SimpleNamespace as S
from dataclasses import replace
from tests.test_hf_gpt_placement import FakeStore
from mana_engine.backends.shared.online_placement import NativeOnlinePlacement
from mana_engine.backends.gpt_oss.hf_gpt_placement import GptGpuPlacement

class NativePlacementTests(unittest.TestCase):
 def setup_case(self):
  store=FakeStore({(0,1),(0,2)},{(0,0),(0,1),(0,2)},slots=2)
  store.expert_read_bytes=0
  pins={}
  for tier,raw in ((0,store.host_raw),(1,store.gpu_raw)):
   for k in raw.entries:pins[tier,k]=(raw,raw.acquire(k))
  t=S(int64='int64',tensor=lambda v,**kw:v,cuda=S(current_stream=lambda:S(synchronize=lambda:None)))
  d=S(store=store,active=False,family=1,pins=pins,t=t,ctx=1,experts=4,
      _drain=Mock(),_descriptor=lambda value,key:[key[1]+1]*10,ops=S(update_gpu=Mock()))
  ctrl=NativeOnlinePlacement.__new__(NativeOnlinePlacement);ctrl.decoder=d;ctrl.sizes={(0,e):10 for e in range(4)}
  planner=GptGpuPlacement(1,4,1,10,min_observed_tokens=2,cpu_seconds_per_expert=.01,
       gpu_seconds_per_expert=.001,copy_bytes_per_second=1e6,copy_fixed_seconds=0)
  planner.observe_successful([[[0]]]*8)
  plan=planner.plan({(0,1),(0,2)},{(0,0),(0,1),(0,2)},2,64,10)
  self.assertEqual(len(plan.admissions),1)
  return ctrl,d,store,plan
 def test_incremental_copy_keeps_cpu_and_gpu_survivor_owners(self):
  c,d,s,p=self.setup_case();cpu=dict(s.host_raw.entries);gpu=dict(s.gpu_raw.entries)
  r=c.apply(p)
  self.assertEqual(r.copy_bytes,10);self.assertEqual(s.expert_read_bytes,0)
  self.assertEqual(s.host_raw.entries,cpu)
  self.assertTrue(all(e.pins==1 for e in s.host_raw.entries.values()))
  victim=p.evictions[0];survivor=next(k for k in gpu if k!=victim)
  self.assertIs(s.gpu_raw.entries[survivor],gpu[survivor]);self.assertEqual(gpu[survivor].pins,1)
  self.assertTrue(all(s.sources_were_pinned));d.ops.update_gpu.assert_called_once()
  self.assertEqual(len(d.ops.update_gpu.call_args.args[1]),2)
  self.assertEqual(d._drain.call_count,2)
 def test_extra_consumer_or_missing_ram_victim_rejects_before_mutation(self):
  for missing in (False,True):
   c,d,s,p=self.setup_case();victim=p.evictions[0]
   if missing:del d.pins[0,victim]
   else:s.gpu_raw.acquire(victim)
   with self.assertRaises(ValueError):c.apply(p)
   self.assertEqual(s.upload_bytes,0);d.ops.update_gpu.assert_not_called()
 def test_failure_never_publishes_stale_addresses(self):
  c,d,s,p=self.setup_case();s.fail_key=(0,0)
  with self.assertRaises(OSError):c.apply(p)
  d.ops.update_gpu.assert_not_called()
  self.assertTrue(all(e.pins==1 for e in s.host_raw.entries.values()))
  self.assertEqual(d._drain.call_count,2)
 def test_bad_byte_accounting_is_rejected_before_eviction(self):
  c,d,s,p=self.setup_case()
  with self.assertRaises(ValueError):c.apply(replace(p,copy_bytes=11))
  self.assertEqual(set(s.gpu_raw.entries),set(p.resident_keys))
 def test_model_defaults_and_explicit_fixed_mode(self):
  from tests.test_execution_defaults import parse
  for family in ('minimax','mimo','glm','gpt-oss'):
   a=parse(family+'-run')
   self.assertIsNone(a.ram_gib)
   self.assertIsNone(getattr(a,'vram_gib',getattr(a,'gpu_gib',None)))
   self.assertEqual(a.gpu_placement,'fixed')
   self.assertEqual(parse(family+'-run','--gpu-placement','fixed').gpu_placement,'fixed')
  self.assertEqual(parse('glm-run','--glm-gpu-placement','fixed').gpu_placement,'fixed')
  with self.assertRaisesRegex(ValueError,'conflicting'):
   parse('glm-run','--glm-gpu-placement','fixed','--gpu-placement','online')
if __name__=='__main__':unittest.main()
