import os,sys,tempfile,unittest
from pathlib import Path
@unittest.skipUnless(os.name=='nt','Windows native process quota contract')
class BoundedProcessTests(unittest.TestCase):
 def launch(self,code):
  from mana_engine.core.bounded_process import BoundedNativeProcess
  d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup)
  # The Windows venv launcher spawns a second interpreter. This Job admits one native process.
  p=BoundedNativeProcess([sys._base_executable,'-u','-c',code],os.environ.copy(),Path.cwd(),Path(d.name)/'err.log',64*2**20,48*2**20)
  self.addCleanup(p.close);return p
 def test_quota_is_attached_before_execution(self):
  p=self.launch('import os;print(os.getpid(),flush=True)');self.assertEqual(p.stdout.readline().strip(),str(p.info.pid));self.assertEqual(p.wait(timeout=10),0)
  self.assertEqual(p.initial['limits']['process_limit'],64*2**20)
  self.assertEqual(p.initial['ws_limit']['maximum'],48*2**20);self.assertTrue(p.initial['ws_limit']['flags']&4)
 def test_private_commit_limit_rejects_large_allocation(self):
  p=self.launch('try:\n a=bytearray(256*1024*1024)\n print("unexpected",flush=True)\nexcept MemoryError:\n print("bounded",flush=True)')
  self.assertEqual(p.stdout.readline().strip(),'bounded');self.assertEqual(p.wait(timeout=10),0)
 def test_close_terminates_and_is_idempotent(self):
  p=self.launch('import time;print("ready",flush=True);time.sleep(60)');self.assertEqual(p.stdout.readline().strip(),'ready')
  self.assertIsNone(p.poll());p.close();p.close();self.assertIsNotNone(p.poll())
if __name__=='__main__':unittest.main()
