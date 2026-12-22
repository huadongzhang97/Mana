import os
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mana_engine.backends.shared.context_cache import ContextCache, HEADER, host_reservation


class ContextSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = self.new_cache("one")
        self.tokens = list(range(1024))
        self.data = b"abcd"*4096

    def new_cache(self, identity):
        cache = ContextCache(identity,32768,40000,Path(self.tmp.name))
        self.addCleanup(cache.close)
        return cache

    def store(self, tokens, write=True):
        offer = self.cache.offer(tokens,len(self.data))
        self.assertIn("name",offer)
        self.cache.entries[self.cache.transfer].buf[:] = self.data
        self.cache.transferred(True,True)
        if write:
            self.cache.submit()
            self.cache._reap(wait=True)
            self.assertEqual(self.cache.last_write["bytes"],len(self.data))

    def test_longest_exact_prefix_and_reload(self):
        self.store(self.tokens)
        self.store(self.tokens+[55])
        other = self.new_cache("one")
        info = other.lookup(self.tokens+[55,81])
        self.assertEqual((info["tier"],info["tokens"]),("ssd",1025))
        self.assertEqual(other.entries[other.transfer].buf,self.data)
        other.transferred(False,True)
        self.assertEqual(other.lookup(self.tokens+[55,82])["tier"],"ram")
        self.assertEqual(other.lookup([-1]+self.tokens[1:]+[55,82]),{})
        self.assertEqual(self.new_cache("different checkpoint").lookup(self.tokens+[55,81]),{})

    def test_integrity_and_namespace_binding(self):
        self.store(self.tokens)
        self.cache.reset()
        path,key = next(self.cache._files())
        other = self.new_cache("different checkpoint")
        other._path(key).write_bytes(path.read_bytes())
        self.assertEqual(other.lookup(self.tokens+[1]),{})
        with path.open("r+b") as f:
            f.seek(HEADER.size)
            f.write(b"xxxx")
        self.assertEqual(self.cache.lookup(self.tokens+[1]),{})
        path.write_bytes(b"partial")
        self.assertEqual(self.cache.lookup(self.tokens+[1]),{})
        self.assertFalse(self.cache.entries)

    def test_mtp_checkpoint_namespace_binds_draft_contents_and_mode(self):
        draft = Path(self.tmp.name)/'draft.gguf'
        draft.write_bytes(b'head-a')
        job = dict(context=16384, chunk=2048, expert_execution='gpu', gpu_mode='single',
                   cpu_experts=0, cpu_threads=16, managed=True)
        model = SimpleNamespace(job=job, build={'engine_sha256':'build'}, context_cache_scope='test',
                                index=SimpleNamespace(files=[],first_shard=draft),
                                plan={'ram_headroom_bytes':0},execution={'environment':{}})
        def namespace():
            cache=ContextCache.for_model(model,None)
            self.addCleanup(cache.close)
            return cache.namespace
        ordinary = namespace()
        job.update(mtp_model=str(draft),draft_tokens=1,draft_gpu_cache_bytes=0)
        head_a = namespace()
        self.assertNotEqual(ordinary,head_a)
        self.assertEqual(namespace(),head_a)
        draft.write_bytes(b'head-b')
        self.assertNotEqual(namespace(),head_a)

    def test_reservation_and_disk_limit(self):
        for i in range(4):
            self.store([i]*1024)
        self.assertLessEqual(sum(s.size for s in self.cache.entries.values()),self.cache.ram_limit)
        self.assertLessEqual(sum(p.stat().st_size for p,_ in self.cache._files()),self.cache.disk_limit)
        self.assertEqual(self.cache.offer(self.tokens,32769),{})
        with patch.dict(os.environ, MANA_ENGINE_CONTEXT_RAM_MIB="4096"):
            self.assertEqual(host_reservation(8),1024**3)

    def test_disk_error_keeps_memory_and_clear_removes_persisted_state(self):
        with patch("mana_engine.backends.shared.context_cache.os.fsync",side_effect=OSError("disk full")):
            self.store(self.tokens,write=False)
            self.cache.submit()
            self.cache._reap(wait=True)
        self.assertIn("error",self.cache.last_write)
        self.assertFalse(list(self.cache._files()))
        self.assertEqual(self.cache.lookup(self.tokens+[8])["tier"],"ram")
        self.cache.transferred(False,True)
        self.store([90]*1024)
        self.cache.reset(delete_disk=True)
        self.assertEqual(self.cache.lookup([90]*1025),{})

    def test_busy_writer_counts_against_ram_budget(self):
        cache = self.cache
        cache.ram_limit = len(self.data)
        entered, release = threading.Event(), threading.Event()
        write = cache._write
        def slow_write(key, shm):
            entered.set()
            release.wait(10)
            return write(key,shm)
        with patch.object(cache,"_write",side_effect=slow_write):
            self.store(self.tokens,write=False)
            cache.submit()
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(cache.offer([7]*1024,len(self.data)),{})
                self.assertEqual(cache.lookup(self.tokens+[2])["tier"],"ram")
                cache.transferred(False,True)
            finally:
                release.set()
            cache._reap(wait=True)
        self.assertEqual(cache.last_write["bytes"],len(self.data))


if __name__=="__main__":
    unittest.main()
