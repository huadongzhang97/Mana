import os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from mana_engine.core.weight_runtime import ShardReader

class PackedReadTests(unittest.TestCase):
    def test_exact_adjacency_preserves_layout_and_reduces_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data=bytes(range(251))*100
            (root/'a').write_bytes(data);(root/'b').write_bytes(data[::-1])
            specs=[SimpleNamespace(file=f,offset=o,nbytes=n) for f,o,n in
                   [('a',13,401),('a',414,993),('a',1407,257),('a',2000,39),('b',5,101)]]
            outputs=[];calls=[]
            for merge in ('0','1'):
                with patch.dict(os.environ,MANA_ENGINE_PACKED_READS=merge):reader=ShardReader(root,False)
                try:
                    out=bytearray(sum(x.nbytes for x in specs));reader.read_packed(specs,out)
                    outputs.append(out);calls.append(reader.calls)
                    self.assertEqual(reader.logical_bytes,len(out))
                finally:reader.close()
            expected=b''.join((root/x.file).read_bytes()[x.offset:x.offset+x.nbytes] for x in specs)
            self.assertEqual(outputs,[expected,expected]);self.assertEqual(calls,[5,3])
    def test_bad_geometry_rejected_before_read_and_eof_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'a').write_bytes(b'abcd');reader=ShardReader(root,False)
            try:
                with self.assertRaises(ValueError):reader.read_packed([SimpleNamespace(file='a',offset=0,nbytes=9)],bytearray(4))
                self.assertEqual(reader.calls,0)
                with self.assertRaises(IOError):reader.read_packed([SimpleNamespace(file='a',offset=0,nbytes=9)],bytearray(9))
                with self.assertRaises(ValueError):reader.read_packed([SimpleNamespace(file='../escape',offset=0,nbytes=1)],bytearray(1))
            finally:reader.close()

    @unittest.skipUnless(os.name=='nt','Windows direct I/O acceptance')
    def test_direct_reads_keep_alignment_and_exact_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);payload=bytes(range(251))*70000;(root/'a').write_bytes(payload)
            specs=[SimpleNamespace(file='a',offset=29,nbytes=5*2**20),
                   SimpleNamespace(file='a',offset=29+5*2**20,nbytes=6*2**20)]
            results=[]
            for mode in ('0','1'):
                with patch.dict(os.environ,MANA_ENGINE_PACKED_READS=mode):reader=ShardReader(root,True)
                try:
                    out=bytearray(11*2**20);reader.read_packed(specs,out)
                    self.assertEqual(out,payload[29:29+len(out)])
                    results.append((reader.logical_bytes,reader.read_bytes,reader.calls))
                finally:reader.close()
            self.assertEqual(results[0][0],results[1][0]);self.assertLessEqual(results[1][1],results[0][1])
