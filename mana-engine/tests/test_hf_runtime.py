import json
import struct
import tempfile
import unittest
from pathlib import Path

from mana_engine.backends.shared.hf_runtime import HFIndex


class HFIndexTests(unittest.TestCase):
    def make(self, root):
        config=dict(model_type='gpt_oss',num_hidden_layers=1,num_local_experts=2,max_position_embeddings=128)
        (root/'config.json').write_text(json.dumps(config))
        header={};offset=0
        for name in ('gate_up_proj_blocks','gate_up_proj_scales','gate_up_proj_bias',
                     'down_proj_blocks','down_proj_scales','down_proj_bias'):
            key='model.layers.0.mlp.experts.'+name
            header[key]=dict(dtype='U8',shape=[2,8],data_offsets=[offset,offset+16]);offset+=16
        raw=json.dumps(header).encode()
        (root/'model.safetensors').write_bytes(struct.pack('<Q',len(raw))+raw+bytes(range(offset)))
        mapping={n:'model.safetensors' for n in header}
        (root/'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=mapping)))
        return header

    def test_fused_slice_and_descriptor_ranges(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.make(root);index=HFIndex(root)
            self.assertEqual(len(index.groups),2)
            for name,t in index.groups[0,0].items():
                other=index.groups[0,1][name]
                self.assertEqual(other.offset,t.offset+8)
                self.assertEqual(other.shape,(8,))
                self.assertEqual(other.nbytes,8)
            index.descriptor().validate_files(root)

    def test_truncated_shard_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.make(root);p=root/'model.safetensors';p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):HFIndex(root)

    def test_index_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);header=self.make(root)
            (root/'model.safetensors.index.json').write_text(json.dumps(dict(weight_map={n:'../model.safetensors' for n in header})))
            with self.assertRaises(ValueError):HFIndex(root)

    def test_unknown_architecture_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.make(root)
            (root/'config.json').write_text('{"model_type":"unknown"}')
            with self.assertRaises(ValueError):HFIndex(root)


if __name__=='__main__':unittest.main()
