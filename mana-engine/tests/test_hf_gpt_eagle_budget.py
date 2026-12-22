import json
from pathlib import Path
import struct
import tempfile
import unittest

from mana_engine.backends.gpt_oss.hf_gpt_eagle_budget import eagle_gpu_reserve


class EagleBudgetTests(unittest.TestCase):
    def checkpoint(self, root):
        (root / "config.json").write_text(json.dumps(dict(
            num_key_value_heads=8, head_dim=128, draft_vocab_size=32000)), encoding="utf-8")
        metadata = json.dumps({
            "embed_tokens.weight": {"data_offsets": [0, 64]},
            "fc.weight": {"data_offsets": [64, 96]},
        }).encode()
        (root / "model.safetensors").write_bytes(struct.pack("<Q", len(metadata)) + metadata + bytes(96))
        return dict(hidden_size=2880, num_hidden_layers=36, vocab_size=201088)

    def test_reserves_full_embedding_and_all_context_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = self.checkpoint(root)
            result = eagle_gpu_reserve(root, target, 4096, 1)
            self.assertEqual(result["checkpoint_payload_bytes"], 96)
            self.assertEqual(result["draft_kv_bytes"], 2 * 4096 * 8 * 128 * 2)
            self.assertEqual(result["auxiliary_bytes"], 4096 * 3 * 2880 * 2)
            self.assertEqual(result["total_bytes"], sum(v for k, v in result.items() if k != "total_bytes"))
            deeper = eagle_gpu_reserve(root, target, 4096, 3)
            self.assertGreater(deeper["total_bytes"], result["total_bytes"])

    def test_rejects_offsets_outside_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = self.checkpoint(root)
            path = root / "model.safetensors"
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "offsets"):
                eagle_gpu_reserve(root, target, 4096, 1)

    def test_rejects_unbounded_header_before_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = self.checkpoint(root)
            (root / "model.safetensors").write_bytes(struct.pack("<Q", 2**63))
            with self.assertRaisesRegex(ValueError, "header length"):
                eagle_gpu_reserve(root, target, 4096, 1)


if __name__ == "__main__":
    unittest.main()
