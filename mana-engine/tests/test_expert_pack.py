import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from mana_engine.core.expert_pack import prepare, validate_pack, SECTOR


class ExpertPackTests(unittest.TestCase):
    def fixture(self, root):
        (root / "pack").mkdir()
        # Deliberately nonadjacent role tensors: 2 experts, 3 roles, 7 bytes per role.
        source = bytes(range(128))
        p = root / "weights.gguf"
        p.write_bytes(source)
        entry = dict(name=p.name, size=len(source), sha256=hashlib.sha256(source).hexdigest())
        p.with_name(p.name + ".verified.json").write_text(json.dumps(dict(entry, mtime_ns=p.stat().st_mtime_ns)))
        (root / "qwen.json").write_text(json.dumps(dict(quantization="GSQ-RCO-Q2_0", pack="pack", gguf=[entry])))
        (root / "pack/native_experts.txt").write_text(
            "# strata native experts v3: (n_expert 2, total 42)\n0 42 42 0 21 5 40 90\n")
        return source

    def test_gguf_without_native_index_skips_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "qwen.json").write_text(json.dumps(dict(
                format="gguf", quantization="GSQ-RCO-Q2_0")), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "existing packed expert index"):
                prepare(root, root / "weights.meshpack")
            self.assertFalse((root / "weights.meshpack").exists())

    def test_exact_role_order_padding_and_model_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.fixture(root)
            output = root / "weights.meshpack"
            receipt = prepare(root, output)
            self.assertEqual(validate_pack(root, output), receipt)
            data = output.read_bytes()
            self.assertEqual(len(data), 3 * SECTOR)
            for e in range(2):
                expected = b"".join(source[off + e * 7:off + (e + 1) * 7] for off in (5, 40, 90))
                self.assertEqual(data[(e + 1) * SECTOR:(e + 1) * SECTOR + 21], expected)
                self.assertEqual(data[(e + 1) * SECTOR + 21:(e + 2) * SECTOR], bytes(SECTOR - 21))
            self.assertEqual(hashlib.sha256(data).hexdigest(), receipt["sha256"])
            with self.assertRaisesRegex(ValueError, "immutable"):
                prepare(root, output)
            index = root / "pack/native_experts.txt"
            index.write_text(index.read_text().replace("5 40 90", "6 40 90"))
            with self.assertRaisesRegex(ValueError, "does not match"):
                validate_pack(root, output)

    def test_truncation_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            output = root / "weights.meshpack"
            prepare(root, output)
            output.write_bytes(output.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "does not match"):
                validate_pack(root, output)

    def test_modified_input_and_unsupported_layout_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            source = root / "weights.gguf"
            source.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "unverified"):
                prepare(root, root / "weights.meshpack")


if __name__ == "__main__":
    unittest.main()
