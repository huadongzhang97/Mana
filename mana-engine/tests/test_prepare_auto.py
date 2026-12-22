import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from mana_engine.prepare import preparation_kind, preparation_plan, prepare_model


class PrepareTests(unittest.TestCase):
    def test_supported_conversions(self):
        self.assertEqual(preparation_kind(dict(model_type="qwen4_exp", quantization_config={"quant_method":"fp8"})), "qwen-fp8")
        self.assertEqual(preparation_kind(dict(model_type="qwen4_moe")), "qwen-bf16")
        self.assertEqual(preparation_kind(dict(model_type="deepseek_v4",expert_dtype="fp4",
                         quantization_config={"scale_fmt":"ue8m0"})), "deepseek-native")
        self.assertIsNone(preparation_kind(dict(model_type="other")))

    def test_plan_does_not_write_and_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            model=root/"model"
            model.mkdir()
            (model/"config.json").write_text(json.dumps(dict(model_type="qwen4_moe")))
            (model/"model.safetensors.index.json").write_text('{"weight_map":{"w":"w.safetensors"}}')
            (model/"w.safetensors").write_bytes(b"weights")
            p=preparation_plan(model)
            self.assertEqual(p["source_bytes"],7)
            self.assertFalse(Path(p["output"]).exists())
            with self.assertRaises(ValueError):
                preparation_plan(model,model)
            with self.assertRaisesRegex(ValueError,"reference"):
                prepare_model(model)
            receipt=dict(output=p["output"],files=[dict(bytes=7)])
            events=[]
            with patch("mana_engine.prepare.resolve_import",return_value=receipt):
                self.assertEqual(prepare_model(model,progress=lambda *args:events.append(args)),receipt)
            self.assertEqual(events[-1],("ready",1,1))
            self.assertFalse(Path(p["output"]).exists())
