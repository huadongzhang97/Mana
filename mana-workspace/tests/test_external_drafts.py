import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mana.serving import auxiliary
from mana_engine.api import resolve_spec
from mana_engine.dependencies import model_target


class DraftRouting(unittest.TestCase):
    def test_compatible_formats(self):
        for family, key, fmt, component in (
                ("gpt-oss","gpt-oss-120b","safetensors","gpt_eagle"),
                ("minimax","MiniMax-M2.7","gguf","minimax")):
            spec=dict(path="target",family=family,format=fmt,settings=dict(speculative=True))
            with self.assertRaises(ValueError):
                resolve_spec(spec,check_files=False)
            spec["draft_path"]="draft"
            enabled=resolve_spec(spec,check_files=False)
            self.assertIn(component,model_target(enabled))
            self.assertTrue(enabled["capabilities"]["speculative"])
            self.assertFalse(resolve_spec(dict(spec,format="gguf" if fmt=="safetensors" else "safetensors",
                                               settings={}),check_files=False)["capabilities"]["speculative"])
            for settings in (dict(gpu_mode="layer"),dict(reproducible=True)):
                with self.assertRaises(ValueError):
                    resolve_spec(dict(spec,settings=dict(settings,speculative=True)),check_files=False)
            if family=="minimax":
                self.assertFalse(enabled["settings"]["prefix_cache"])
                self.assertEqual(enabled["settings"]["context"],2048)
                with self.assertRaisesRegex(ValueError,"2048"):
                    resolve_spec(dict(spec,settings=dict(speculative=True,context=2049)),check_files=False)

    def test_ready_only_with_complete_matching_pair(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"config.json").write_bytes(b"{}")
            key="gpt-oss-120b"
            folder=root/".drafts"/key/"EAGLE3"
            folder.mkdir(parents=True)
            pairs=(("model.safetensors",b"weights"),("config.json",b"{}"))
            files=tuple((name,len(data),hashlib.sha256(data).hexdigest()) for name,data in pairs)
            descriptor=("EAGLE3","test/fixtures","a"*40,files)
            def discover():
                return auxiliary.discover_draft(key,"gpt-oss","safetensors",root,root,[])
            with patch.dict(auxiliary.DRAFTS,{key:descriptor}), patch("mana_engine.api.validate_draft") as validate:
                for name,data in pairs:
                    (folder/name).write_bytes(data)
                info,path=discover()
                self.assertEqual((info["state"],path),("ready",folder))
                validate.assert_called_once()
                (folder/"model.safetensors").write_bytes(b"damaged")
                self.assertEqual(discover()[0]["state"],"invalid")
                (folder/"config.json").unlink()
                self.assertFalse(auxiliary.draft_present(dict(auxiliary=info,draft_path=str(folder))))

    def test_known_mtp_downloads(self):
        for name in ("GLM-5.3-Flash","DeepSeek-V4-Flash"):
            key=auxiliary.checkpoint(name+"-GGUF/UD-Q4_K_XL")
            kind,repo,_,files=auxiliary.DRAFTS[key]
            self.assertEqual(kind,"MTP")
            self.assertTrue(repo.startswith("ggml-org/"))
            self.assertTrue(files[0][0].endswith(".gguf"))
