"""Offline end-to-end discovery and download checks for community checkpoints."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from tests.checkpoint_fixtures import gguf_model, safe_model
from mana.serving.catalog import discover
from mana.serving.library import ModelLibrary, public_variants
from mana_engine.api import detect_model, resolve_spec, HF_FAMILIES, GGUF_FAMILIES


class Community(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.roots = [str(self.root)]
        self.lock = threading.RLock()
        self.directory = self.root
        self.library = ModelLibrary(self)
        self.repo = "someone/custom-weights"
        self.sha = "a"*40
        self.body = gguf_model()

    def refresh(self):
        self.models = discover(self.roots)
        return self.models

    def test_renamed_gguf_all_backends(self):
        profiles = {"qwen4exp":"qwen8", "deepseek41":"shared", "deepseek4":"shared",
                    "minimax-m2":"route8","mimo2":"route8","gpt-oss":"route4","glm5-next":"route8"}
        self.assertEqual(set(profiles),set(GGUF_FAMILIES))
        for i,(arch,profile) in enumerate(profiles.items()):
            with self.subTest(arch=arch):
                folder=self.root/f"Qwen-incompatible-name-{i}"
                folder.mkdir()
                (folder/"unnamed.gguf").write_bytes(gguf_model(arch,4 if arch=="gpt-oss" else 8,"1214"))
                (folder/"mmproj-test.gguf").write_bytes(b"companion")
                (folder/"mtp-bad.gguf").write_bytes(b"wrong")
                row,=discover([folder])
                self.assertEqual(row["compatibility"],"compatible")
                self.assertEqual(row["family"],GGUF_FAMILIES[arch])
                self.assertEqual(row["native_profile"],profile)
                self.assertFalse(row["speculative"])
                self.assertEqual(resolve_spec(dict(path=str(folder),family="auto",format="auto"))["family"],row["family"])
                if arch=="deepseek41":
                    self.assertEqual(row["checkpoint"],"DeepSeek-V4.1-Flash-1214")
                    (folder/"unnamed.gguf").write_bytes(gguf_model(arch,6))
                    self.assertFalse(discover([folder])[0]["auxiliary"])

    def test_auto_dispatch_uses_the_matching_gguf_worker(self):
        from mana_engine.serving.engines import with_engine
        for arch, family in GGUF_FAMILIES.items():
            with self.subTest(arch=arch):
                folder=self.root/arch[::-1]
                folder.mkdir()
                width = {"gpt-oss":4,"deepseek41":6,"deepseek4":6}.get(arch,8)
                (folder/"unknown.gguf").write_bytes(gguf_model(arch,width))
                worker = ("mana_engine.backends.deepseek41.runtime.DeepSeek41Model" if family=="deepseek41"
                          else "mana_engine.backends.shared.gguf_runtime.NativeGGUFModel")
                with patch(worker) as factory:
                    actual=with_engine(dict(path=str(folder),family="auto",format="auto"), lambda x:x,
                                       chat_class=lambda model,backend,settings,tool_family:tool_family)
                    self.assertEqual(actual,family)
                    self.assertEqual(factory.call_args.args[0],str(folder))
                    factory.return_value.close.assert_called_once()

    def test_all_original_formats(self):
        self.assertEqual(set(HF_FAMILIES),{"qwen4_moe","qwen4_exp","deepseek_v4","minimax_m2","gpt_oss","mimo_v2","glm5_next"})
        for i,(kind,family) in enumerate(HF_FAMILIES.items()):
            with self.subTest(kind=kind):
                folder=self.root/f"社区-{i}"
                folder.mkdir()
                safe_model(folder,kind,10 if kind=="qwen4_exp" else 8)
                row,=discover([folder])
                self.assertEqual((row["family"],row["compatibility"]),(family,"compatible"))
                if family=="qwen":
                    self.assertEqual(row["prepare_kind"],"qwen-bf16")
                    self.assertFalse(row["available"])
                (folder/"0.safetensors").write_bytes(b"truncated")
                self.assertEqual(discover([folder])[0]["compatibility"],"unsupported")

    def test_bad_models_and_changed_files(self):
        folder=self.root/"DeepSeek-V4.1-Flash-1214"
        folder.mkdir()
        file=folder/"weights.gguf"
        for body in (gguf_model("unknown"),gguf_model(width=7),self.body[:-1],
                     gguf_model(extra={"general.type":"adapter"}),gguf_model(extra={"split.count":2})):
            file.write_bytes(body)
            row,=self.refresh()
            self.assertFalse(row["available"])
            self.assertFalse(row["auxiliary"])
            self.assertEqual(row["compatibility"],"unsupported")
        file.write_bytes(gguf_model(width=10))
        row,=self.refresh()
        self.assertEqual((row["checkpoint"],row["native_profile"]),("Qwen3.8-Flash-Next","qwen"))
        with self.assertRaises(ValueError):
            resolve_spec(dict(path=str(folder),family="glm",format="auto"))
        safe_model(folder)
        self.assertFalse(self.refresh()[0]["available"])

    def listing(self):
        names=["sub/community.gguf","sub/mtp-x.gguf","x-00001-of-00002.gguf","setup.py","../escape.gguf",
               "adapter_model.safetensors","MTP/other.gguf","unverified.gguf"]
        return dict(sha=self.sha,siblings=[dict(rfilename=n,size=len(self.body),
                    lfs=dict(sha256=hashlib.sha256(self.body).hexdigest()) if n!="unverified.gguf" else {})
                    for n in names])

    def test_import_resume_and_recognition(self):
        calls=[]
        def fetch(req,**kwargs):
            calls.append(req.full_url)
            return io.BytesIO(json.dumps(self.listing()).encode())
        class Response(io.BytesIO):
            status=200
        with patch("mana.serving.library.urlopen",side_effect=fetch),patch("threading.Thread.start"):
            item,=public_variants(self.repo)["variants"]
            self.assertEqual(item["variant"],"sub/community.gguf")
            job=self.library.start_public(item["id"],self.root,repo=self.repo,revision=self.sha)
            self.library=ModelLibrary(self)
            self.library.control("resume",job["task_id"])
            with patch("urllib.request.urlopen",return_value=Response(self.body)):
                self.library._drain()
            self.assertIn("/revision/"+self.sha,calls[-1])
            self.assertEqual(self.library.status()["state"],"completed",self.library.status())
            row,=self.models
            self.assertEqual(row["family"],"qwen")
            self.assertEqual(row["source"]["repo"],self.repo)
            self.assertEqual(row["compatibility"],"compatible")
            self.assertFalse(list(self.root.rglob("*.py")))

    def test_gpt_oss_draft_is_not_inferred_from_a_name(self):
        model=self.root/"gpt-oss-120b-mislabelled"
        model.mkdir()
        safe_model(model, "gpt_oss")
        row,=self.refresh()
        self.assertFalse(row["auxiliary"])
        self.assertFalse(row["speculative"])

    def test_sharded_variants_and_safetensors(self):
        from mana.serving.library import _variants
        info = self.listing()
        info["siblings"].extend(dict(rfilename=name,size=500,lfs=dict(sha256="f"*64)) for name in (
            "quant/test-00001-of-00002.gguf","quant/test-00002-of-00002.gguf",
            "weights.safetensors","config.json","model.safetensors.index.json","tokenizer.json",
            "README.md","modeling.py","adapter_model.bin"))
        variants = {row["variant"]:row for row in _variants(self.repo,info)}
        self.assertEqual(set(variants), {"Safetensors", "sub/community.gguf", "quant/test.gguf"})
        self.assertEqual(variants["quant/test.gguf"]["count"], 2)
        self.assertEqual({f[1] for f in variants["Safetensors"]["files"]},
                         {"weights.safetensors","config.json","model.safetensors.index.json","tokenizer.json"})

    def test_mismatched_download_stays_in_staging(self):
        self.body = gguf_model("unknown")
        class Response(io.BytesIO):
            status=200
        with patch("mana.serving.library.urlopen",side_effect=lambda *a,**k: Response(json.dumps(self.listing()).encode())), \
                patch("threading.Thread.start"),patch("urllib.request.urlopen",return_value=Response(self.body)):
            item,=public_variants(self.repo)["variants"]
            self.library.start_public(item["id"],self.root,repo=self.repo,revision=self.sha)
            self.library._drain()
            self.assertEqual(self.library.status()["state"],"failed")
            self.assertFalse(self.refresh())
            self.assertTrue(list(self.root.glob(".mana-download-hf-*")))

    def test_bad_repo_or_changed_snapshot(self):
        with patch("mana.serving.library.urlopen") as remote:
            for bad in ("../test","a/b/c","https://evil.example","a/b?file","a\\b","user/..",None):
                with self.assertRaises(ValueError):
                    public_variants(bad)
            remote.assert_not_called()
            remote.return_value=io.BytesIO(json.dumps(self.listing()).encode())
            with patch("threading.Thread.start"):
                self.library.start_public("hf-"+"c"*24,self.root,repo=self.repo,revision="d"*40)
                self.library._drain()
            self.assertEqual(self.library.status()["state"],"failed")
            self.assertFalse(list(self.root.rglob("*.gguf")))
