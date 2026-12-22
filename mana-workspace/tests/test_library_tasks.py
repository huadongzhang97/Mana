import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from mana.serving import auxiliary
from mana.serving.library import CATALOG, ModelLibrary, manifest
from mana.serving.catalog import discover


class LocalTasks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.roots = [str(self.root)]
        self.lock = threading.RLock()
        self.installation = {"state": "idle"}
        self.library = ModelLibrary(self)
        self.key = "Qwen4-35B-A3B"
        folder = self.root / (self.key + "-Original-BF16")
        folder.mkdir()
        (folder / "config.json").write_text('{"model_type":"qwen4_moe"}')
        (folder / "model.safetensors.index.json").write_text('{"weight_map":{"x":"0.safetensors"}}')
        (folder / "0.safetensors").write_bytes(b"fixture")
        self.folder = folder
        self.model = self.refresh()[0]

    def refresh(self):
        self.models = discover(self.roots)
        return self.models

    def test_flash_1214_downloads_pin_target_and_separate_draft(self):
        key = "DeepSeek-V4.1-Flash-1214"
        kind, repo, rev, files = auxiliary.DRAFTS[key]
        name, size, sha = files[0]
        self.assertEqual((kind, name), ("DSpark", "dspark-" + key + "-Q8_0.gguf"))
        self.assertNotEqual(sha, auxiliary.DRAFTS[key.replace("1214","1017")][3][0][2])
        rows = [r for r in CATALOG if r["model"] == key]
        self.assertEqual({r["variant"] for r in rows}, {"UD-IQ1_S","UD-IQ2_XXS","UD-IQ3_XXS","UD-IQ3_S"})
        self.assertEqual(len(CATALOG), len({r["id"] for r in CATALOG}))
        for row in rows:
            self.assertEqual((row["repo"], row["revision"]), (repo, rev))
            self.assertEqual(row["draft"], dict(kind=kind, size=size))
            weight = dict(rfilename=row["selector"] + "/shard.gguf",size=row["weight_bytes"],lfs=dict(sha256="a"*64))
            info = dict(sha=rev, siblings=[dict(rfilename=name,size=size), weight])
            self.assertEqual([f[1] for f in manifest(row,info)[1]], ["shard.gguf"])
            with self.assertRaisesRegex(ValueError,"revision"):
                manifest(row,dict(info,sha="b"*40))
            weight["size"] -= 1
            with self.assertRaisesRegex(ValueError,"size"):
                manifest(row, info)

    def test_flash_draft_selected_by_header_and_removed(self):
        key = "DeepSeek-V4.1-Flash-1214"
        older = key.replace("1214","1017")
        folder = self.root / "DeepSeek-V4.1-Flash-GGUF"
        folder.mkdir()
        (folder/"weights.gguf").touch()
        wrong = self.root/".drafts"/older/"DSpark"/auxiliary.DRAFTS[older][3][0][0]
        wrong.parent.mkdir(parents=True)
        wrong.write_bytes(b"older")
        def entry():
            return next(m for m in self.refresh() if m["family"] == "deepseek41")
        with patch("mana.serving.catalog.inspect_gguf", return_value=(1024,"","shared",key)), \
             patch("mana_engine.api.validate_draft") as validate:
            self.assertEqual(entry()["auxiliary"]["state"], "missing")
            validate.assert_not_called()
            draft = folder / auxiliary.DRAFTS[key][3][0][0]
            draft.write_bytes(b"fixture")
            self.assertEqual(entry()["draft_path"], str(draft))
            self.assertTrue(entry()["speculative"])
            draft.unlink()
            self.assertFalse(entry()["speculative"])
            # A repository checkout may have its draft at the top level.
            # A removal preview must list only the target shards.
            nested = folder / "UD-IQ2_XXS"
            nested.mkdir()
            (folder / "weights.gguf").rename(nested / "weights.gguf")
            draft.write_bytes(b"fixture")
            self.current = self.agent_owner = None
            row = entry()
            self.assertTrue(row["speculative"])
            self.assertEqual(self.library.remove(row["id"])["files"], [str(Path(nested.name)/"weights.gguf")])

    def test_preview_and_prepare(self):
        ident = self.model["id"]
        plan = self.library.preview(ident)
        self.assertEqual(plan["destinations"][0]["source_bytes"], 7)
        self.assertFalse(self.model["available"])
        with self.assertRaisesRegex(ValueError, "matching"):
            self.library.start_local("prepare", ident, self.roots[0], "arbitrary")
        with self.assertRaisesRegex(ValueError, "configured"):
            self.library.start_local("prepare", ident, str(self.root.parent))
        ref = self.root / (self.key + "-GGUF")
        self.models.append(dict(id="ref", name=ref.name, path=str(ref), family="qwen", format="gguf"))
        ref.mkdir()
        with patch("threading.Thread.start"):
            for _ in range(2):
                self.library.start_local("prepare", ident, self.roots[0], "ref")
            self.assertTrue(self.library.pending_local())
            self.assertEqual(len(self.library.status()["jobs"]), 1)
        def prepare(source, *, output, reference, progress):
            self.assertEqual(Path(reference), ref)
            self.assertEqual(Path(output).parent, self.root / ".mana-engine-prepared")
            progress("packing", 42, 100)
            self.assertEqual(self.library.status()["done"], 42)
        with patch("mana_engine.api.prepare_model",side_effect=prepare):
            self.library._drain()
        self.assertEqual(self.library.status()["state"],"completed")
        self.assertFalse(self.library.pending_local())

    def test_pinned_download_and_failure(self):
        ident = self.model["id"]
        payload = b"test"
        draft = ("MTP","test/qwen","a"*40,(("MTP/mtp-test.gguf",4,hashlib.sha256(payload).hexdigest()),))
        class Response(io.BytesIO):
            status = 200
        with patch.dict(auxiliary.DRAFTS,{self.key:draft}),patch("threading.Thread.start"):
            self.refresh()
            self.library.start_local("auxiliary",ident,self.roots[0])
            dest=self.root/".drafts"/self.key/"MTP"/"mtp-test.gguf"
            with patch("urllib.request.urlopen",return_value=Response(b"bad!")):
                self.library._drain()
            self.assertFalse(dest.exists())
            self.assertIn("SHA256 mismatch",self.library.status()["error"])
            self.assertFalse(self.model["speculative"])
            (dest.parent.parent/".partial-MTP"/"mtp-test.gguf.part").unlink()
            self.library.start_local("auxiliary",ident,self.roots[0])
            with patch("urllib.request.urlopen",return_value=Response(payload)):
                self.library._drain()
            self.assertEqual(self.library.status()["state"],"completed")
            self.assertEqual(dest.read_bytes(),payload)
            self.assertEqual(self.models[0]["auxiliary"]["state"],"pending")
            self.assertFalse(self.models[0]["speculative"])

    def test_separate_manifest_and_validators(self):
        info=dict(sha="c"*40,siblings=[dict(rfilename=p,size=10)
                  for p in ("x.gguf","MTP/mtp.gguf","dspark-x.gguf")])
        _, files=manifest(dict(selector="x.gguf",format="gguf"),info)
        self.assertEqual([f[1] for f in files],["x.gguf"])
        for _, _, rev, entries in auxiliary.DRAFTS.values():
            self.assertRegex(rev,r"^[a-f0-9]{40}$")
            for _, size, sha in entries:
                self.assertGreater(size,0)
                self.assertRegex(sha,r"^[a-f0-9]{64}$")
