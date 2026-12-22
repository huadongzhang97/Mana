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

    def test_storage_guards_and_case_sensitive_ids(self):
        self.current=self.agent_owner=None
        other=self.root/self.folder.name.lower()
        if not other.exists():
            other.mkdir()
            (other/"weights.gguf").write_bytes(b"fixture")
            models=self.refresh()
            self.assertEqual(len(models),2)
            self.assertNotEqual(models[0]["id"],models[1]["id"])
        (self.folder/"another.safetensors").write_bytes(b"unrelated")
        with self.assertRaisesRegex(ValueError,"mixed"):
            self.library.remove(self.model["id"])
        folder=self.root/"qwen-mixed"
        folder.mkdir()
        for variant in ("q4","q8"):
            (folder/(variant+".gguf")).write_bytes(b"single")
        model=next(m for m in self.refresh() if Path(m["path"])==folder)
        with self.assertRaisesRegex(ValueError,"mixed"):
            self.library.remove(model["id"])
        item=CATALOG[0]
        stage=self.root/(".mana-download-"+item["id"]+"-"+"a"*40)
        stage.mkdir()
        part=stage/"weights.gguf.part"
        part.write_bytes(b"partial")
        (stage/"notes.txt").write_text("keep")
        def preview():
            return next(x for x in self.library.storage()["items"] if x["folder"]==str(stage))
        before=preview()
        part.write_bytes(b"longer partial")
        with self.assertRaises(ValueError):
            self.library.storage(before["id"],before["confirmation"])
        now=preview()
        self.current=self.model
        with self.assertRaises(ValueError):
            self.library.storage(now["id"],now["confirmation"])
        self.current=None
        self.library.storage(now["id"],now["confirmation"])
        self.assertFalse(part.exists())
        self.assertTrue((stage/"notes.txt").exists())

    def test_managed_prepared_and_draft_cleanup(self):
        from mana_engine import layout
        from mana_engine.backends.shared.native_import import receipt_path
        self.current=self.agent_owner=None
        with patch.object(layout,"RUNTIME_ROOT",self.root/"local"):
            folder=self.root/".mana-engine-prepared"/("model-"+self.model["id"])
            folder.mkdir(parents=True)
            (folder/"model.gguf").write_bytes(b"prepared")
            receipt=receipt_path(self.folder)
            receipt.parent.mkdir(parents=True,exist_ok=True)
            receipt.write_text(json.dumps(dict(schema=1,source=dict(path=str(self.folder)),
                output=str(folder),files=[dict(name="model.gguf")])),encoding="utf8")
            draft=auxiliary.DRAFTS[self.key]
            target=self.root/".drafts"/self.key/draft[0]
            target.mkdir(parents=True)
            file=target/Path(draft[3][0][0]).name
            file.write_bytes(b"draft")
            for kind in ("Prepared weights","Auxiliary model"):
                row=next(x for x in self.library.storage()["items"] if x["kind"]==kind)
                self.library.storage(row["id"],row["confirmation"])
            self.assertFalse(receipt.exists())
            self.assertFalse(folder.exists())
            self.assertFalse(file.exists())
            self.assertTrue((self.folder/"0.safetensors").exists())
            self.assertFalse(self.models[0]["prepared"])
            self.assertTrue(self.library.preview(self.models[0]["id"])["destinations"])

    def test_verify_original_and_retry(self):
        path=self.folder/"0.safetensors"
        receipt=path.with_name(path.name+".verified.json")
        receipt.write_text(json.dumps({"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}))
        with patch("threading.Thread.start"):
            self.library.start_local("verify",self.model["id"],None)
            self.library._drain()
            self.assertEqual(self.library.status()["state"],"completed")
            path.write_bytes(b"changed")
            self.library.start_local("verify",self.model["id"],None)
            self.library._drain()
            self.assertEqual(self.library.status()["state"],"failed")
            path.write_bytes(b"fixture")
            self.library.retry(self.library.status()["task_id"])
            self.library._drain()
            self.assertEqual(self.library.status()["state"],"completed")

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
            with patch("urllib.request.urlopen",side_effect=lambda *a, **kw: Response(b"bad!")) as fetch:
                self.library._drain()
            self.assertFalse(dest.exists())
            self.assertIn("SHA256 mismatch",self.library.status()["error"])
            self.assertFalse(self.model["speculative"])
            self.assertEqual(fetch.call_count,2)
            self.assertTrue((dest.parent.parent/".partial-MTP"/"mtp-test.gguf.part").exists())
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
