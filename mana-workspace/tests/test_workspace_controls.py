"""Regression tests for workspace controls that change persistent state."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from mana.agent.extended_tools import AgentTools
from mana.platform.chat_context import summarize_history, working_messages
from mana.serving.library import CATALOG, manifest
from mana.serving.service import ModelManager


class ControlsTests(unittest.TestCase):
    def test_permissions_and_visible_activity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            work=root/"work"
            work.mkdir()
            def call(name, **args):
                return dict(id="step",function=dict(name=name,arguments=args))
            for mode in ("ask","auto","full"):
                output=root/mode
                output.mkdir()
                asks=[]
                tools=AgentTools(dict(workspace=str(work),permission_mode=mode,extensions={"desktop":True}),
                                 output,lambda kind,info:asks.append(kind) or {"approved":False})
                result=tools.execute(call("create_file",path=mode+".txt",content="sample"))
                self.assertEqual(result["ok"],mode!="ask",result)
                self.assertEqual(bool(asks),mode=="ask")
                if mode=="auto":
                    deletion=tools.execute(call("delete_file",path=mode+".txt"))
                    self.assertFalse(deletion["ok"])
                    self.assertTrue((work/(mode+".txt")).exists())
                with patch.object(tools,"desktop_windows",side_effect=lambda **_: {"active":
                    json.loads((output/"device-activity.json").read_text())["active"]}):
                    asks.clear()
                    result=tools.execute(call("desktop_windows"))
                self.assertEqual(bool(asks),mode=="ask")
                self.assertEqual(result["ok"],mode!="ask")
                if result["ok"]:
                    self.assertTrue(result["active"])
                    self.assertFalse(json.loads((output/"device-activity.json").read_text())["active"])

    def test_download_publish_delete_and_rediscover(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"weights"
            folder.mkdir()
            m=ModelManager(Path(tmp)/"worker",[str(folder)])
            item=next(r for r in CATALOG if r["selector"].endswith("Q4_K_M.gguf"))
            data=b"small test payload"; size=len(data)
            digest=hashlib.sha256(data).hexdigest()
            info={"sha":"a"*40,"siblings":[{"rfilename":item["selector"],"size":size,"lfs":{"sha256":digest}}]}
            published=threading.Event()
            update=m.library.update
            def notify(**values):
                update(**values)
                if values.get("state") in ("completed","failed"):published.set()
            class Response(io.BytesIO):
                status=200
            with patch.object(m.library,"update",side_effect=notify), patch("mana.serving.library.urlopen",
                    return_value=io.BytesIO(json.dumps(info).encode())),patch("mana_engine.core.download.urllib.request.urlopen",
                    return_value=Response(data)):
                m.library.start(item["id"],str(folder))
                self.assertTrue(published.wait(10))
            self.assertEqual(m.library.status()["state"],"completed",m.library.status())
            entry=m.models[0]; path=Path(entry["path"])/item["selector"]
            self.assertEqual(path.read_bytes(),data)
            untouched=path.parent/"my-notes.txt"
            untouched.write_text("keep")
            preview=m.library.remove(entry["id"])
            self.assertEqual(preview["bytes"],size)
            with self.assertRaises(ValueError):m.library.remove(entry["id"],"changed")
            m.current=entry
            with self.assertRaises(ValueError):m.library.remove(entry["id"],preview["confirmation"])
            m.current=None
            self.assertEqual(m.library.remove(entry["id"],preview["confirmation"])["deleted"],1)
            self.assertFalse(path.exists())
            self.assertTrue(untouched.exists())
            self.assertFalse(m.models)
            with self.assertRaises(ValueError):m.library.start(item["id"],tmp)

    def test_download_queue_fifo_duplicates_cancellation_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "weights"
            root.mkdir()
            library = ModelManager(Path(tmp) / "worker", [str(root)]).library
            first, removed, broken, last = CATALOG[:4]
            started, release, finished = (threading.Event() for _ in range(3))
            order = []

            def fetch(item, folder, target):
                order.append(item["id"])
                if item == first:
                    library.update(state="downloading", total=100, done=17)
                    started.set()
                    if not release.wait(10):
                        raise TimeoutError("test did not release download")
                if item == broken:
                    raise ValueError("invalid manifest")
                library.update(state="completed", total=100, done=100)
                if item == last:
                    finished.set()

            with patch.object(library, "_fetch", side_effect=fetch):
                active = library.start(first["id"], root)
                try:
                    self.assertTrue(started.wait(10))
                    drop = library.start(removed["id"], root)
                    queued = library.start(broken["id"], root)
                    library.start(last["id"], root)
                    self.assertEqual(library.start(first["id"], root)["task_id"], active["task_id"])
                    self.assertEqual(library.start(broken["id"], root)["task_id"], queued["task_id"])
                    with self.assertRaises(ValueError):
                        library.cancel_waiting(active["task_id"])
                    snapshot = library.cancel_waiting(drop["task_id"])
                    self.assertEqual(snapshot["done"], 17)
                    self.assertEqual([j["id"] for j in snapshot["jobs"]],
                                     [first["id"], broken["id"], last["id"]])
                    self.assertEqual([j["state"] for j in snapshot["jobs"]],
                                     ["downloading", "queued", "queued"])
                finally:
                    release.set()
                self.assertTrue(finished.wait(10))
            self.assertEqual(order, [first["id"], broken["id"], last["id"]])
            history = {job["id"]: job for job in library.status()["jobs"]}
            self.assertEqual(history[first["id"]]["state"], "completed")
            self.assertEqual(history[broken["id"]]["error"], "invalid manifest")
            self.assertEqual(history[last["id"]]["state"], "completed")

    def test_indexed_zero_based_shards(self):
        item=next(r for r in CATALOG if r["format"]=="safetensors")
        shards=[{"rfilename":"model-%05d-of-00002.safetensors"%n,"size":1} for n in range(3)]
        info={"sha":"a"*40,"siblings":shards+[{"rfilename":"model.safetensors.index.json","size":10}]}
        _,files=manifest(item,info)
        self.assertEqual(len(files),4)
        self.assertEqual(files[0][1],"model.safetensors.index.json")

    def test_partial_shard_set_rejected(self):
        item=next(r for r in CATALOG if r["format"]=="safetensors")
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            manifest(item,{"sha":"a"*40,"siblings":[{"rfilename":"model-00003-of-00005.safetensors","size":1}]})

    def test_compaction_preserves_transcript_and_latest_history(self):
        turn=lambda n: {"user":str(n)*100,"answer":{"content":"notes "*80}}
        record={"turns":[turn(1),turn(2)]}
        saved=json.dumps(record["turns"])
        def complete(messages,budget):
            self.assertGreater(budget,0)
            return {"choices":[{"message":{"content":"Keep decision X."}}]}
        record["context_summary"]=summarize_history(record,8192,complete)
        self.assertEqual(json.dumps(record["turns"]),saved)
        self.assertEqual(working_messages(record)[-1]["content"],"Keep decision X.")
        with self.assertRaisesRegex(ValueError,"no new turns"):summarize_history(record,8192,complete)
        record["turns"].append(turn(3))
        self.assertEqual(working_messages(record)[-2]["content"],"3"*100)
