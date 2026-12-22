"""Release checks using isolated roots, synthetic shards and the installed package."""
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mana.platform import knowledge, workspace_setup
from mana.serving.library import CATALOG, ModelLibrary
from mana.serving.service import ModelManager


class Response(io.BytesIO):
    status = 200


class WorkspaceSetupTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.weights = self.root / "models"
        self.weights.mkdir()
        self.manager = ModelManager(self.root / "worker", [str(self.weights)])
        self.library = self.manager.library

    def test_missing_model_is_actionable(self):
        with self.assertRaisesRegex(ValueError, "Workspace setup"):
            knowledge.signature(dict(provider="local", model=str(self.root)))

    def test_allowlist_and_single_install(self):
        setup = workspace_setup.Setup()
        with self.assertRaises(ValueError):
            setup.start("custom")
        with patch("threading.Thread.start"):
            self.assertEqual(setup.start("ocr")["state"], "running")
            with self.assertRaises(ValueError):
                setup.start("vision")

    def test_recommendation_and_cpu_only(self):
        data = dict(memory=dict(total_bytes=64*2**30), gpu=None)
        with patch.object(self.manager, "system", return_value=data), \
                patch.object(workspace_setup.hardware, "cpu_level", return_value="avx2"), \
                patch.object(workspace_setup.platform, "machine", return_value="x86_64"):
            self.assertIsNone(workspace_setup.machine(self.manager)["recommendation"])
            data["gpu"] = dict(total_bytes=24*2**30, name="test")
            device = workspace_setup.machine(self.manager)
            self.assertIn("UD-Q4_K_XL", device["recommendation"]["name"])
            data["gpu"]["total_bytes"] = 8*2**30
            self.assertIn("IQ2", workspace_setup.machine(self.manager)["recommendation"]["name"])

    def test_restart_queue_and_cancel(self):
        with patch("threading.Thread.start"):
            active, waiting = [self.library.start(item["id"], self.weights) for item in CATALOG[:2]]
            restored = ModelLibrary(self.manager)
            self.assertEqual([r["state"] for r in restored.status()["jobs"]], ["paused","paused"])
            restored.control("cancel", waiting["task_id"])
            restored.control("resume", active["task_id"])
            jobs = restored.status()["jobs"]
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]["state"], "preparing")
            restored.control("cancel", jobs[0]["task_id"])
            restored._drain()
            self.assertEqual(ModelLibrary(self.manager).status()["jobs"], [])

    def test_revalidate_root_on_resume(self):
        with patch("threading.Thread.start"):
            active = self.library.start(CATALOG[0]["id"], self.weights)
            restored = ModelLibrary(self.manager)
            self.manager.roots = []
            with self.assertRaises(ValueError):
                restored.control("resume", active["task_id"])
            self.assertEqual(restored.status()["jobs"][0]["state"], "paused")

    def test_pause_resume_uses_verified_range(self):
        payload = b"a"*(4*2**20) + b"end"
        name, revision = "model.safetensors", "a"*40
        listing = json.dumps(dict(sha=revision, siblings=[dict(rfilename=name, size=len(payload),
                             lfs=dict(sha256=hashlib.sha256(payload).hexdigest()))])).encode()
        offsets = []
        def receive(req, **kwargs):
            offset = req.get_header("Range")
            offsets.append(offset)
            if not offset:
                self.library.control("pause", self.library.job["task_id"])
                return Response(payload)
            part = Response(b"end")
            part.status = 206
            part.headers = {"Content-Range":"bytes 4194304-4194306/4194307"}
            return part
        with patch("threading.Thread.start"), \
                patch("mana.serving.library.urlopen", side_effect=lambda *a,**kw: Response(listing)), \
                patch("urllib.request.urlopen", side_effect=receive), patch.object(self.manager, "refresh"):
            task = self.library.start(CATALOG[0]["id"], self.weights)
            self.library._drain()
            self.assertEqual(self.library.status()["jobs"][0]["state"], "paused")
            restored = ModelLibrary(self.manager)
            restored.control("resume", task["task_id"])
            restored._drain()
            self.assertEqual(restored.status()["state"], "completed")
            self.assertEqual(offsets, [None, "bytes=4194304-"])
            self.assertEqual((self.weights/task["name"]/name).read_bytes(), payload)
