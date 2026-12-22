"""Offline backend setup tests. Do not fetch weights, wheels or start CUDA."""
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from zipfile import ZipFile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mana_engine import dependencies as deps, layout
from mana.serving.catalog import discover
from mana.serving.service import ModelManager


class DependencyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for context in (patch.object(layout, "RUNTIME_ROOT", self.root),
                        patch.object(layout, "IS_SOURCE_CHECKOUT", True),
                        patch.dict(os.environ, {"MANA_ENGINE_INFERENCE_PYTHON": ""})):
            context.start()
            self.addCleanup(context.stop)

    def test_family_plan(self):
        self.assertFalse(deps.needs_torch(deps.target("qwen4")))
        self.assertEqual(deps.target("qwen38"), ("qwen",))
        self.assertEqual(deps.target("qwen4", "safetensors"), ("qwen8",))
        self.assertEqual(deps.target("deepseek41"), ("shared",))
        self.assertEqual(deps.target("deepseek", "gguf"), ("shared",))
        self.assertEqual(deps.target("deepseek"), ("deepseek",))
        for family in ("minimax", "glm", "mimo", "gpt-oss"):
            self.assertTrue(deps.needs_torch(deps.target(family)))
            self.assertFalse(deps.needs_torch(deps.target(family, "gguf")))
        with self.assertRaises(ValueError):
            deps.target("../other")
        with self.assertRaises(ValueError):
            deps.target("deepseek41", "safetensors")
        plan = deps.target(everything=True)
        self.assertEqual(len(set(plan)), len(plan))
        for part in deps.PRODUCTS:
            self.assertTrue(layout.project_path("scripts/build_" + part + ".py").is_file())

    def test_empty_runtime_cannot_claim_a_historical_pass(self):
        name = "MiniMax-M2.7-Safetensors-FP8"
        receipt = self.root / "runs/cross-path-20261025/variants" / name / "result.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text('{"status":"completed"}')
        folder = self.root / "models" / name
        folder.mkdir(parents=True)
        from tests.checkpoint_fixtures import safe_model
        safe_model(folder, "minimax_m2")
        with patch.object(deps, "frozen", return_value=True):
            entry, = discover([folder])
        self.assertNotIn("validation", entry)
        self.assertFalse(entry["available"])
        self.assertIn("torch", entry["missing_dependencies"])
        self.assertIn("decode_runtime", entry["missing_dependencies"])
        self.assertEqual(entry["capabilities"]["backend"], "hf-native")
        with patch.object(deps, "missing", return_value={}):
            deps.check_entry(entry)
        self.assertTrue(entry["available"])

    def test_no_files_or_subprocess_from_dry_run(self):
        with patch.object(deps, "_run") as run, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(deps.main(["setup", "--model", "glm", "--dry-run", "--json"]), 0)
        self.assertIn("glm", json.loads(out.getvalue())["missing"])
        self.assertFalse(list(self.root.iterdir()))
        run.assert_not_called()

    def test_existing_build_reused(self):
        parts = deps.target("glm")
        host = dict(machine="amd64", arch="86", cpu="avx512", gpu={"arch":"86"})
        with patch.object(deps, "missing", return_value={"glm":"missing"}), \
             patch.object(deps, "_prepare_python",return_value=sys.executable), \
             patch.object(deps.hardware, "inspect", return_value=host), \
             patch.object(deps.hardware, "toolchain", return_value=({}, {})), \
             patch.object(deps, "_plan", return_value=({"glm":"missing"}, {"glm":{}}, {"glm":"test"})), \
             patch.object(deps, "_save_cache"), \
             patch.object(deps, "_build") as build, \
             patch.object(deps, "doctor",return_value={"ready":True}):
            deps.setup(parts, arch="86")
        build.assert_called_once()
        self.assertEqual(build.call_args.args[:3], ("glm", sys.executable, "86"))

    def test_install_uses_isolated_environment_and_pinned_cuda(self):
        with patch.object(deps, "_run") as execute, patch.object(deps, "probe", return_value={"torch":"2.8.0"}), \
             patch.object(deps, "_torch_present", return_value=False):
            def simulate(args, *rest):
                if "venv" in args:
                    deps.env_python().parent.mkdir(parents=True)
                    deps.env_python().touch()
            execute.side_effect = simulate
            deps._prepare_python(None, lambda s: None)
            self.assertTrue(deps.has_managed())
            self.assertEqual(execute.call_count, 3)
            pip = execute.call_args.args[0]
            self.assertEqual(pip[0],str(deps.env_python()))
            self.assertIn(deps.TORCH, pip)
            self.assertIn(deps.TORCH_INDEX,pip)
            execute.reset_mock()
            deps._prepare_python(None, lambda s: None)
            execute.assert_not_called()

    def test_explicit_interpreter_never_modified(self):
        with patch.dict(os.environ, {"MANA_ENGINE_INFERENCE_PYTHON": sys.executable}), \
             patch.object(deps, "probe",side_effect=RuntimeError("unusable")), \
             patch.object(deps,"_run") as run:
            with self.assertRaisesRegex(RuntimeError,"unusable"):
                deps._prepare_python(None, lambda s: None)
            run.assert_not_called()

    def test_lock_and_failure_are_recoverable(self):
        with deps._exclusive():
            with self.assertRaises(RuntimeError):
                with deps._exclusive():
                    self.fail("lock did not exclude second installer")
        with deps._exclusive():
            pass
        with patch.object(deps, "_run", side_effect=RuntimeError("interrupted")), \
             patch.object(deps, "_torch_present",return_value=False):
            with self.assertRaises(RuntimeError):
                deps._prepare_python(None,lambda s:None)
        self.assertFalse(deps.has_managed())

    def test_corrupt_manifest_and_wrong_profile(self):
        for p in deps.files("glm"):
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(b"broken")
        self.assertEqual(deps.missing(("glm",), verify=True)["glm"],"invalid build manifest")
        receipt = self.root / "build/gguf-route4/engine.json"
        receipt.parent.mkdir()
        receipt.write_text('{"profile":"route8","engine":"worker"}')
        self.assertIn("route4",deps.missing(("route4",)))

    def test_invalid_weights_not_repaired_by_dependency_installation(self):
        bad = {"available": False, "note": "incomplete model"}
        deps.check_entry(bad)
        self.assertEqual(bad, {"available": False, "note": "incomplete model"})

    def test_model_library_install_is_single_flight_and_refreshes(self):
        manager = ModelManager(self.root / "worker", [])
        manager.models = [dict(id="one",family="mimo",available=False,missing_dependencies=["hf"],
                               capabilities={"backend":"hf-native"})]
        block = threading.Event()
        self.addCleanup(block.set)
        def install(parts, progress):
            progress("hf")
            block.wait(10)
        with patch.object(deps, "setup", side_effect=install) as setup:
            with self.assertRaises(ValueError):
                manager.install_dependencies("arbitrary")
            manager.proc=object()
            with self.assertRaises(ValueError):
                manager.install_dependencies("one")
            manager.proc=None
            self.assertEqual(manager.install_dependencies("one")["state"], "running")
            with self.assertRaises(ValueError):
                manager.install_dependencies("one")
            with self.assertRaisesRegex(ValueError,"installation"):
                manager.load("one",{})
            block.set()
            for _ in range(200):
                if manager.installation["state"] != "running":
                    break
                time.sleep(.01)
            self.assertEqual(manager.installation["state"], "completed")
            self.assertEqual(manager.models, [])
            self.assertEqual(setup.call_args.args[0], deps.COMMON)

    def test_legacy_helpers_absent(self):
        for name in ("mana_engine/core/windows_direct_pipe.py", "native/deepseek/reference_kernel.py",
                     "native/deepseek/reference_encoding.py", "native/deepseek/reference_model.py",
                     "native/deepseek/reference_manifest.json"):
            self.assertFalse(layout.project_path(name).exists())
        self.assertTrue(layout.project_path("native/deepseek/THIRD_PARTY_LICENSE.txt").is_file())

    def test_release_extracts_only_packaged_extensions(self):
        from mana.platform.frozen_entry import _unpack_extensions
        from mana_engine.release import pack_extensions
        assets = self.root / "mana_engine/_assets"
        assets.mkdir(parents=True)
        source = self.root / "build/hf"
        source.mkdir(parents=True)
        lib = layout.native_library_name("quant_cuda")
        (source / lib).write_bytes(b"native extension")
        (source / "unrelated.dll").write_bytes(b"developer file")
        with ZipFile(assets / "inference-libs.zip", "w") as archive:
            pack_extensions(archive, source.parent, deps.PRODUCTS, deps.product_error, layout.native_library_name, require_all=False)
            self.assertEqual(archive.namelist(), ["hf/" + lib])
        _unpack_extensions(self.root)
        _unpack_extensions(self.root)
        self.assertEqual((assets / "build/hf" / lib).read_bytes(), b"native extension")
        with ZipFile(assets / "inference-libs.zip", "w") as archive:
            archive.writestr("../unrelated.dll", b"invalid")
        with self.assertRaises(ValueError):
            _unpack_extensions(self.root)
        self.assertFalse((assets / "unrelated.dll").exists())
