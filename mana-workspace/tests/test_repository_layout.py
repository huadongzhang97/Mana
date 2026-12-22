"""Repository/install assets must stay independent of machine-local runtime data."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from mana import layout
from mana_engine import layout as engine_layout

class RepositoryLayoutTests(unittest.TestCase):
    def test_source_runtime_and_package_locations_are_separate(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(layout,"RUNTIME_ROOT",Path(folder)):
            self.assertEqual(layout.project_path("build/hf/x.dll"),Path(folder)/"build/hf/x.dll")
            self.assertEqual(layout.project_path("runs/a.json"),Path(folder)/"runs/a.json")
            self.assertEqual(layout.project_path("native/hf/cpu.cpp"),engine_layout.PROJECT_ROOT/"native/hf/cpu.cpp")
            self.assertEqual(layout.project_path("mana/cli.py"),layout.PACKAGE_ROOT/"cli.py")
            self.assertEqual(layout.location_key(Path(folder)/"build/hf/x.dll"),"build/hf/x.dll")

    def test_installed_asset_keys_match_source_checkout_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            package=Path(folder)/"mana";assets=package/"_assets"
            with patch.object(layout,"PACKAGE_ROOT",package),patch.object(layout,"PROJECT_ROOT",assets):
                self.assertEqual(layout.location_key(assets/"native/hf/cpu.cpp"),"native/hf/cpu.cpp")
                self.assertEqual(layout.location_key(package/"cli.py"),"mana/cli.py")

    def test_location_key_normalizes_runtime_root_alias(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "nested").mkdir()
            with patch.object(layout, "RUNTIME_ROOT", root / "nested" / ".."):
                self.assertEqual(layout.location_key(root / "runs/a.json"), "runs/a.json")

    def test_config_override_is_explicit_and_cannot_escape_configs(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(layout,"RUNTIME_ROOT",Path(folder)):
            self.assertEqual(layout.config_path("agents/qwen-q2.json"),layout.PROJECT_ROOT/"configs/agents/qwen-q2.json")
            local=Path(folder)/"configs/agents/qwen-q2.json"
            local.parent.mkdir(parents=True);local.write_text("{}")
            self.assertEqual(layout.config_path("agents/qwen-q2.json"),local)
            with self.assertRaises(ValueError):layout.config_path("../private.json")

    def test_bundled_sources_and_profiles_exist(self):
        for name in ("native/qwen/gguf/runner.cpp","native/deepseek41/patch.py",
                     "native/hf/cpu.cpp","scripts/build_qwen.py","scripts/build_glm.py",
                     "configs/agents/qwen-q2.json"):
            self.assertTrue((layout if name.startswith("configs/") else engine_layout).project_path(name).is_file(),name)
        for profile in (layout.PROJECT_ROOT/"configs/agents").glob("*.json"):
            config=json.loads(profile.read_text(encoding="utf-8"))
            if profile.name in ("desktop.json", "personal.json"):
                self.assertTrue(config["extensions"]["desktop"])
                self.assertNotIn("model", config)
                continue
            value=config["model"]["path"]
            self.assertTrue(value.startswith("../../models/"),(profile,value))

    def test_qwen_assets_only_ship_the_product_overlay(self):
        root = engine_layout.PROJECT_ROOT / "native" / "qwen"
        self.assertEqual({p.name for p in root.iterdir() if p.name != "__pycache__"}, {"gguf"})

    def test_minimax_build_verifies_its_own_ggml_source(self):
        import hashlib
        import runpy
        from zipfile import ZipFile

        builder = runpy.run_path(str(engine_layout.PROJECT_ROOT / "scripts/build_minimax.py"))
        revision = builder["REVISION"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / (revision + ".zip")
            with ZipFile(archive, "w") as z:
                z.writestr("llama.cpp-" + revision + "/ggml/CMakeLists.txt", "# test")
            load = builder["ggml_source"]
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            with patch.dict(load.__globals__, ARCHIVE_SHA256=digest):
                self.assertEqual(load(root), root / ("llama.cpp-" + revision))
                archive.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    load(root)

    def test_helper_interpreter_can_import_package_without_editable_install(self):
        from mana.agent.processes import ProcessTree
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/"out.bin"
            with out.open("wb") as stream:
                child=ProcessTree("mana.agent.command_worker",
                    dict(argv=[sys.executable,"-c","print('layout-worker-ok')"],cwd=folder),stream)
                try:self.assertEqual(child.proc.wait(timeout=20),0)
                finally:child.close()
            self.assertIn(b"layout-worker-ok",out.read_bytes())

if __name__=="__main__":unittest.main()
