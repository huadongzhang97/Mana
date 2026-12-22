"""Model discovery uses explicit settings and environment overrides."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mana_engine import layout


class EngineLayoutTests(unittest.TestCase):
    def test_installed_asset_names_are_independent_of_package_location(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory).resolve() / "mana_engine"
            assets = package / "_assets"
            with patch.object(layout, "PACKAGE_ROOT", package), patch.object(layout, "PROJECT_ROOT", assets):
                self.assertEqual(layout.location_key(assets / "native/hf/cpu.cpp"), "native/hf/cpu.cpp")
                self.assertEqual(layout.location_key(package / "core/x.py"), "mana_engine/core/x.py")

    def test_missing_local_settings_do_not_discover_parent_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/"repo";source.mkdir()
            with patch.object(layout,"SOURCE_ROOT",source),\
                 patch.object(layout,"LOCAL_CONFIG",source/".mana-engine-local.json"),\
                 patch.object(layout,"IS_SOURCE_CHECKOUT",True),patch.dict(os.environ,{},clear=True):
                self.assertEqual(layout._runtime_root(),source)
                (source/".mana-engine-local.json").write_text('{"runtime_root":"../runtime"}')
                self.assertEqual(layout._runtime_root(),Path(folder)/"runtime")
                with patch.dict(os.environ,{"MANA_ENGINE_RUNTIME_ROOT":str(Path(folder)/"override")}):
                    self.assertEqual(layout._runtime_root(),Path(folder)/"override")

    def test_model_roots_choose_existing_version_and_preserve_missing_default(self):
        with patch.dict(os.environ,{"MANA_ENGINE_MODEL_ROOTS":""}), patch.object(layout,"local_settings",return_value={}):
            self.assertEqual(layout.model_roots(),[])
            self.assertIsNone(layout.model_path("model"))
        with tempfile.TemporaryDirectory() as folder:
            a,b=Path(folder)/"a",Path(folder)/"b"
            (b/"model").mkdir(parents=True)
            with patch.dict(os.environ,{"MANA_ENGINE_MODEL_ROOTS":os.pathsep.join(map(str,(a,b)))}):
                self.assertEqual(layout.model_path("model"),b/"model")
                self.assertEqual(layout.model_path("not-downloaded"),a/"not-downloaded")
