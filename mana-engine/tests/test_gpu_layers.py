import unittest
from unittest.mock import Mock, patch

from mana_engine.backends.deepseek41.runtime import capacity
from mana_engine.core.runtime_spec import resolve_spec, validate_settings


class GpuLayerTests(unittest.TestCase):
    def test_existing_settings_and_opt_in(self):
        self.assertEqual(validate_settings({})["gpu_mode"], "single")
        spec = dict(family="deepseek41", format="gguf", path="example", settings={"gpu_mode":"layer"})
        self.assertEqual(resolve_spec(spec, check_files=False)["settings"]["gpu_mode"], "layer")
        with self.assertRaisesRegex(ValueError, "GGUF"):
            resolve_spec(dict(spec, family="minimax", format="safetensors"), check_files=False)
        for settings in ({"gpu_mode":"tensor"}, {"gpu_mode":"layer","speculative":True}):
            with self.assertRaises(ValueError):
                validate_settings(settings)

    def test_layer_capacity_does_not_use_device_zero_as_global_capacity(self):
        index = Mock(meta={})
        index.summary.return_value = dict(expert_ram_full_bytes=16 << 30)
        with patch("mana_engine.backends.deepseek41.runtime.subprocess.run", side_effect=AssertionError("device zero probe")):
            auto = capacity(index, 2, None, "gpu", gpu_mode="layer")
            explicit = capacity(index, 2, 3, "gpu", gpu_mode="layer")
        self.assertTrue(auto["gpu_cache_auto"])
        self.assertIsNone(auto["gpu_initial_free_bytes"])
        self.assertFalse(explicit["gpu_cache_auto"])
        self.assertEqual(explicit["gpu_cache_bytes"], 3 << 30)

