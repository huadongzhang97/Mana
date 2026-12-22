"""Do not advertise the removed executor's deterministic-placement contract."""
import unittest
from unittest.mock import patch
from mana_engine.adapters.qwen.qwen import QwenExecutor
from mana_engine.core.runtime_spec import capabilities,resolve_spec

class ReproducibilityTests(unittest.TestCase):
    def test_unqualified_placement_rejected_before_loading(self):
        with patch('mana_engine.adapters.qwen.qwen.NativeGGUFModel') as f:
            with self.assertRaisesRegex(ValueError,'not yet qualified'):QwenExecutor('model',reproducible=True)
            f.assert_not_called()
    def test_public_capability_and_validation_agree(self):
        spec=dict(family='qwen',format='gguf',path='model',settings=dict(reproducible=True))
        self.assertFalse(capabilities(spec)['reproducible'])
        with self.assertRaisesRegex(ValueError,'not yet qualified'):resolve_spec(spec,check_files=False)
