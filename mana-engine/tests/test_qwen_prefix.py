"""Active-prefix contract for the single product worker."""
import unittest
from unittest.mock import patch,MagicMock
from mana_engine.adapters.qwen.qwen import QwenExecutor

class QwenPrefixTests(unittest.TestCase):
    def test_checkpoint_count_is_explicitly_single(self):
        with patch('mana_engine.adapters.qwen.qwen.NativeGGUFModel') as f:
            for n in (-1,2,8,True,1.5):
                with self.assertRaisesRegex(ValueError,'one active prefix'):QwenExecutor('model',prompt_cache=n)
            f.assert_not_called()
    def test_inspection_and_clear_share_worker_state(self):
        worker=MagicMock();worker.index.meta={'general.architecture':'qwen4exp'}
        with patch('mana_engine.adapters.qwen.qwen.NativeGGUFModel',return_value=worker):
            m=QwenExecutor('model',prompt_cache=1)
            m.inspect_prompt('hi',raw=True);worker.inspect_prompt.assert_called_once_with('hi',raw=True)
            m.clear_prompt_cache();worker.clear.assert_called_once()
