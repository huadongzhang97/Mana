import unittest
from unittest.mock import patch

from mana_engine.adapters.qwen.qwen import QwenExecutor


class MtpTests(unittest.TestCase):
    def test_independent_mtp_fails_before_loading(self):
        with patch('mana_engine.adapters.qwen.qwen.NativeGGUFModel') as factory:
            with self.assertRaisesRegex(ValueError,'mtp_model'):QwenExecutor('model',mtp=True)
            factory.assert_not_called()

    def test_mtp_preparation_does_not_launch_external_packer(self):
        from types import SimpleNamespace
        from mana_engine.adapters.qwen.qwen_cli import run_command
        for command in ('qwen-mtp-bind',):
            with self.assertRaisesRegex(ValueError,'native GGUF'):
                run_command(SimpleNamespace(command=command,model='target',draft_model='legacy-packed-directory',runtime=None))

if __name__ == "__main__":
    unittest.main()
