import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mana_engine.core.model_paths import default_qwen_model
from mana_engine.adapters.qwen.qwen_cli import add_commands, executor, run_command


class QwenModelPathTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "configs").mkdir()
        self.config = self.root / "configs/local-models.json"
        self.root_patch = patch("mana_engine.core.model_paths.ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def parse(self, *arguments):
        parser = argparse.ArgumentParser()
        add_commands(parser.add_subparsers(dest="command", required=True))
        return parser.parse_args(arguments)

    def test_absent_config_or_qwen_key_requires_a_model_location(self):
        with self.assertRaisesRegex(ValueError, "--model"):
            default_qwen_model()
        self.config.write_text(json.dumps({"other-model": "elsewhere"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "--output"):
            default_qwen_model()

    def test_configured_absolute_and_relative_paths_remain_authoritative_when_missing(self):
        absolute = self.root / "not-yet-created/selected-qwen"
        for value, expected in ((str(absolute), absolute), ("selected/qwen", self.root / "selected/qwen")):
            self.config.write_text(json.dumps({"qwen": value}), encoding="utf-8")
            self.assertFalse(expected.exists())
            self.assertEqual(default_qwen_model(), expected)

    def test_invalid_configuration_is_reported_without_fallback(self):
        for value in ("{", "[]", '{"qwen": null}', '{"qwen": ""}', '{"qwen": 12}'):
            self.config.write_text(value, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "local model"):
                default_qwen_model()

    def test_live_commands_load_configured_default(self):
        target = self.root / "selected-qwen"
        self.config.write_text(json.dumps({"qwen": str(target)}), encoding="utf-8")
        for command in ("qwen-run", "qwen-chat", "qwen-serve", "qwen-benchmark"):
            args = self.parse(command)
            with patch("mana_engine.adapters.qwen.qwen.QwenExecutor") as engine:
                executor(args, self.root / "unused-result")
            self.assertEqual(engine.call_args.args[0], target)

    def test_explicit_live_model_bypasses_even_broken_config(self):
        self.config.write_text("{broken", encoding="utf-8")
        for command in ("qwen-run", "qwen-chat", "qwen-serve", "qwen-benchmark"):
            args = self.parse(command, "--model", "explicit/model")
            with patch("mana_engine.adapters.qwen.qwen.QwenExecutor") as engine:
                executor(args, self.root / "unused-result")
            self.assertEqual(engine.call_args.args[0], "explicit/model")

    def test_original_weights_and_drafts_use_the_native_importers(self):
        for precision in ("fp8", "bf16"):
            with patch("mana_engine.adapters.qwen.native_fp8_import.prepare", return_value={}) as prepare:
                run_command(self.parse("qwen-" + precision + "-prepare", "--model", "source",
                                       "--output", "out", "--reference", "ref"))
            prepare.assert_called_once_with("source", "out", "ref", precision=precision)
        with patch("mana_engine.adapters.qwen.native_mtp.prepare", return_value="draft.gguf") as prepare:
            run_command(self.parse("qwen-mtp-prepare", "--model", "source",
                                   "--output", "draft.gguf", "--target", "ref"))
        prepare.assert_called_once_with("source", "ref", "draft.gguf", None)

    def test_preparation_commands_resolve_defaults_and_honor_explicit_paths(self):
        target = self.root / "selected-qwen"
        for command, flag, mock_path in (
                ("qwen-prepare", "--output", "mana_engine.adapters.qwen.qwen_prepare.prepare_qwen"),):
            self.config.write_text(json.dumps({"qwen": str(target)}), encoding="utf-8")
            with patch(mock_path) as prepare:
                run_command(self.parse(command))
            prepare.assert_called_once_with(target, False)
            self.config.write_text("{broken", encoding="utf-8")
            with patch(mock_path) as prepare:
                run_command(self.parse(command, flag, "explicit/model", "--download-only"))
            prepare.assert_called_once_with("explicit/model", True)


if __name__ == "__main__":
    unittest.main()
