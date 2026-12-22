"""The engine can install and execute without the workspace."""
import ast
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mana_engine
from mana_engine import layout


class EngineBoundaryTests(unittest.TestCase):
    def test_no_workspace_imports(self):
        for root in (*(item[1] for item in layout.python_roots()), layout.project_path("scripts")):
            for file in root.rglob("*.py"):
                tree = ast.parse(file.read_text(encoding="utf-8-sig"), filename=str(file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        imports = [item.name for item in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        imports = [node.module or ""]
                    else:
                        continue
                    for name in imports:
                        self.assertNotEqual(name.split(".")[0], "mana", f"{file}:{node.lineno}")

    def test_inference_only_cli(self):
        cmd = [sys.executable, "-B", "-m", "mana_engine", "--help"]
        result = subprocess.run(cmd, cwd=layout.PACKAGE_ROOT.parent, check=True,
                                text=True, encoding="utf8", capture_output=True)
        for command in ("run", "inspect", "serve", "chat"):
            self.assertIn(command, result.stdout)
        from mana_engine.cli import build_parser
        parser = build_parser()
        for family in ("qwen", "deepseek41", "minimax", "gguf", "deepseek",
                       "glm", "gpt-oss", "mimo", "minimax-fp8", "reference"):
            args = parser.parse_args(["run", family, "--model", "weights"])
            self.assertEqual((args.action, args.target), ("run", family))
        self.assertEqual(parser.parse_args(["serve", "qwen"]).command, "qwen-serve")
        self.assertEqual(parser.parse_args(["inspect", "weights", "weights"]).model, "weights")
        for command in ("agent", "eval", "model-worker", "platform"):
            self.assertNotIn(command, result.stdout)

    def test_callback_and_teardown(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "mana_engine.backends.shared.gguf_runtime.NativeGGUFModel"
        ) as model:
            spec = dict(family="qwen", format="gguf", path=folder)
            self.assertIs(mana_engine.with_engine(spec, lambda session: session.model),
                          model.return_value)
            model.return_value.close.assert_called_once_with()
            model.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "callback failed"):
                mana_engine.with_engine(spec, self._raise)
            model.return_value.close.assert_called_once_with()

    @staticmethod
    def _raise(session):
        raise RuntimeError("callback failed")
