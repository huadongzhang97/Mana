"""Workspace wiring for the separately installed engine."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import sys
import unittest

import mana
from mana import layout as app_layout
import mana_engine
from mana_engine import dependencies, layout


class IntegrationTests(unittest.TestCase):
    def test_only_public_mana_engine_imports(self):
        import ast
        public = {"mana_engine", "mana_engine.api", "mana_engine.layout", "mana_engine.protocols",
                  "mana_engine.dependencies", "mana_engine.release"}
        for directory in ("platform", "agent", "evaluation", "scripts"):
            for source in (Path(__file__).resolve().parents[1] / directory).rglob("*.py"):
                tree = ast.parse(source.read_text(encoding="utf-8-sig"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        names = [node.module or ""]
                    elif isinstance(node, ast.Import):
                        names = [entry.name for entry in node.names]
                    else:
                        continue
                    for name in names:
                        if name.startswith("mana_engine."):
                            self.assertIn(name, public, f"{source}:{node.lineno}")

    def test_platform_does_not_shadow_stdlib(self):
        import platform
        self.assertTrue(platform.system())
        self.assertIsNotNone(find_spec("mana.platform.cli"))

    def test_workspace_and_engine_have_separate_namespaces(self):
        for name in ("core", "adapters", "backends", "dependencies", "reference"):
            self.assertIsNone(find_spec("mana." + name))
            self.assertIsNotNone(find_spec("mana_engine." + name))

    def test_workspace_subcommands(self):
        from mana.cli import build_parser
        parser = build_parser()
        cases = [
            (["agent", "inspect", "--run", "task"], "mana.agent.cli"),
            (["eval", "plan", "--config", "case.json"], "mana.evaluation.cli"),
            (["model-worker"], "mana.serving.service"),
        ]
        for argv, name in cases:
            self.assertEqual(parser.parse_args(argv).handler.__module__, name)

    def test_isolated_worker_can_load_both_packages(self):
        cmd = dependencies.isolated(
            sys.executable,
            "sys.path.insert(0,sys.argv.pop(1));import mana.serving.worker, mana_engine",
            app_layout.SOURCE_ROOT,
        )
        subprocess.run(cmd, check=True)
        self.assertNotEqual(app_layout.PROJECT_ROOT, layout.PROJECT_ROOT)

    def test_separate_runtime_directories(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            env = dict(os.environ, MANA_RUNTIME_ROOT=str(root / "app"),
                       MANA_ENGINE_RUNTIME_ROOT=str(root / "models"))
            subprocess.run(dependencies.isolated(
                sys.executable,
                "sys.path.insert(0,sys.argv.pop(1));import os;from pathlib import Path;"
                "from mana import layout as m;from mana_engine import layout as r;"
                "assert m.RUNTIME_ROOT == Path(os.environ['MANA_RUNTIME_ROOT']);"
                "assert r.RUNTIME_ROOT == Path(os.environ['MANA_ENGINE_RUNTIME_ROOT']);"
                "assert m.project_path('native') == r.PROJECT_ROOT / 'native'",
                app_layout.SOURCE_ROOT,
            ), cwd=root, env=env, check=True)

    def test_staged_module_layout(self):
        from scripts.build_workspace_binary import stage_packages
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage_packages(root)
            for filename in ("mana/agent/processes.py", "mana/platform/static/icon.png",
                             "mana/platform/static/mana-ui-sc.woff",
                             "mana/serving/library.py", "mana/evaluation/worker.py",
                             "mana_engine/core/report.py", "mana_engine/data/brand.css"):
                self.assertTrue((root / filename).is_file(), filename)
            self.assertFalse((root / "mana/platform/launcher").exists())

    def test_app_and_engine_cli_commands(self):
        result = subprocess.run([sys.executable, "-B", "-m", "mana", "--help"],
                                cwd=app_layout.SOURCE_ROOT,
                                check=True, capture_output=True, encoding="utf8")
        for command in ("platform", "agent", "eval", "model-worker", "setup", "doctor"):
            self.assertIn(command, result.stdout)
        for command in ("qwen-run", "inspect-weights", "benchmark", "deepseek41-run"):
            self.assertNotIn(command, result.stdout)
