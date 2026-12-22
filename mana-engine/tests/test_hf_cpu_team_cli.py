"""Public CPU-team CLI checks using fake DLLs; no Torch/CUDA/native workload."""
import argparse
from contextlib import redirect_stderr
import io
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from mana_engine.adapters.hf import hf_cli
from mana_engine.backends.shared import hf_cpu


def parser():
    result = argparse.ArgumentParser()
    hf_cli.add_commands(result.add_subparsers(dest='command', required=True))
    return result


def arguments(*extra):
    return parser().parse_args(['gpt-oss-run', '--model', 'fixture-weights', '--expert-backend', 'hybrid',
                               '--cpu-execution', 'team', *extra])


class _ReachedArchitecture(Exception):
    pass


class _Function:
    def __init__(self, value=0):
        self.value, self.calls = value, []
    def __call__(self, *values):
        self.calls.append(values)
        return self.value


class _Library:
    def __init__(self):
        self._handle = 0x7465616d
        for name in ('hf_cpu_abi', 'hf_cpu_supported', 'hf_cpu_ffn', 'hf_cpu_gemv',
                'hf_cpu_ffn_rows', 'hf_cpu_team_configure', 'hf_cpu_team_diagnostics',
                'hf_cpu_team_close', 'hf_cpu_team_stats'):
            setattr(self, name, _Function(1 if name in ('hf_cpu_abi', 'hf_cpu_supported') else 0))


class CpuTeamCliTests(unittest.TestCase):
    def index(self, architecture='gpt_oss'):
        return SimpleNamespace(architecture=architecture,
                               text_config={'max_position_embeddings':8192})

    def test_real_parser_defaults_original_and_accepts_explicit_team(self):
        self.assertIsNone(parser().parse_args(['gpt-oss-run', '--model', 'fixture-weights']).cpu_execution)
        self.assertEqual(arguments().cpu_execution, 'team')
        self.assertEqual(arguments('--cpu-execution', 'openmp').cpu_execution, 'openmp')

    def test_real_parser_rejects_unknown_execution(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            arguments('--cpu-execution', 'other')

    def test_mimo_and_glm_reach_cpu_preflight(self):
        for architecture in ('mimo_v2', 'glm5_next'):
            with self.subTest(architecture=architecture), \
                 patch.object(hf_cli, 'HFIndex', return_value=self.index(architecture)), \
                 patch.object(hf_cli, 'load_torch') as load, \
                 patch.object(hf_cpu, 'HFCpuExperts', side_effect=_ReachedArchitecture) as cpu, \
                 patch.object(hf_cli, 'HFWeights') as weights:
                with self.assertRaises(_ReachedArchitecture):
                    hf_cli.run_command(arguments('--decode-execution','eager'))
                load.assert_called_once()
                cpu.assert_called_once_with(load.return_value,threads=16,execution='team')
                weights.assert_not_called()

    def test_nonhybrid_rejected_before_torch_or_cpu_dll(self):
        for backend in ('serial', 'grouped'):
            with self.subTest(backend=backend), \
                 patch.object(hf_cli, 'HFIndex', return_value=self.index()), \
                 patch.object(hf_cli, 'load_torch') as load, \
                 patch.object(hf_cpu, 'HFCpuExperts') as cpu, \
                 patch.object(hf_cli, 'HFWeights') as weights:
                with self.assertRaisesRegex(ValueError, 'team requires.*hybrid'):
                    hf_cli.run_command(arguments('--expert-backend', backend))
                load.assert_not_called(); cpu.assert_not_called(); weights.assert_not_called()

    def test_team_preflight_releases_real_python_owner_before_model_work(self):
        dll, events = _Library(), []
        torch = SimpleNamespace(set_num_threads=Mock(),
            backends=SimpleNamespace(cpu=SimpleNamespace(get_cpu_capability=lambda:'AVX2')))
        before = dict(hf_cpu._TEAM_OWNERS)
        self.assertNotIn(dll._handle, before)
        def architecture(index):
            events.append('architecture')
            self.assertNotIn(dll._handle, hf_cpu._TEAM_OWNERS)
            self.assertEqual(len(dll.hf_cpu_team_close.calls), 1)
            raise _ReachedArchitecture()
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(hf_cli, 'HFIndex', return_value=self.index()), \
             patch.object(hf_cli, 'load_torch', return_value=torch), \
             patch.object(hf_cli, 'architecture', side_effect=architecture), \
             patch.object(hf_cpu.Path, 'exists', return_value=True), \
             patch.object(hf_cpu.ctypes, 'CDLL', return_value=dll) as loader, \
             patch.object(hf_cli, 'HFWeights') as weights, \
             patch('mana_engine.core.memory.inference_capacity') as capacity:
            with self.assertRaises(_ReachedArchitecture):
                hf_cli.run_command(arguments())
            weights.assert_not_called(); capacity.assert_not_called()
            loader.assert_called_once()
        self.assertEqual(events, ['architecture'])
        self.assertEqual(dll.hf_cpu_team_configure.calls, [(1, 0, 1, 64)])
        self.assertEqual(dll.hf_cpu_team_diagnostics.calls, [(0,)])
        self.assertEqual(dll.hf_cpu_team_close.calls, [()])
        self.assertEqual(hf_cpu._TEAM_OWNERS, before)

    def test_missing_team_dll_has_specific_builder_before_model_work(self):
        torch = SimpleNamespace(set_num_threads=Mock(),
            backends=SimpleNamespace(cpu=SimpleNamespace(get_cpu_capability=lambda:'AVX2')))
        before = dict(hf_cpu._TEAM_OWNERS)
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(hf_cli, 'HFIndex', return_value=self.index()), \
             patch.object(hf_cli, 'load_torch', return_value=torch), \
             patch.object(hf_cpu.Path, 'exists', return_value=False), \
             patch.object(hf_cpu.ctypes, 'CDLL') as loader, \
             patch.object(hf_cli, 'architecture') as architecture, \
             patch.object(hf_cli, 'HFWeights') as weights, \
             patch('mana_engine.core.memory.inference_capacity') as capacity:
            with self.assertRaisesRegex(RuntimeError, 'python scripts/build_hf_cpu_team.py'):
                hf_cli.run_command(arguments())
            loader.assert_not_called(); architecture.assert_not_called()
            weights.assert_not_called(); capacity.assert_not_called()
        self.assertEqual(hf_cpu._TEAM_OWNERS, before)


if __name__ == '__main__':
    unittest.main()
