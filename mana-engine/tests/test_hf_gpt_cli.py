"""Pure parser/preflight checks for optional GPT native graph and online mode.

By default this checks production after the CLI candidate is adopted. During
review set MANA_ENGINE_HF_CLI_CANDIDATE to the staged hf_cli.py to test that copy.
No Torch import, model weight read, DLL load or CUDA operation is allowed.
"""
import argparse
from contextlib import redirect_stderr
import importlib.util
import io
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if os.environ.get('MANA_ENGINE_HF_CLI_CANDIDATE'):
    source = Path(os.environ['MANA_ENGINE_HF_CLI_CANDIDATE']).resolve()
    spec = importlib.util.spec_from_file_location('mana_engine._cli_candidate_under_test', source)
    hf_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hf_cli)
else:
    from mana_engine.adapters.hf import hf_cli


class ReachedTorch(Exception):
    pass


def parser():
    result = argparse.ArgumentParser()
    commands = result.add_subparsers(dest='command', required=True)
    hf_cli.add_commands(commands)
    return result


def native_args(*extra):
    return parser().parse_args(['gpt-oss-run', '--model', 'fixture-weights', '--decode-execution', 'native',
        '--expert-execution', 'native', '--expert-backend', 'hybrid',
        '--attention-backend', 'efficient', *extra])


class GptCliTests(unittest.TestCase):
    def preflight(self, args, error=None, architecture='gpt_oss'):
        index = SimpleNamespace(architecture=architecture,
                                text_config={'max_position_embeddings':8192})
        with patch.object(hf_cli, 'HFIndex', return_value=index), \
             patch.object(hf_cli, 'load_torch', side_effect=ReachedTorch()) as load, \
             patch.object(hf_cli, 'HFWeights') as weights:
            if error:
                with self.assertRaisesRegex(ValueError, error):
                    hf_cli.run_command(args)
                load.assert_not_called()
            else:
                with self.assertRaises(ReachedTorch):
                    hf_cli.run_command(args)
                load.assert_called_once_with()
            weights.assert_not_called()

    def test_eagle_is_opt_in_and_requires_native_fixed_placement(self):
        args = parser().parse_args(['gpt-oss-run', '--model', 'fixture-weights'])
        self.assertIsNone(args.eagle_draft)
        self.assertEqual(args.eagle_depth, 3)
        self.preflight(parser().parse_args(['gpt-oss-run', '--model', 'fixture-weights', '--decode-execution', 'eager', '--eagle-draft', 'draft']),
                       'requires GPT-OSS')
        self.preflight(native_args('--eagle-draft', 'draft', '--gpu-placement', 'online'),
                       'requires GPT-OSS')
        with patch.object(Path, 'is_file', return_value=False):
            self.preflight(native_args('--eagle-draft', 'draft'), 'checkpoint is missing')
        with patch.object(Path, 'is_file', return_value=True):
            self.preflight(native_args('--eagle-draft', 'draft', '--eagle-depth', '1'))

    def test_native_defaults_preserve_explicit_ablations(self):
        args = parser().parse_args(['gpt-oss-run', '--model', 'fixture-weights'])
        self.assertFalse(args.native_token_graph)
        self.assertIsNone(args.native_cpu_handoff)
        self.assertEqual((args.gpu_placement, args.gpu_placement_interval,
                          args.gpu_placement_copy_mib), (None, 16, 1024))
        self.preflight(args)

    def test_graph_and_online_flags_parse_and_pass_native_preflight(self):
        for interval in (8, 16, 32):
            args = native_args('--native-token-graph', '--gpu-placement', 'online',
                '--gpu-placement-interval', str(interval), '--gpu-placement-copy-mib', '4096')
            self.assertTrue(args.native_token_graph)
            self.assertEqual((args.gpu_placement_interval, args.gpu_placement_copy_mib), (interval, 4096))
            self.preflight(args)

    def test_zero_copy_limit_is_valid_online_ablation(self):
        self.preflight(native_args('--gpu-placement', 'online', '--gpu-placement-copy-mib', '0'))

    def test_native_handoff_choices_pass_full_native_preflight(self):
        for mode in ('worker', 'direct', 'persistent'):
            with self.subTest(mode=mode):
                args = native_args('--native-cpu-handoff', mode)
                self.assertEqual(args.native_cpu_handoff, mode)
                self.preflight(args)

    def test_nonworker_handoff_requires_explicit_native_experts_before_torch(self):
        for mode in ('direct', 'persistent'):
            for execution in ('baseline', 'optimized'):
                args = parser().parse_args(['gpt-oss-run', '--model', 'fixture-weights', '--native-cpu-handoff', mode,
                    '--expert-backend', 'hybrid', '--expert-execution', execution])
                self.preflight(args, 'requires --expert-execution native')

    def test_native_experts_can_use_handoff_without_full_native_decoder(self):
        for handoff in ('direct', 'persistent'):
            for decode in ('eager', 'fused', 'graph', 'graph-fused'):
                args = native_args('--decode-execution', decode, '--native-cpu-handoff', handoff)
                self.preflight(args)

    def test_handoff_rejects_wrong_checkpoint_architecture_before_torch(self):
        self.preflight(native_args('--native-cpu-handoff', 'persistent','--no-native-token-graph',
                       '--prefill-execution','gpu','--prefill-residency','existing'),
                       'compiled MiMo/GLM requires optimized hybrid experts', architecture='mimo_v2')

    def test_handoff_help_states_persistent_runtime_requirements(self):
        output = io.StringIO()
        from contextlib import redirect_stdout
        with redirect_stdout(output), self.assertRaises(SystemExit):
            parser().parse_args(['gpt-oss-run', '--help'])
        self.assertIn('stream memory', output.getvalue())
        self.assertIn('fresh native context', output.getvalue())

    def test_graph_requires_full_native_decode_before_torch(self):
        args = parser().parse_args(['gpt-oss-run', '--model', 'fixture-weights', '--decode-execution', 'eager', '--native-token-graph'])
        self.preflight(args, 'requires GPT-OSS and --decode-execution native')

    def test_online_and_history_require_full_native_decode_before_torch(self):
        for placement in ('online', 'history'):
            args = parser().parse_args(['gpt-oss-run', '--model', 'fixture-weights', '--decode-execution', 'eager', '--gpu-placement', placement])
            self.preflight(args, 'requires --decode-execution native')

    def test_graph_checks_existing_native_stack_requirements(self):
        for attr, value in (('expert_execution', 'baseline'), ('expert_backend', 'grouped'),
                            ('cpu_experts', 1), ('attention_backend', 'eager')):
            args = native_args('--native-token-graph')
            setattr(args, attr, value)
            self.preflight(args, 'full native decoding requires')

    def test_graph_rejects_different_checkpoint_architecture(self):
        self.preflight(native_args('--native-token-graph'), 'requires GPT-OSS', architecture='mimo_v2')

    def test_public_parser_excludes_mode2_and_non_gpt_flags(self):
        for argv in (['gpt-oss-run', '--native-token-graph', '2'],
                     ['gpt-oss-run', '--native-token-graph-mode', '2'],
                     ['mimo-run', '--native-token-graph'],
                     ['glm-run', '--native-cpu-handoff', 'direct'],
                     ['gpt-oss-run', '--native-cpu-handoff', 'oracle'],
                     ['gpt-oss-run', '--gpu-placement-interval', '4']):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser().parse_args([argv[0], '--model', 'fixture-weights', *argv[1:]])

    def test_compiled_mimo_glm_expose_persistent_handoff(self):
        for command in ('mimo-run', 'glm-run'):
            args = parser().parse_args([command, '--model', 'fixture-weights', '--native-cpu-handoff', 'persistent',
                '--native-expert-graph', '--native-deferred-faults'])
            self.assertEqual(args.native_cpu_handoff, 'persistent')
            self.assertTrue(args.native_expert_graph)
            self.assertTrue(args.native_deferred_faults)

    def test_programmatic_namespace_cannot_bypass_interval_or_mode_validation(self):
        for attr, value in (('native_token_graph', 2), ('native_token_graph', 'true'),
                            ('gpu_placement_interval', True), ('gpu_placement_interval', 4),
                            ('gpu_placement', 'oracle')):
            args = native_args()
            setattr(args, attr, value)
            self.preflight(args, 'invalid GPT native graph or GPU placement')

    def test_negative_copy_limit_is_rejected_before_torch(self):
        self.preflight(native_args('--gpu-placement', 'online', '--gpu-placement-copy-mib', '-1'),
                       'placement copy budget nonnegative')

    def test_programmatic_namespace_cannot_bypass_handoff_validation(self):
        for value in (True, 2, '', 'Persistent', [], {}):
            args = native_args()
            args.native_cpu_handoff = value
            self.preflight(args, 'invalid native CPU handoff')


if __name__ == '__main__':
    unittest.main()
