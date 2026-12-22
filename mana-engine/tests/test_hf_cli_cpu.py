"""Hybrid CLI CPU preflight ordering without Torch, CUDA or model weights."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from mana_engine.adapters.hf import hf_cli


class _ReachedArchitecture(Exception):
    pass


class HFCliCpuTests(unittest.TestCase):
    def arguments(self, backend='hybrid'):
        return SimpleNamespace(model='unused-model', command='gpt-oss-run', context=4096,
            tokens=8, chunk=128, repeat=1, pad_tokens=0, ram_gib=None, gpu_gib=None,
            host_register_gib=0, cpu_threads=16, cpu_experts=-1, expert_backend=backend,
            reference_kernels=False, decode_execution='eager', expert_execution='baseline',
            cpu_execution='openmp', native_cpu_handoff='worker', gpu_placement='fixed')

    def exercise(self, backend='hybrid', environment=None, preflight_error=None):
        args = self.arguments(backend)
        events = []
        torch = SimpleNamespace(set_num_threads=Mock())
        index = SimpleNamespace(text_config={'max_position_embeddings':8192})

        def load_torch():
            events.append(('torch', os.environ.get('OMP_WAIT_POLICY')))
            return torch

        def preflight(actual_torch, threads):
            self.assertIs(actual_torch, torch)
            self.assertEqual(threads, 16)
            events.append(('preflight', os.environ.get('OMP_WAIT_POLICY')))
            if preflight_error:
                raise preflight_error
            return object()

        def architecture(actual_index):
            self.assertIs(actual_index, index)
            events.append(('architecture', os.environ.get('OMP_WAIT_POLICY')))
            raise _ReachedArchitecture()

        with patch.dict(os.environ, environment or {}, clear=True):
            with patch.object(hf_cli, 'HFIndex', return_value=index), \
                 patch.object(hf_cli, 'load_torch', side_effect=load_torch), \
                 patch('mana_engine.backends.shared.hf_cpu.HFCpuExperts', side_effect=preflight) as cpu, \
                 patch.object(hf_cli, 'architecture', side_effect=architecture) as arch, \
                 patch.object(hf_cli, 'HFWeights') as weights, \
                 patch('mana_engine.core.memory.inference_capacity') as capacity:
                if preflight_error:
                    with self.assertRaisesRegex(RuntimeError, str(preflight_error)):
                        hf_cli.run_command(args)
                    arch.assert_not_called()
                else:
                    with self.assertRaises(_ReachedArchitecture):
                        hf_cli.run_command(args)
                weights.assert_not_called()
                capacity.assert_not_called()
                self.assertEqual(cpu.call_count, int(backend == 'hybrid'))
                torch.set_num_threads.assert_called_once_with(8)
            final_policy = os.environ.get('OMP_WAIT_POLICY')
        return events, final_policy

    def test_hybrid_defaults_passive_before_torch_and_preflights_before_model(self):
        events, policy = self.exercise()
        self.assertEqual(policy, 'PASSIVE')
        self.assertEqual(events, [('torch', 'PASSIVE'), ('preflight', 'PASSIVE'),
                                  ('architecture', 'PASSIVE')])

    def test_hybrid_respects_explicit_active(self):
        events, policy = self.exercise(environment={'OMP_WAIT_POLICY':'ACTIVE'})
        self.assertEqual(policy, 'ACTIVE')
        self.assertTrue(all(value == 'ACTIVE' for _, value in events))

    def test_nonhybrid_does_not_set_environment_or_construct_cpu_backend(self):
        for backend in ('serial', 'grouped'):
            for environment in ({}, {'OMP_WAIT_POLICY':'ACTIVE'}):
                with self.subTest(backend=backend, environment=environment):
                    events, policy = self.exercise(backend, environment)
                    self.assertEqual(policy, environment.get('OMP_WAIT_POLICY'))
                    self.assertEqual([event for event, _ in events], ['torch', 'architecture'])

    def test_cpu_preflight_failure_precedes_capacity_and_weight_loading(self):
        for message in ('HF CPU expert library is missing', 'HF CPU experts require AVX2',
                        'unsupported HF CPU expert ABI'):
            with self.subTest(message=message):
                events, policy = self.exercise(preflight_error=RuntimeError(message))
                self.assertEqual(events, [('torch', 'PASSIVE'), ('preflight', 'PASSIVE')])

    def test_inspect_uses_no_cpu_backend_and_does_not_change_environment(self):
        args = SimpleNamespace(model='unused-model', command='gpt-oss-inspect')
        index = SimpleNamespace(summary=lambda: {})
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(hf_cli, 'HFIndex', return_value=index), \
             patch.object(hf_cli, 'load_torch') as load, \
             patch('mana_engine.backends.shared.hf_cpu.HFCpuExperts') as cpu, \
             patch('builtins.print'):
            self.assertEqual(hf_cli.run_command(args), 0)
            self.assertNotIn('OMP_WAIT_POLICY', os.environ)
            load.assert_not_called()
            cpu.assert_not_called()

    def test_invalid_args_do_not_mutate_environment_or_load_torch(self):
        args = self.arguments()
        args.cpu_threads = 0
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(hf_cli, 'HFIndex', return_value=object()), \
             patch.object(hf_cli, 'load_torch') as load, \
             patch('mana_engine.backends.shared.hf_cpu.HFCpuExperts') as cpu:
            with self.assertRaisesRegex(ValueError, 'CPU threads'):
                hf_cli.run_command(args)
            self.assertNotIn('OMP_WAIT_POLICY', os.environ)
            load.assert_not_called()
            cpu.assert_not_called()

    def test_hybrid_reference_kernels_rejected_before_environment_or_torch(self):
        args = self.arguments()
        args.reference_kernels = True
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(hf_cli, 'HFIndex', return_value=object()), \
             patch.object(hf_cli, 'load_torch') as load, \
             patch('mana_engine.backends.shared.hf_cpu.HFCpuExperts') as cpu, \
             patch.object(hf_cli, 'HFWeights') as weights:
            with self.assertRaisesRegex(ValueError, 'hybrid.*native grouped CUDA'):
                hf_cli.run_command(args)
            self.assertNotIn('OMP_WAIT_POLICY', os.environ)
            load.assert_not_called()
            cpu.assert_not_called()
            weights.assert_not_called()


if __name__ == '__main__':
    unittest.main()
