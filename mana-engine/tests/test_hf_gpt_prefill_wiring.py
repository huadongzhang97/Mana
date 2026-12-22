"""Real model/CLI wiring with fake external kernels; never import Torch/load DLLs."""
import argparse
from contextlib import contextmanager
from types import SimpleNamespace
from threading import Lock
import unittest
from unittest.mock import patch

from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel
from mana_engine.backends.gpt_oss.hf_gpt_prefill_pipeline import GptPrefillPipeline
from mana_engine.adapters.hf import hf_cli


class IndexRows:
    shape = (2, 2)
    def cpu(self):
        return self
    def tolist(self):
        return [[2, 0], [1, 2]]


def wiring_model():
    events, made = [], []
    model = object.__new__(GptOssModel)
    model.config = dict(hidden_size=64, intermediate_size=64, num_local_experts=4,
                        num_hidden_layers=1, num_experts_per_tok=2, vocab_size=10)
    model.torch = SimpleNamespace(bfloat16='bf16')
    model.store = SimpleNamespace(expert_backend='serial', kernels=None)
    model._native_active = model.native_pipeline = model.native_decoder = False
    model._native_pipeline = model._native_decoder = None
    model.prefill_execution, model.prefill_residency = 'native-gpu', 'existing'
    model.prefill_batch_experts, model.prefill_tail_tokens = 2, 1
    model._prefill_pipeline = model._prefill_experts = model._prefill_residency = None
    model.last_routes, model.last_routes_position = [], None
    model.position, model.context, model.closed = 3, 32, False
    model._decode_graphs = {}

    class Pipeline:
        fail_run = False
        def __init__(self, owner, *, mode, batch_experts):
            self.mode, self.batch_experts, self.closed = mode, batch_experts, False
            events.append(('create', mode, batch_experts));made.append(self)
        def run(self, hidden, layer, routes, probabilities, **options):
            if self.closed:
                raise AssertionError('model reused a closed native prefill owner')
            events.append(('run', self.mode, layer, routes, options))
            if self.fail_run:
                raise RuntimeError('queued prefill failure')
            return 'prefill-result'
        def release_workspace(self):
            events.append(('workspace-release', self.mode))
        def close(self):
            if self.closed:
                raise AssertionError('model closed native prefill twice')
            events.append(('close', self.mode));self.closed = True
        def stats(self):
            return {'prefill-test-owner': self.mode}

    class Planner:
        def __init__(self, owner, tail_tokens):
            self.tail_tokens = tail_tokens
        def plan(self, layer, routes, uses):
            events.append(('plan', layer))
            return list(reversed(list(uses.items())))
        def finish(self):
            events.append('planner-finish')

    return model, events, made, Pipeline, Planner


class PrefillModelWiringTests(unittest.TestCase):
    def test_mode_batch_switch_drains_prior_owner_and_reuses_unchanged_owner(self):
        model, events, made, pipeline, _ = wiring_model()
        with patch('mana_engine.backends.gpt_oss.hf_gpt_prefill_pipeline.GptPrefillPipeline', pipeline):
            for mode, batch in (('native-gpu', 2), ('native-gpu', 2),
                                ('native-gpu-eager', 2), ('native-gpu-eager', 4)):
                model.prefill_execution, model.prefill_batch_experts = mode, batch
                self.assertEqual(model._expert_outputs(None, 0, IndexRows(), None), 'prefill-result')
        self.assertEqual([(item.mode, item.batch_experts) for item in made],
                         [('submit', 2), ('control', 2), ('control', 4)])
        self.assertEqual([event for event in events if event[0] == 'close'],
                         [('close', 'submit'), ('close', 'control')])
        self.assertEqual(len(model.last_routes), 4)
        model.close()
        self.assertTrue(all(item.closed for item in made))

    def test_leaving_native_prefill_closes_owner_before_other_backend_runs(self):
        model, events, made, pipeline, _ = wiring_model()
        with patch('mana_engine.backends.gpt_oss.hf_gpt_prefill_pipeline.GptPrefillPipeline', pipeline):
            model._expert_outputs(None, 0, IndexRows(), None)
            model.prefill_execution = 'gpu'
            # Stop after mode dispatch and before the unrelated eager backend.
            model.torch.empty = unittest.mock.Mock(side_effect=RuntimeError('old GPU path reached'))
            model.device, model.dtype = 'cuda', 'bf16'
            with self.assertRaisesRegex(RuntimeError, 'old GPU path reached'):
                model._expert_outputs(None, 0, IndexRows(), None)
        self.assertTrue(made[0].closed)
        self.assertIsNone(model._prefill_pipeline)

    def test_failed_prefill_releases_tail_pins_and_does_not_commit_position(self):
        model, events, made, pipeline, planner = wiring_model()
        model.prefill_residency = 'tail'
        pipeline.fail_run = True
        model.release_native_epoch = lambda: events.append('epoch-release')
        def body(ids, all_logits=False):
            self.assertEqual(model.position, 3)
            return model._expert_outputs(None, 0, IndexRows(), None)
        model._forward_impl = body
        with patch('mana_engine.backends.gpt_oss.hf_gpt_prefill_pipeline.GptPrefillPipeline', pipeline), \
                patch('mana_engine.backends.gpt_oss.hf_gpt_prefill.GptPrefillResidency', planner):
            with self.assertRaisesRegex(RuntimeError, 'queued prefill failure'):
                model.forward([1, 2])
        self.assertEqual(model.position, 3)
        self.assertEqual(events[0], 'epoch-release')
        self.assertEqual(events[-1], 'planner-finish')
        run = next(event for event in events if isinstance(event, tuple) and event[0] == 'run')
        self.assertEqual([expert for expert, _ in run[4]['ordered_uses']], [1, 0, 2])
        self.assertIs(run[4]['planner'], model._prefill_residency)
        model.close()
        self.assertTrue(made[0].closed)

    def test_generation_preparation_releases_prefill_buffer_before_decoder_prepare(self):
        model, events, made, pipeline, _ = wiring_model()
        with patch('mana_engine.backends.gpt_oss.hf_gpt_prefill_pipeline.GptPrefillPipeline', pipeline):
            model._expert_outputs(None, 0, IndexRows(), None)
        model.native_decoder = True
        model._native_decoder = SimpleNamespace(prepare=lambda: events.append('decode-prepare'))
        model.prepare_generation()
        self.assertEqual(events[-2:], [('workspace-release', 'submit'), 'decode-prepare'])


class PrefillWorkspaceReleaseTests(unittest.TestCase):
    def test_release_fences_and_preserves_handle_for_next_chat_turn(self):
        events = []
        @contextmanager
        def device(_):
            yield
        owner = object.__new__(GptPrefillPipeline)
        owner._lock, owner.closed, owner.device = Lock(), False, 'cuda'
        owner.torch = SimpleNamespace(cuda=SimpleNamespace(device=device))
        owner.workspace, owner.context = object(), object()
        handle = owner.context
        owner._done = SimpleNamespace(synchronize=lambda: events.append(owner.workspace is not None))
        owner.release_workspace()
        self.assertEqual(events, [True])
        self.assertIsNone(owner.workspace)
        self.assertIs(owner.context, handle)
        self.assertFalse(owner.closed)


class PrefillCliPreflightTests(unittest.TestCase):
    def args(self, mode='native-gpu'):
        parser = argparse.ArgumentParser()
        hf_cli.add_commands(parser.add_subparsers(dest='command', required=True))
        return parser.parse_args(['gpt-oss-run', '--model', 'fixture-weights', '--decode-execution','eager','--prefill-execution', mode])

    def reject(self, args, message, architecture='gpt_oss'):
        index = SimpleNamespace(architecture=architecture, text_config={'max_position_embeddings': 8192})
        with patch.object(hf_cli, 'HFIndex', return_value=index), \
                patch.object(hf_cli, 'load_torch', side_effect=AssertionError('loaded Torch before rejection')) as load, \
                patch.object(hf_cli, 'HFWeights') as weights:
            with self.assertRaisesRegex(ValueError, message):
                hf_cli.run_command(args)
            load.assert_not_called();weights.assert_not_called()

    def test_native_prefill_rejects_wrong_checkpoint_and_reference_kernel_early(self):
        for mode in ('native-gpu', 'native-gpu-eager'):
            self.reject(self.args(mode), 'require native GPT-OSS weights', architecture='mimo_v2')
            args = self.args(mode);args.reference_kernels = True
            self.reject(args, 'require native GPT-OSS weights')

    def test_programmatic_namespace_cannot_bypass_prefill_mode_or_batch_checks(self):
        for bad in (True, 0, 3, 16):
            args = self.args();args.prefill_batch_experts = bad
            self.reject(args, 'invalid GPT prefill batch')
        args = self.args();args.prefill_execution = 'native-gpu-fastest'
        self.reject(args, 'invalid GPT prefill execution')


if __name__ == '__main__':
    unittest.main()
