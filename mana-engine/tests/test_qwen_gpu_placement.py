import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mana_engine.backends.shared import gguf_runtime as runtime


class GPUPlacementTests(unittest.TestCase):
    def setUp(self):
        self.index = SimpleNamespace(
            meta={'general.architecture': 'qwen4exp', 'tokenizer.ggml.pre': 'qwen4'},
            config=dict(expert_used_count=8, expert_count=256, embedding_length=2048,
                        block_count=41, nextn_predict_layers=1),
            experts=[SimpleNamespace(qtype=16)],
            summary=lambda: dict(dense_encoded_bytes=2 << 30, expert_bytes=9 << 30))
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_admission_and_explicit_settings(self):
        with patch.object(runtime.subprocess, 'run', return_value=SimpleNamespace(stdout='17408')) as query:
            self.assertTrue(runtime._qwen_resident_experts_fit(self.index, {}))
            query.return_value.stdout = '17407'
            self.assertFalse(runtime._qwen_resident_experts_fit(self.index, {}))
            query.reset_mock()
            for args in (dict(context=8192), dict(ram_gib=0), dict(gpu_gib=12), dict(cpu_experts=0),
                         dict(expert_execution='cpu'), dict(mtp_model='draft'), dict(adaptive_ram=True)):
                self.assertFalse(runtime._qwen_resident_experts_fit(self.index, args), args)
            with patch.dict(os.environ, {'MANA_ENGINE_EXPERT_FIXED_CPU_LAYERS': '1'}):
                self.assertFalse(runtime._qwen_resident_experts_fit(self.index, {}))
            self.index.experts[0].qtype = 12
            self.assertFalse(runtime._qwen_resident_experts_fit(self.index, {}))
            query.assert_not_called()

    def test_worker_fallback(self):
        for result in ('headroom', 'out of memory', 'unrelated error', 'ok'):
            calls = []
            def initialize(worker, model, **options):
                calls.append(options)
                if len(calls) == 1 and result in ('out of memory', 'unrelated error'):
                    raise RuntimeError(result)
                worker.plan = dict(gpu_reserve_bytes=4)
                worker.gpu_cache_plan = dict(free_after_context_bytes=3 if result == 'headroom' else 6)
            with patch.object(runtime.NativeGGUFModel, 'index_type', return_value=self.index), \
                 patch.object(runtime, '_qwen_resident_experts_fit', return_value=True), \
                 patch.object(runtime.DeepSeek41Model, '__init__', initialize), \
                 patch.object(runtime.DeepSeek41Model, 'close') as close:
                if result == 'unrelated error':
                    with self.assertRaisesRegex(RuntimeError, result):
                        runtime.NativeGGUFModel('fixture', context=2048)
                    self.assertEqual(len(calls), 1)
                    continue
                worker = runtime.NativeGGUFModel('fixture', context=2048)
                self.assertEqual(calls[0]['execution_overrides']['MANA_ENGINE_EXPERT_FIXED_CPU_LAYERS'], '0')
                self.assertEqual(close.call_count, int(result == 'headroom'))
                if result == 'ok':
                    self.assertEqual(worker.plan['expert_placement'], 'fully-gpu-resident')
                    self.assertEqual(len(calls), 1)
                else:
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(calls[1], dict(context=2048, adaptive_ram=False, _loaded_index=self.index))
