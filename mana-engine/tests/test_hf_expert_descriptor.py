"""Entry-generation metadata caching must preserve validation and lifetimes."""
from mana_engine.layout import project_path
import gc
import os
from pathlib import Path
import unittest
import weakref
from unittest.mock import patch

from mana_engine.backends.shared.hf_expert_descriptor import CachedExpertPayload, ExpertProjection


class ExpertDescriptorTests(unittest.TestCase):
    def test_mapping_is_immutable_and_descriptors_are_backend_specific(self):
        value = object()
        source = {'weight': value}
        payload = CachedExpertPayload(source)
        source.clear()
        self.assertIs(payload['weight'], value)
        self.assertIs(payload.get('weight'), value)
        self.assertEqual(list(payload.items()), [('weight', value)])
        self.assertEqual(dict(payload), {'weight': value})
        with self.assertRaises(TypeError):
            payload['weight'] = object()
        calls = []
        def validate(raw):
            calls.append(dict(raw))
            return ExpertProjection(3, 32, 4, 'cpu', (1, 2, 0))
        first = payload.projection('cpu', 'gate', validate)
        self.assertIs(first, payload.projection('cpu', 'gate', validate))
        self.assertIsNot(first, payload.projection('cuda', 'gate', validate))
        self.assertIsNot(first, payload.projection('cpu', 'up', validate))
        self.assertEqual(len(calls), 3)

    def test_validation_failure_never_populates_cache(self):
        payload = CachedExpertPayload({})
        calls = []
        def bad(raw):
            calls.append(1)
            raise ValueError('bad scale layout')
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, 'scale'):
                payload.projection('cpu', 'gate', bad)
        self.assertEqual(len(calls), 2)
        with self.assertRaises(TypeError):
            payload.projection('cpu', 'gate', lambda raw: object())

    def test_store_toggle_reuses_current_generation_without_changing_values(self):
        from tests.test_hf_grouped_store import store_fixture
        store = store_fixture()
        try:
            with store.expert(0, 1) as legacy:
                self.assertIsInstance(legacy, dict)
                address = legacy['weight'].data_ptr()
            store.cached_expert_descriptors = True
            with store.expert(0, 1) as first:
                self.assertIsInstance(first, CachedExpertPayload)
                self.assertIs(first['weight'], legacy['weight'])
            store.cached_expert_descriptors = False
            with store.expert(0, 1) as disabled:
                self.assertIs(disabled, legacy)
                self.assertEqual(disabled['weight'].tolist(), [1]*16)
            store.cached_expert_descriptors = True
            with store.expert(0, 1) as enabled:
                self.assertIs(enabled, first)
                self.assertEqual(enabled['weight'].data_ptr(), address)
                self.assertEqual(enabled['weight'].tolist(), [1]*16)
        finally:
            store.reap(force=True)
            store.gpu.close()
            store.host.close()

    def test_same_slot_replacement_reload_and_arena_close_drop_cached_generation(self):
        from tests.test_hf_grouped_store import store_fixture
        refs, observed = [], []
        def exercise():
            store = store_fixture(slots=2)
            store.cached_expert_descriptors = True
            calls = []
            def validate(raw):
                value = int(raw['weight'][0])
                calls.append(value)
                return ExpertProjection(value, 16, 4, 'cpu', (raw['weight'].data_ptr(), 0, 0))
            try:
                for layer in (0, 1, 0):
                    with store.experts(layer, [0, 1]) as payloads:
                        generation = []
                        for payload in payloads:
                            descriptor = payload.projection('cpu', 'weight', validate)
                            self.assertIs(descriptor, payload.projection('cpu', 'weight', validate))
                            generation.append(descriptor)
                            refs.append(weakref.ref(payload))
                        observed.append(generation)
                self.assertEqual(calls, [0, 1, 3, 4, 0, 1])
                self.assertEqual({d.pointers[0] for d in observed[0]}, {d.pointers[0] for d in observed[1]})
                self.assertEqual({d.pointers[0] for d in observed[0]}, {d.pointers[0] for d in observed[2]})
                for first, reloaded in zip(observed[0], observed[2]):
                    self.assertIsNot(first, reloaded)
            finally:
                store.reap(force=True)
                store.gpu.close()
                store.host.close()
                self.assertEqual(store.gpu.cache.entries, {})
                self.assertEqual(store.host.cache.entries, {})
        exercise()
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))


class CachedCudaProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_hf_gated import HFGatedTests
        HFGatedTests.setUpClass()
        cls.reference = HFGatedTests()
        cls.t, cls.k = cls.reference.t, cls.reference.k

    def test_cached_grouped_and_gated_are_exact_and_validate_each_projection_once(self):
        t, k = self.t, self.k
        t.manual_seed(9135)
        for architecture in ('gpt_oss', 'mimo_v2', 'glm5_next'):
            raw = [self.reference.payload(architecture, 64, 96, bias=True) for _ in range(3)]
            payloads = [CachedExpertPayload(p) for p in raw]
            x = t.randn(1, 96, device='cuda').bfloat16()
            expected = k.grouped_gated_activation(x, raw, architecture)
            prefix = 'gate_up_proj' if architecture == 'gpt_oss' else 'gate_proj'
            projected = k.grouped_linear(x, raw, prefix)
            with patch.object(k, 'shape', wraps=k.shape) as shape:
                for _ in range(2):
                    t.testing.assert_close(k.grouped_gated_activation(x, payloads, architecture), expected, atol=0, rtol=0)
                    t.testing.assert_close(k.grouped_linear(x, payloads, prefix), projected, atol=0, rtol=0)
                self.assertEqual(shape.call_count, len(raw)*(1 if architecture == 'gpt_oss' else 2))
            # Cached metadata does not cache tensor values or projection output.
            raw[0][prefix+'_blocks' if architecture == 'gpt_oss' else prefix+'.weight'].view(t.uint8).zero_()
            changed = k.grouped_gated_activation(x, raw, architecture)
            t.testing.assert_close(k.grouped_gated_activation(x, payloads, architecture), changed, atol=0, rtol=0)

    def test_cached_invalid_scales_and_bias_still_fail_first_validation(self):
        t, k = self.t, self.k
        x = t.ones(1, 96, device='cuda', dtype=t.bfloat16)
        raw = self.reference.payload('glm5_next', 64, 96)
        raw['gate_proj.weight_scale_inv'] = t.ones(2, 1, device='cuda')
        with self.assertRaisesRegex(ValueError, 'FP8'):
            k.grouped_gated_activation(x, [CachedExpertPayload(raw)], 'glm5_next')
        raw = self.reference.payload('mimo_v2', 64, 96)
        raw['gate_proj.bias'] = t.ones(64, device='cuda')
        with self.assertRaisesRegex(ValueError, 'bias'):
            k.grouped_gated_activation(x, [CachedExpertPayload(raw)], 'mimo_v2')


class CachedCpuProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        cls.t = load_torch()
        path = project_path('build/hf')/('hf_cpu.dll' if os.name=='nt' else 'libhf_cpu.so')
        if cls.t.backends.cpu.get_cpu_capability() not in ('AVX2','AVX512') or not path.exists():
            raise unittest.SkipTest('optional native AVX2 CPU expert library is unavailable')
        cls.cpu = HFCpuExperts(cls.t, threads=2)

    def test_cached_cpu_ffn_exact_and_validates_projection_once(self):
        t, cpu = self.t, self.cpu
        t.manual_seed(9136)
        for architecture in ('gpt_oss', 'mimo_v2', 'glm5_next'):
            raw = []
            for _ in range(2):
                payload = {}
                for prefix, rows, width in (('gate_up_proj' if architecture == 'gpt_oss' else 'gate_proj',
                                            64 if architecture == 'gpt_oss' else 32, 64),
                                           ('up_proj', 32, 64), ('down_proj', 64, 32)):
                    if architecture == 'gpt_oss' and prefix == 'up_proj':
                        continue
                    if architecture == 'glm5_next':
                        payload[prefix+'.weight'] = t.randn(rows, width).to(t.float8_e4m3fn)
                        payload[prefix+'.weight_scale_inv'] = t.full(((rows+127)//128, (width+127)//128), .25)
                    else:
                        suffix = '_blocks' if architecture == 'gpt_oss' else '.weight'
                        scales = '_scales' if architecture == 'gpt_oss' else '.weight_scale'
                        payload[prefix+suffix] = t.randint(0, 256, (rows, width//2), dtype=t.uint8)
                        payload[prefix+scales] = t.full((rows, width//32), 125, dtype=t.uint8)
                raw.append(payload)
            cached = [CachedExpertPayload(p) for p in raw]
            x = t.randn(1, 64).bfloat16()
            expected = cpu.compute(x, raw, architecture)
            with patch.object(cpu, '_matrix', wraps=cpu._matrix) as matrix:
                for _ in range(2):
                    t.testing.assert_close(cpu.compute(x, cached, architecture), expected, atol=0, rtol=0)
                self.assertEqual(matrix.call_count, len(raw)*(2 if architecture == 'gpt_oss' else 3))
            bad = dict(raw[0])
            if architecture == 'glm5_next':
                bad['gate_proj.weight_scale_inv'] = t.ones(2, 1)
            else:
                name = 'gate_up_proj_scales' if architecture == 'gpt_oss' else 'gate_proj.weight_scale'
                bad[name] = bad[name].float()
            with self.assertRaisesRegex(ValueError, 'encoding'):
                cpu.compute(x, [CachedExpertPayload(bad)], architecture)


if __name__ == '__main__':
    unittest.main()
