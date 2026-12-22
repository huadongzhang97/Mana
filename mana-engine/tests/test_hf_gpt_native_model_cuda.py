"""Real tiny GPT-OSS checkpoints exercise the native token transaction.

These are optional CUDA/native-library integration tests, not model-quality or
performance benchmarks. Expert bytes are read through HFWeights from a real
safetensors shard, and the actual CPU and CUDA DLLs execute every expert. No
mock supplies logits, expert outputs, native status, or cache descriptors.
"""
from mana_engine.layout import project_path
from contextlib import contextmanager
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch


def write_tiny_checkpoint(root, torch):
    """Write the original BF16/MXFP4 layouts without a safetensors dependency."""
    t = torch
    generator = t.Generator().manual_seed(260018)
    config = dict(
        model_type='gpt_oss', quantization_config={'quant_method': 'mxfp4'},
        hidden_size=64, intermediate_size=64, head_dim=16,
        num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
        num_local_experts=6, num_experts_per_tok=4, vocab_size=31,
        sliding_window=4, layer_types=['sliding_attention', 'full_attention'],
        attention_bias=True, hidden_act='silu', swiglu_limit=7.,
        rms_norm_eps=1e-5, rope_theta=150000., max_position_embeddings=32,
        rope_scaling=dict(rope_type='yarn', factor=32., beta_fast=32.,
                          beta_slow=1., original_max_position_embeddings=4096,
                          truncate=False))

    def random_bf16(*shape):
        return (t.randn(*shape, generator=generator)*.0625).bfloat16()

    tensors = {
        'model.embed_tokens.weight': random_bf16(31, 64),
        'model.norm.weight': t.ones(64, dtype=t.bfloat16),
        'lm_head.weight': random_bf16(31, 64)}
    for layer in range(2):
        base = 'model.layers.%d.' % layer
        tensors[base+'input_layernorm.weight'] = t.ones(64, dtype=t.bfloat16)
        tensors[base+'post_attention_layernorm.weight'] = t.ones(64, dtype=t.bfloat16)
        tensors[base+'self_attn.sinks'] = random_bf16(4)
        # Distinct biases make the routes deterministic without replacing the
        # real router or top-k kernels. Experts 4/5 remain genuine cold entries.
        tensors[base+'mlp.router.weight'] = t.zeros(6, 64, dtype=t.bfloat16)
        tensors[base+'mlp.router.bias'] = t.tensor([3, 2, 1, 0, -1, -2], dtype=t.bfloat16)
        for projection, rows in (('q_proj', 64), ('k_proj', 32), ('v_proj', 32), ('o_proj', 64)):
            name = base+'self_attn.'+projection
            tensors[name+'.weight'] = random_bf16(rows, 64)
            tensors[name+'.bias'] = random_bf16(rows)
        for projection, rows, width in (('gate_up_proj', 128, 64), ('down_proj', 64, 64)):
            name = base+'mlp.experts.'+projection
            tensors[name+'_blocks'] = t.randint(0, 256, (6, rows, width//32, 16),
                                                generator=generator, dtype=t.uint8)
            tensors[name+'_scales'] = t.randint(121, 124, (6, rows, width//32),
                                                generator=generator, dtype=t.uint8)
            tensors[name+'_bias'] = random_bf16(6, rows)

    header, payload = {}, bytearray()
    for name, tensor in tensors.items():
        blob = tensor.contiguous().view(t.uint8).numpy().tobytes()
        header[name] = dict(dtype='U8' if tensor.dtype == t.uint8 else 'BF16',
                            shape=list(tensor.shape),
                            data_offsets=[len(payload), len(payload)+len(blob)])
        payload.extend(blob)
    encoded = json.dumps(header, separators=(',', ':')).encode('utf-8')
    encoded += b' '*(-len(encoded) % 8)
    shard = 'model.safetensors'
    (root/shard).write_bytes(struct.pack('<Q', len(encoded))+encoded+payload)
    (root/'config.json').write_text(json.dumps(config), encoding='utf-8')
    (root/'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {name: shard for name in tensors}}), encoding='utf-8')
    return config


class GptNativeModelCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        build = project_path('build/hf')
        libraries = ('gpt_native.dll', 'hf_cpu.dll', 'quant_cuda.dll') if os.name == 'nt' else (
            'libgpt_native.so', 'libhf_cpu.so', 'libquant_cuda.so')
        if not all((build/name).exists() for name in libraries):
            raise unittest.SkipTest('optional GPT native/CPU/CUDA libraries are unavailable')
        cls.t = load_torch()
        if not cls.t.cuda.is_available():
            raise unittest.SkipTest('CUDA unavailable')
        if cls.t.backends.cpu.get_cpu_capability() not in ('AVX2','AVX512'):
            raise unittest.SkipTest('the native CPU expert library requires AVX2')
        cls.directory = tempfile.TemporaryDirectory(prefix='mana_engine-native-gpt-')
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name)
        cls.config = write_tiny_checkpoint(cls.root, cls.t)

    @contextmanager
    def model(self, context=16, direct=False):
        from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel, dense_names
        from mana_engine.backends.shared.hf_runtime import HFIndex, HFWeights
        index = HFIndex(self.root)
        store = HFWeights(index, self.t, dense_names(self.config),
            ram=160*2**20, gpu=16*2**20,
            kv_bytes=GptOssModel.kv_bytes(context, self.config), workspace=4*2**20,
            direct=direct, native=True, expert_backend='hybrid', cpu_threads=2,
            cpu_experts=-1)
        model = None
        try:
            store.cached_expert_descriptors = True
            store.fused_expert_projection = True
            model = GptOssModel(self.config, store, context=context, attention_backend='eager')
            yield model
        finally:
            # Draining the model releases native callback owners before the
            # arena or the CPU library that owns expert code can be destroyed.
            if model is not None:
                model.close()
            store.close()

    def assert_bits_equal(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(tuple(actual.shape), tuple(expected.shape))
        self.assertTrue(bool(self.t.isfinite(actual).all().item()))
        self.assertTrue(self.t.equal(actual.contiguous().view(self.t.uint8),
                                     expected.contiguous().view(self.t.uint8)),
                        'native execution changed original BF16 output bits')

    def drain(self, model):
        store = model.store
        store.reap(force=True)
        store.uploader.flush()
        if store._hybrid is not None:
            store._hybrid._wait_output_dma()
        self.t.cuda.synchronize()

    def remove_entry(self, model, tier, key):
        self.assertFalse(model._native_active)
        self.assertTrue(model._native_pipeline is None or model._native_pipeline.epoch is None)
        self.drain(model)
        raw = getattr(model.store, tier).cache.cache
        entry = raw.entries.get(key)
        if entry is not None:
            self.assertEqual(entry.pins, 0)
            raw.abort(entry)
        self.assertNotIn(key, raw.entries)

    def prefill(self, model, gpu_ids=(0, 2)):
        # Multi-token prefill exercises actual demand reads/uploads. The prefix
        # exceeds the local sliding window, so all historical KV must survive.
        model.forward([3, 1, 7, 4, 9])
        self.drain(model)
        for layer in range(2):
            for expert in range(4):
                self.assertIn((layer, expert), model.store.host.cache.entries)
                self.assertIn((layer, expert), model.store.gpu.cache.entries)
                if expert not in gpu_ids:
                    self.remove_entry(model, 'gpu', (layer, expert))
        return model.position

    def assert_unpinned(self, model):
        self.drain(model)
        for arena in (model.store.host, model.store.gpu):
            self.assertTrue(all(entry.pins == 0 for entry in arena.cache.entries.values()))

    def test_real_model_native_logits_and_kv_are_exact_for_cpu_gpu_and_mixed(self):
        cases = ((16, (0, 2), False), (16, (0, 2), True),
                 (32, (), False), (32, (0, 1, 2, 3), True))
        for context, gpu_ids, graphs in cases:
            with self.subTest(context=context, gpu_ids=gpu_ids, graphs=graphs), self.model(context) as model:
                prefix = self.prefill(model, gpu_ids)
                model.decode_graphs = graphs
                history = model.kv[:, :, :prefix].clone()
                expected = []
                for token in (5, 6, 2):
                    logits = model.forward([token]).clone()
                    expected.append((logits, model.kv[:, :, :model.position].clone()))
                model.truncate(prefix)
                model.native_pipeline = True
                before_reads = model.store.expert_read_bytes
                for offset, (token, (logits, kv)) in enumerate(zip((5, 6, 2), expected), 1):
                    actual = model.forward([token])
                    self.assertEqual(model.position, prefix+offset)
                    self.assert_bits_equal(actual, logits)
                    self.assert_bits_equal(model.kv[:, :, :model.position], kv)
                    self.assert_bits_equal(model.kv[:, :, :prefix], history)
                    self.assertEqual([row['experts'][0] for row in model.last_routes], [[0, 1, 2, 3]]*2)
                stats = model.native_stats()
                self.assertEqual(stats['native_tokens'], 3)
                self.assertEqual(stats['native_fault_tokens'], 0)
                self.assertEqual(stats['native_fallback_tokens'], 0)
                self.assertEqual(stats['native_epoch_builds'], 1)
                self.assertEqual(stats['native_gpu_experts'], 3*2*len(gpu_ids))
                self.assertEqual(stats['native_cpu_experts'], 3*2*(4-len(gpu_ids)))
                self.assertEqual(stats['native_capture_count'], 0)
                self.assertEqual(stats['native_replay_count'], 0)
                self.assertEqual(model.store.expert_read_bytes, before_reads)
                epoch = model._native_pipeline.epoch
                model.release_native_epoch()
                self.assertTrue(epoch.closed)
                self.assert_unpinned(model)

    def test_real_mid_layer_ssd_miss_recomputes_same_token_without_committing_partial_kv(self):
        from mana_engine.backends.gpt_oss.hf_gpt_native import GptNativePipeline
        with self.model(context=32, direct=True) as model:
            prefix = self.prefill(model)
            model.decode_graphs = True
            missing = (1, 2)
            # Establish the comparison using the same CPU/GPU placement as the
            # fallback; only remove RAM after computing the reference result.
            self.remove_entry(model, 'gpu', missing)
            expected = model.forward([5]).clone()
            expected_kv = model.kv[:, :, :model.position].clone()
            model.truncate(prefix)
            history = model.kv[:, :, :prefix].clone()
            self.remove_entry(model, 'host', missing)
            model.native_pipeline = True
            pipeline = model._native_pipeline = GptNativePipeline(model)
            reports, executions = [], []
            finish, forward_impl = pipeline.finish, model._forward_impl

            def observe_finish():
                report = finish()  # Real CUDA host callback and CPU service.
                reports.append(report)
                self.assertEqual(model.position, prefix)
                self.assert_bits_equal(model.kv[:, :, :prefix], history)
                return report

            def observe_forward(ids, all_logits=False):
                executions.append((model._native_active, model.position, list(ids)))
                return forward_impl(ids, all_logits)

            before_reads = model.store.expert_read_bytes
            before_logical = model.store.reader.logical_bytes
            with patch.object(pipeline, 'finish', side_effect=observe_finish), \
                    patch.object(model, '_forward_impl', side_effect=observe_forward):
                actual = model.forward([5])
            self.assertEqual(executions, [(True, prefix, [5]), (False, prefix, [5])])
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]['status'], 1)  # NEED_HOST, not injected.
            self.assertEqual((reports[0]['fault_layer'], reports[0]['fault_expert']), missing)
            self.assertGreater(reports[0]['jobs'], 0)
            self.assertEqual(model.position, prefix+1)
            self.assert_bits_equal(actual, expected)
            self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
            self.assert_bits_equal(model.kv[:, :, :prefix], history)
            self.assertGreater(model.store.expert_read_bytes, before_reads)
            expert_bytes = sum(spec.nbytes for spec in model.store.index.groups[missing].values())
            self.assertEqual(model.store.reader.logical_bytes-before_logical, expert_bytes)
            self.assertGreaterEqual(model.store.expert_read_bytes-before_reads, expert_bytes)
            self.assertIn(missing, model.store.host.cache.entries)
            self.assertNotIn(missing, model.store.gpu.cache.entries)
            self.assertIsNone(pipeline.epoch)
            stats = model.native_stats()
            self.assertEqual(stats['native_fallback_tokens'], 1)
            self.assertEqual(stats['native_fault_tokens'], 1)
            self.assertEqual(stats['native_tokens'], 0)
            self.assertGreater(stats['native_fallback_seconds'], 0.)
            self.assert_unpinned(model)

            # The just-loaded expert must be exported by the next epoch. A
            # successful following token must not inherit the sticky old fault.
            model.native_pipeline = False
            expected_next = model.forward([6]).clone()
            expected_next_kv = model.kv[:, :, :model.position].clone()
            model.truncate(prefix+1)
            model.native_pipeline = True
            self.assert_bits_equal(model.forward([6]), expected_next)
            self.assert_bits_equal(model.kv[:, :, :model.position], expected_next_kv)
            self.assertEqual(model.native_stats()['native_tokens'], 1)
            self.assertEqual(model.native_stats()['native_fallback_tokens'], 1)

    def test_released_epoch_same_slot_replacement_and_mode_switch_export_new_tables(self):
        with self.model(context=16) as model:
            self.prefill(model)
            model.decode_graphs = True
            model.native_pipeline = True
            model.forward([5])
            old_epoch = model._native_pipeline.epoch
            old_key, new_key = (0, 2), (0, 4)
            old_offset, new_offset = old_key[1]*9, new_key[1]*9
            old_pointers = {
                'host': int(old_epoch.cpu_table[old_offset]),
                'gpu': int(old_epoch.gpu_table[old_offset])}
            old_slots = {tier: (getattr(model.store, tier).cache.entries[old_key].value['slot'],
                                getattr(model.store, tier).cache.entries[old_key].generation)
                         for tier in ('host', 'gpu')}
            model.release_native_epoch()
            self.assertTrue(old_epoch.closed)
            self.assert_unpinned(model)
            for tier in ('gpu', 'host'):
                self.remove_entry(model, tier, old_key)
            with model.store.expert(*new_key):
                pass
            self.drain(model)
            for tier in ('host', 'gpu'):
                entry = getattr(model.store, tier).cache.entries[new_key]
                self.assertEqual(entry.value['slot'], old_slots[tier][0])
                self.assertNotEqual(entry.generation, old_slots[tier][1])

            # Only dense route biases change. Expert 4 now occupies expert 2's
            # former physical slot, but the exported logical key must change.
            with self.t.inference_mode():
                model.store.tensor('model.layers.0.mlp.router.bias').copy_(
                    self.t.tensor([1, 2, -2, 0, 3, -1], dtype=self.t.bfloat16, device=model.device))
            prefix = model.position
            model.native_pipeline = False
            expected = model.forward([6]).clone()
            expected_kv = model.kv[:, :, :model.position].clone()
            self.assertIsNone(model._native_pipeline.epoch)
            self.assert_unpinned(model)
            model.truncate(prefix)
            model.native_pipeline = True
            actual = model.forward([6])
            self.assert_bits_equal(actual, expected)
            self.assert_bits_equal(model.kv[:, :, :model.position], expected_kv)
            self.assertEqual(model.last_routes[0]['experts'], [[4, 1, 0, 3]])
            new_epoch = model._native_pipeline.epoch
            self.assertIsNot(new_epoch, old_epoch)
            for tier, table in (('host', new_epoch.cpu_table), ('gpu', new_epoch.gpu_table)):
                self.assertEqual(list(table[old_offset:old_offset+9]), [0]*9)
                self.assertEqual(int(table[new_offset]), old_pointers[tier])
            self.assertEqual(model.native_stats()['native_epoch_builds'], 2)
            self.assertEqual(model.native_stats()['native_fallback_tokens'], 0)

            # A normal decode must itself release the epoch before obtaining
            # ordinary expert leases; enabling native again takes a new table.
            model.native_pipeline = False
            expected = model.forward([2]).clone()
            self.assertTrue(new_epoch.closed)
            self.assertIsNone(model._native_pipeline.epoch)
            self.assert_unpinned(model)
            model.truncate(prefix+1)
            model.native_pipeline = True
            self.assert_bits_equal(model.forward([2]), expected)
            self.assertEqual(model.native_stats()['native_epoch_builds'], 3)
            # Dense graphs persist; the extra expert graph experiment was
            # removed after failing to improve end-to-end delivery.
            self.assertEqual(model.native_stats()['native_capture_count'], 0)


if __name__ == '__main__':
    unittest.main()
