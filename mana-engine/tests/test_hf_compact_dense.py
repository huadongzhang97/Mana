"""Compact FP8 dense residency preserves BF16 decoding and linear equations."""
from mana_engine.layout import native_artifact_path, project_path
from contextlib import ExitStack, contextmanager
import gc
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mana_engine.backends.shared.hf_runtime import HFWeights
from mana_engine.core.weight_runtime import load_torch


torch = load_torch()


class CpuTorch:
    cuda = SimpleNamespace(synchronize=lambda: None)

    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, *shape, **kwargs):
        # read_tensor is replaced below, so only the unused transfer staging
        # allocation needs interception. No CUDA or pinned allocation occurs.
        if kwargs.pop('pin_memory', False):
            shape = (16,)
        kwargs['device'] = 'cpu'
        return torch.empty(*shape, **kwargs)


class Reader:
    def __init__(self, *args):
        self.read_bytes = self.calls = self.merged_ranges = 0
        self.closed = False

    def close(self):
        self.closed = True


class Arena:
    def __init__(self, torch_arg, budget, tier, capacity, stride, policy):
        self.slots, self.stride, self.virtual = capacity//stride, stride, None
        self.reservation = budget.reserve(tier, self.slots*stride, tier+' expert arena')
        self.cache = SimpleNamespace(hits=0, misses=0)

    def close(self):
        self.reservation.close()


class Uploader:
    host_copy_seconds = device_seconds = reuse_wait_seconds = 0.
    registered = None

    def __init__(self, *args):
        pass

    def registration_stats(self):
        return dict(direct_upload_bytes_total=0, registered_bytes=0, register_seconds_total=0.)

    def close(self):
        pass


class CpuWeights(HFWeights):
    def __init__(self, index, names, compact, workspace=2**20):
        self.reads, self.decode_calls = [], 0
        super().__init__(index, CpuTorch(), names, 256*2**20, 4*2**20,
                         kv_bytes=1024, workspace=workspace, native=False, compact_dense=compact)

    def read_tensor(self, spec, device='cuda'):
        self.reads.append(spec.name)
        return self.index.payloads[spec.name].clone()

    def dequant_fp8(self, weight, scale):
        self.decode_calls += 1
        return super().dequant_fp8(weight, scale)


def make_index(payloads, architecture='glm5_next', config=None):
    dtypes = {torch.bfloat16: 'BF16', torch.float32: 'F32', torch.float8_e4m3fn: 'F8_E4M3',
              torch.uint8: 'U8'}
    tensors = {name: SimpleNamespace(name=name, dtype=dtypes[value.dtype], shape=tuple(value.shape),
        nbytes=value.numel()*value.element_size()) for name, value in payloads.items()}
    expert = SimpleNamespace(nbytes=256)
    return SimpleNamespace(root='unused', architecture=architecture, config=config or {}, tensors=tensors,
                           payloads=payloads, groups={(0, i): {'weight': expert} for i in range(20000)})


@contextmanager
def cpu_runtime():
    with ExitStack() as stack:
        stack.enter_context(patch('mana_engine.backends.shared.hf_runtime.ShardReader', Reader))
        stack.enter_context(patch('mana_engine.backends.shared.hf_runtime.ExpertArena', Arena))
        stack.enter_context(patch('mana_engine.core.cuda_upload.StagedUploader', Uploader))
        yield


def fixture():
    torch.manual_seed(292)
    payloads = {'layer.weight': (torch.randn(129, 257)*.25).to(torch.float8_e4m3fn),
                'layer.weight_scale_inv': torch.tensor([[.5, 1., 2.], [4., 8., 16.]]),
                'layer.bias': torch.randn(129).bfloat16(),
                'other.weight': torch.randn(7, 129).bfloat16()}
    return make_index(payloads), ['layer.weight', 'layer.bias', 'other.weight']


class CompactDenseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_constructor_keeps_encoding_and_charges_scale_once(self):
        index, names = fixture()
        with cpu_runtime():
            old = CpuWeights(index, names, False)
            compact = CpuWeights(index, names, True)
            try:
                self.assertEqual(old.decode_calls, 1)
                self.assertEqual(compact.decode_calls, 0)
                self.assertNotIn('layer.weight', compact.dense)
                raw, scale = compact.encoded_dense['layer.weight']
                self.assertEqual(raw.dtype, torch.float8_e4m3fn)
                self.assertEqual(scale.dtype, torch.float32)
                expected = index.tensors['layer.weight'].nbytes+index.tensors['layer.weight_scale_inv'].nbytes
                self.assertEqual(compact.dense_size('layer.weight'), expected)
                saved = index.tensors['layer.weight'].nbytes-index.tensors['layer.weight_scale_inv'].nbytes
                self.assertEqual(compact.dense_persistent_saved_bytes, saved)
                self.assertEqual(old.dense_persistent_bytes-compact.dense_persistent_bytes, saved)
                net = saved-compact.dense_decode_workspace_bytes
                self.assertLessEqual(abs((compact.gpu.slots-old.gpu.slots)*compact.gpu.stride-net), compact.gpu.stride)
                self.assertEqual(compact.stats()['dense_persistent_saved_bytes'], saved)
                self.assertEqual(compact.stats()['dense_net_expert_capacity_bytes'], net)
                categories = compact.budget.snapshot()['categories']['gpu']
                self.assertEqual(categories['compute workspace'], 2**20)
                self.assertEqual(categories['compact dense decode workspace'], compact.dense_decode_workspace_bytes)
                self.assertLessEqual(compact.dense_decode_workspace_bytes, 2**20)
                self.assertEqual(set(compact.reads), set(names+['layer.weight_scale_inv']))
            finally:
                old.close()
                compact.close()
            self.assertEqual(compact.encoded_dense, {})
            self.assertEqual(compact._dense_scales, {})
            self.assertEqual(compact.budget.snapshot()['current'], {'ram': 0, 'gpu': 0})

    def test_many_dense_layers_release_net_capacity_after_extra_workspace(self):
        base, _ = fixture()
        payloads, names = {}, []
        for layer in range(26):
            name = 'layers.%d.weight' % layer
            payloads[name] = base.payloads['layer.weight']
            payloads[name+'_scale_inv'] = base.payloads['layer.weight_scale_inv']
            names.append(name)
        index = make_index(payloads)
        with cpu_runtime():
            old, compact = CpuWeights(index, names, False), CpuWeights(index, names, True)
            try:
                self.assertGreater(compact.dense_persistent_saved_bytes, compact.dense_decode_workspace_bytes)
                self.assertGreater(compact.gpu.slots, old.gpu.slots)
            finally:
                old.close()
                compact.close()

    def test_transient_tensor_and_linear_equal_resident_bf16_without_rereads(self):
        index, names = fixture()
        with cpu_runtime():
            old, compact = CpuWeights(index, names, False), CpuWeights(index, names, True)
            try:
                read_count = len(compact.reads)
                first = compact.tensor('layer.weight')
                second = compact.tensor('layer.weight')
                torch.testing.assert_close(first, old.tensor('layer.weight'), rtol=0, atol=0)
                torch.testing.assert_close(second, first, rtol=0, atol=0)
                self.assertNotEqual(first.data_ptr(), second.data_ptr())
                self.assertNotIn('layer.weight', compact.dense)
                for rows in (1, 7):
                    x = torch.randn(rows, 257).bfloat16()
                    torch.testing.assert_close(compact.linear(x, 'layer'), old.linear(x, 'layer'), rtol=0, atol=0)
                self.assertEqual(len(compact.reads), read_count)
            finally:
                old.close()
                compact.close()

    def test_explicit_scale_manifest_reuses_storage_and_budget_in_either_order(self):
        index, names = fixture()
        for names in (names+['layer.weight_scale_inv'], ['layer.weight_scale_inv']+names):
            with self.subTest(scale_first=names[0].endswith('scale_inv')), cpu_runtime():
                store = CpuWeights(index, names+names, True)
                try:
                    self.assertEqual(store.dense_size('layer.weight'), index.tensors['layer.weight'].nbytes)
                    scale = store.tensor('layer.weight_scale_inv')
                    self.assertIs(scale, store.encoded_dense['layer.weight'][1])
                    self.assertEqual(store.reads.count('layer.weight_scale_inv'), 1)
                    self.assertEqual(store.dense_persistent_bytes, sum(index.tensors[n].nbytes for n in set(names)))
                finally:
                    store.close()

    def test_mimo_tp4_scale_restart_and_qkv_permutation_match_existing_decoder(self):
        cfg = dict(hidden_size=8, num_attention_heads=8, num_key_value_heads=4, head_dim=6, v_head_dim=4,
                   swa_num_attention_heads=8, swa_num_key_value_heads=8, swa_head_dim=6, swa_v_head_dim=4,
                   hybrid_layer_pattern=[0, 1])
        payloads, names = {}, []
        for layer, rows in ((0, 88), (1, 128)):
            name = 'model.layers.%d.self_attn.qkv_proj.weight' % layer
            payloads[name] = (torch.arange(rows*8).reshape(rows, 8)%13-6).to(torch.float8_e4m3fn)
            payloads[name+'_scale_inv'] = torch.tensor([[.5], [1.], [2.], [4.]])
            names.append(name)
        index = make_index(payloads, 'mimo_v2', cfg)
        with cpu_runtime():
            old, compact = CpuWeights(index, names, False), CpuWeights(index, names, True)
            try:
                self.assertEqual(compact.decode_calls, 0)
                for name in names:
                    torch.testing.assert_close(compact.tensor(name), old.tensor(name), rtol=0, atol=0)
                    x = torch.randn(3, 8).bfloat16()
                    torch.testing.assert_close(compact.linear(x, name[:-7]), old.linear(x, name[:-7]), rtol=0, atol=0)
                self.assertGreaterEqual(compact.dense_decode_workspace_bytes, 2*128*8*2)
                self.assertFalse(compact.dense)
            finally:
                old.close()
                compact.close()

    def test_invalid_scale_geometry_dtype_and_workspace_fail_before_weight_read(self):
        for damage in ('shape', 'dtype', 'missing', 'workspace'):
            with self.subTest(damage=damage), cpu_runtime():
                index, names = fixture()
                if damage == 'shape':
                    index.tensors['layer.weight_scale_inv'].shape = (1, 1)
                elif damage == 'dtype':
                    index.tensors['layer.weight_scale_inv'].dtype = 'BF16'
                elif damage == 'missing':
                    index.tensors.pop('layer.weight_scale_inv')
                error = MemoryError if damage == 'workspace' else ValueError
                with patch.object(CpuWeights, 'read_tensor', side_effect=AssertionError('must validate before read')):
                    with self.assertRaises(error):
                        CpuWeights(index, names, True, workspace=1 if damage == 'workspace' else 2**20)


@unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'opt-in tiny CUDA probe')
class CompactDenseCudaTests(unittest.TestCase):
    """Real encoded CUDA allocation/decode with tiny on-disk dense fixtures."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('CUDA unavailable')
        dll = native_artifact_path('build/hf/quant_cuda.dll')
        if not dll.is_file():
            raise unittest.SkipTest('native HF CUDA DLL has not been built')

    def write_fixture(self, root, index):
        path = root/'weights.bin'
        with path.open('wb') as stream:
            for name, value in index.payloads.items():
                spec = index.tensors[name]
                spec.file, spec.offset = path.name, stream.tell()
                stream.write(value.contiguous().view(torch.uint8).numpy().tobytes())
            offset = stream.tell()
            stream.write(bytes(256))
        expert = SimpleNamespace(nbytes=256, dtype='U8', shape=(256,), file=path.name, offset=offset)
        index.root = root
        index.groups = {(0, i): {'weight': expert} for i in range(4)}

    def check_residency_and_math(self, index, names):
        # Initialize cuBLAS workspaces before measuring store ownership. These
        # process-level library allocations are not model weight residency.
        for name in names:
            spec = index.tensors[name]
            if spec.dtype == 'F8_E4M3':
                weight = torch.empty(spec.shape, device='cuda', dtype=torch.bfloat16)
                bias_name = name[:-7]+'.bias'
                bias = (index.payloads[bias_name].to('cuda') if bias_name in index.payloads else None)
                for rows in (1, 7):
                    value = torch.empty((rows, spec.shape[1]), device='cuda', dtype=torch.bfloat16)
                    output = torch.nn.functional.linear(value, weight, bias)
                del value, output, weight, bias
        torch.cuda.synchronize()
        gc.collect()
        initial = torch.cuda.memory_allocated()
        # Files are tiny and synthetic. No downloaded checkpoint is opened or
        # modified, and the fixture contains just four dummy expert slots.
        with tempfile.TemporaryDirectory(prefix='hf-compact-') as td:
            self.write_fixture(Path(td), index)
            old = compact = None
            inputs = {}
            try:
                args = (index, torch, names, 128*2**20+4096, 16*2**20, 4096)
                old = HFWeights(*args, workspace=4*2**20, native=True, direct=False, compact_dense=False)
                compact = HFWeights(*args, workspace=4*2**20, native=True, direct=False, compact_dense=True)
                self.assertIsNotNone(compact.kernels)
                fp8_names = [name for name in names if index.tensors[name].dtype == 'F8_E4M3']
                for name in fp8_names:
                    raw, scale = compact.encoded_dense[name]
                    self.assertTrue(raw.is_cuda and scale.is_cuda)
                    self.assertEqual(raw.dtype, torch.float8_e4m3fn)
                    self.assertEqual(scale.dtype, torch.float32)
                    self.assertNotIn(name, compact.dense)
                    self.assertTrue(torch.equal(compact.tensor(name), old.tensor(name)))
                    inputs[name] = [torch.randn(rows, index.tensors[name].shape[1],
                        device='cuda', dtype=torch.bfloat16) for rows in (1, 7)]
                    for x in inputs[name]:
                        self.assertTrue(torch.equal(compact.linear(x, name[:-7]), old.linear(x, name[:-7])))

                def run_once():
                    for name in fp8_names:
                        # Each public tensor request creates a temporary BF16
                        # expansion. The persistent dictionaries retain only
                        # original FP8/scales, even across repeated linears.
                        decoded = compact.tensor(name)
                        self.assertEqual(decoded.dtype, torch.bfloat16)
                        for x in inputs[name]:
                            output = compact.linear(x, name[:-7])
                            del output
                        del decoded

                for _ in range(4):
                    run_once()
                torch.cuda.synchronize()
                gc.collect()
                warmed = torch.cuda.memory_allocated()
                for _ in range(32):
                    run_once()
                torch.cuda.synchronize()
                gc.collect()
                self.assertEqual(torch.cuda.memory_allocated(), warmed,
                                 'repeated decode must not retain expanded dense tensors')
                self.assertTrue(all(name not in compact.dense for name in fp8_names))
                self.assertEqual(set(compact.encoded_dense), set(fp8_names))
                del raw, scale, x
            finally:
                inputs.clear()
                if compact is not None:
                    compact.close()
                if old is not None:
                    old.close()
            gc.collect()
            torch.cuda.synchronize()
            self.assertEqual(torch.cuda.memory_allocated(), initial,
                             'closing both stores must release encoded and expanded dense allocations')

    def test_glm_fp8_compact_matches_native_resident_bf16_and_does_not_grow(self):
        index, names = fixture()
        self.check_residency_and_math(index, names)

    def test_mimo_tp4_compact_matches_native_resident_bf16_and_does_not_grow(self):
        cfg = dict(hidden_size=160, num_attention_heads=8, num_key_value_heads=4, head_dim=66, v_head_dim=34,
                   swa_num_attention_heads=8, swa_num_key_value_heads=8, swa_head_dim=66, swa_v_head_dim=34,
                   hybrid_layer_pattern=[0, 1])
        # Each full-attention shard has 232 rows and must restart its scale
        # grid; SWA shards have 332 rows. Both exercise padded FP8 block edges.
        payloads, names = {}, []
        for layer, part_rows in ((0, 232), (1, 332)):
            name = 'model.layers.%d.self_attn.qkv_proj.weight' % layer
            payloads[name] = (torch.randn(4*part_rows, 160)*.25).to(torch.float8_e4m3fn)
            scale_rows = 4*((part_rows+127)//128)
            payloads[name+'_scale_inv'] = torch.exp2(torch.arange(scale_rows*2).reshape(scale_rows, 2)%5-2).float()
            names.append(name)
        self.check_residency_and_math(make_index(payloads, 'mimo_v2', cfg), names)


if __name__ == '__main__':
    unittest.main()
