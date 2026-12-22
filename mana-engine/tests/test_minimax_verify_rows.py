"""Opt-in small-row quantized verification: dispatch and CUDA arithmetic checks."""
import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from mana_engine.adapters.minimax.gguf_weights import FORMATS
from mana_engine.backends.minimax.minimax_quant import QuantKernels


class _Tensor:
    def __init__(self, shape, dtype='f32', device='cuda', contiguous=True):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.ndim, self.is_cuda = len(shape), device == 'cuda'
        self.contiguous = contiguous

    def is_contiguous(self):
        return self.contiguous

    def numel(self):
        return math.prod(self.shape)

    def data_ptr(self):
        return id(self)


class VerifyRowsDispatchTests(unittest.TestCase):
    def setUp(self):
        self.q = QuantKernels.__new__(QuantKernels)
        self.q.torch = SimpleNamespace(float32='f32', uint8='u8',
            empty=lambda shape, dtype, device: _Tensor(shape, dtype, device),
            cuda=SimpleNamespace(current_stream=lambda: SimpleNamespace(cuda_stream=71)),
            nn=SimpleNamespace(functional=SimpleNamespace(linear=Mock(return_value='dense result'))))
        self.q._gemv_rows = Mock(return_value=0)
        self.q._moe_rows = Mock(return_value=0)
        self.q.gpu = SimpleNamespace(tm_cuda_gemv=Mock(return_value=0))
        self.q.cpu = SimpleNamespace(tm_gemv=Mock(return_value=0))
        self.q.verify_rows = self.q.verify_row_calls = self.q.verify_rows_processed = 0
        self.q.verify_expert_calls = self.q.verify_expert_routes = 0
        self.q.threads = 1
        self.q.dequant = Mock(return_value='dense matrix')
        self.shape = (7, 512)
        self.data = _Tensor((7 * 2 * 144,), 'u8')

    def test_default_keeps_dense_multirow_and_single_row_native_path(self):
        self.assertEqual(self.q.linear(_Tensor((4, 512)), self.data, self.shape, 12), 'dense result')
        self.q._gemv_rows.assert_not_called()
        self.q.dequant.assert_called_once()
        out = self.q.linear(_Tensor((1, 512)), self.data, self.shape, 12)
        self.assertEqual(out.shape, (1, 7))
        self.q.gpu.tm_cuda_gemv.assert_called_once()

    def test_small_rows_dispatch_without_dequant_and_restores_limit(self):
        with self.q.verification_rows(16):
            for count in (2, 3, 4, 5, 8, 9, 16):
                x = _Tensor((count, 512))
                result = self.q.linear(x, self.data, self.shape, 12)
                self.assertEqual(result.shape, (count, 7))
                args = self.q._gemv_rows.call_args.args
                self.assertEqual(args[4:], (7, 512, 288, count, 71))
                self.assertEqual(args[1:3], (self.data.data_ptr(), x.data_ptr()))
        self.assertEqual(self.q.verify_rows, 0)
        self.assertEqual(self.q.verify_row_calls, 7)
        self.assertEqual(self.q.verify_rows_processed, 47)
        self.q.dequant.assert_not_called()

    def test_single_row_limit_overflow_and_cpu_keep_existing_paths(self):
        with self.q.verification_rows(4):
            self.q.linear(_Tensor((1, 512)), self.data, self.shape, 12)
            self.q.linear(_Tensor((5, 512)), self.data, self.shape, 12)
            self.q.linear(_Tensor((3, 512), device='cpu'),
                _Tensor(self.data.shape, 'u8', device='cpu'), self.shape, 12)
        self.q._gemv_rows.assert_not_called()
        self.q.gpu.tm_cuda_gemv.assert_called_once()
        self.assertEqual(self.q.dequant.call_count, 2)

    def test_nested_scope_and_exception_restore_previous_limit(self):
        self.q.set_verify_rows(8)
        with self.assertRaisesRegex(ValueError, 'intentional'):
            with self.q.verification_rows(16):
                with self.q.verification_rows(2):
                    self.assertEqual(self.q.verify_rows, 2)
                self.assertEqual(self.q.verify_rows, 16)
                raise ValueError('intentional')
        self.assertEqual(self.q.verify_rows, 8)

    def test_invalid_limit_and_missing_symbol_fail_before_activation(self):
        for value in (True, 1, -1, 17, 2.0, None):
            with self.assertRaises(ValueError):
                self.q.set_verify_rows(value)
        self.q._gemv_rows = None
        with self.assertRaisesRegex(RuntimeError, 'rebuild'):
            self.q.set_verify_rows(8)
        self.assertEqual(self.q.verify_rows, 0)
        self.assertEqual(self.q.set_verify_rows(0), 0)

    def test_quantized_buffer_contract_checked_before_native_call(self):
        bad = [(_Tensor((1,), 'u8'), self.shape, 12),
               (_Tensor(self.data.shape, 'f32'), self.shape, 12),
               (_Tensor(self.data.shape, 'u8', contiguous=False), self.shape, 12),
               (self.data, self.shape, 99)]
        with self.q.verification_rows(8):
            for data, shape, typ in bad:
                with self.assertRaises(ValueError):
                    self.q.linear(_Tensor((4, 512)), data, shape, typ)
        self.q._gemv_rows.assert_not_called()

    def test_native_error_does_not_increment_success_counters(self):
        self.q._gemv_rows.return_value = 701
        with self.q.verification_rows(8):
            with self.assertRaisesRegex(RuntimeError, '701'):
                self.q.linear(_Tensor((4, 512)), self.data, self.shape, 12)
        self.assertEqual(self.q.verify_row_calls, 0)
        self.assertEqual(self.q.verify_rows_processed, 0)

    def expert_block(self, down_type=14):
        h, f = 512, 256
        tensors = []
        for role, typ in (('gate', 12), ('up', 12), ('down', down_type)):
            shape = (h, f) if role == 'down' else (f, h)
            tensors.append(SimpleNamespace(shape=shape, nbytes=h*f//256*FORMATS[typ][1],
                quantization=SimpleNamespace(storage_dtype=str(typ))))
        return SimpleNamespace(tensors=tensors)

    def test_fused_expert_rows_dispatch_preserves_flat_route_order(self):
        block = self.expert_block()
        stride = sum(t.nbytes for t in block.tensors)
        arena = _Tensor((11, stride), 'u8')
        slots = [(token * 3 + rank * 5) % 11 for token in range(8) for rank in range(8)]
        result = self.q.experts_rows(arena, slots, block, _Tensor((8, 512)))
        self.assertEqual(result.shape, (8, 8, 512))
        args = self.q._moe_rows.call_args.args
        self.assertEqual(list(args[1]), slots)
        self.assertEqual(args[6:], (512, 256, 8, 8, 14, 73728, 147456, 71))
        self.assertEqual(self.q.verify_expert_calls, 1)
        self.assertEqual(self.q.verify_expert_routes, 64)
        self.q.dequant.assert_not_called()

    def test_fused_expert_rows_reject_bad_routes_shapes_and_missing_build(self):
        block = self.expert_block()
        stride = sum(t.nbytes for t in block.tensors)
        arena = _Tensor((11, stride), 'u8')
        for slots, x in (([0, 1, 2], _Tensor((2, 512))),
                         ([0] * 18, _Tensor((2, 512))),
                         ([-1, 0], _Tensor((2, 512))),
                         ([11, 0], _Tensor((2, 512))),
                         ([0.] * 4, _Tensor((2, 512))),
                         ([0] * 9, _Tensor((9, 512))),
                         ([0] * 4, _Tensor((2, 256)))):
            with self.assertRaises(ValueError):
                self.q.experts_rows(arena, slots, block, x)
        self.q._moe_rows.assert_not_called()
        self.q._moe_rows = None
        with self.assertRaisesRegex(RuntimeError, 'rebuild'):
            self.q.experts_rows(arena, [0, 1], block, _Tensor((2, 512)))

    def test_fused_expert_rows_native_error_does_not_increment_counters(self):
        block = self.expert_block()
        arena = _Tensor((11, sum(t.nbytes for t in block.tensors)), 'u8')
        self.q._moe_rows.return_value = 701
        with self.assertRaisesRegex(RuntimeError, '701'):
            self.q.experts_rows(arena, [0, 1], block, _Tensor((2, 512)))
        self.assertEqual(self.q.verify_expert_calls, 0)
        self.assertEqual(self.q.verify_expert_routes, 0)


@unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_MINIMAX_VERIFY_ROWS') == '1',
    'set MANA_ENGINE_TEST_MINIMAX_VERIFY_ROWS=1 after coordinating native rebuild/GPU use')
class VerifyRowsCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        cls.t = load_torch()
        if not cls.t.cuda.is_available():
            raise unittest.SkipTest('CUDA unavailable')
        cls.q = QuantKernels(cls.t)
        if cls.q._gemv_rows is None:
            raise unittest.SkipTest('rebuild MiniMax CUDA library for verification rows')

    def encoded(self, typ, rows, cols):
        t = self.t
        if typ in (0, 1):
            dtype = t.float32 if typ == 0 else t.float16
            return (t.randn(rows, cols) * .05).to(dtype).view(t.uint8).flatten()
        block, width, _ = FORMATS[typ]
        data = t.randint(0, 256, (rows * cols // block, width), dtype=t.uint8)
        half = t.tensor([.003], dtype=t.float16).view(t.uint8)
        if typ == 14:
            data[:, -2:] = half
        else:
            data[:, :2] = half
            if typ in (12, 13):
                data[:, 2:4] = half
        return data.flatten()

    def test_all_formats_match_single_row_bits_and_dequant_reference(self):
        t, q = self.t, self.q
        t.manual_seed(20261017)
        for typ in (0, 1, 8, 12, 13, 14):
            rows, cols = 7, 385 if typ in (0, 1) else 512
            host = self.encoded(typ, rows, cols)
            data = host.cuda()
            dense = q.dequant(host, (rows, cols), typ)
            for batch in (2, 3, 4, 5, 7, 8, 9, 16):
                x = t.randn(batch, cols, device='cuda')
                expected = t.cat([q.linear(x[i:i + 1], data, (rows, cols), typ) for i in range(batch)])
                with q.verification_rows(16):
                    actual = q.linear(x, data, (rows, cols), typ)
                self.assertTrue(t.equal(actual.view(t.int32), expected.view(t.int32)), (typ, batch))
                self.assertTrue(t.allclose(actual.cpu(), x.cpu() @ dense.T,
                    atol=3e-4, rtol=3e-5), (typ, batch))

    def test_output_head_shape_and_cuda_graph_replay_keep_rowwise_bits(self):
        t, q = self.t, self.q
        t.manual_seed(6131)
        rows, cols, batch, typ = 513, 768, 5, 14
        data = self.encoded(typ, rows, cols).cuda()
        x = t.randn(batch, cols, device='cuda')
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream), q.verification_rows(16):
            q.linear(x, data, (rows, cols), typ)
        t.cuda.current_stream().wait_stream(stream)
        graph = t.cuda.CUDAGraph()
        with q.verification_rows(16), t.cuda.graph(graph, stream=stream):
            actual = q.linear(x, data, (rows, cols), typ)
        for _ in range(3):
            x.normal_()
            graph.replay()
            expected = t.cat([q.linear(x[i:i + 1], data, (rows, cols), typ) for i in range(batch)])
            t.cuda.synchronize()
            self.assertTrue(t.equal(actual.view(t.int32), expected.view(t.int32)))
        graph.reset()

    def test_fused_expert_rows_match_single_token_fused_bits(self):
        from mana_engine.core.weights import Quantization, TensorLayout, WeightGroup
        t, q = self.t, self.q
        if q._moe_rows is None:
            self.skipTest('rebuild MiniMax CUDA library for multi-row experts')
        t.manual_seed(99217)
        h, f, resident = 512, 256, 11
        for down_type in (12, 13, 14):
            tensors = []
            size = 0
            for role, typ in (('gate', 12), ('up', 12), ('down', down_type)):
                block, width, name = FORMATS[typ]
                shape = (h, f) if role == 'down' else (f, h)
                nbytes = h * f // block * width
                tensors.append(TensorLayout(role, 'test.gguf', size, nbytes, nbytes, shape,
                    Quantization('ggml-' + name, str(typ), block)))
                size += nbytes
            layout = WeightGroup('test', 'expert', 0, resident, tuple(tensors),
                size, size, 'swiglu').block(0)
            host = t.empty((resident, size), dtype=t.uint8)
            for row in host:
                offset = 0
                for tensor in tensors:
                    typ = int(tensor.quantization.storage_dtype)
                    row[offset:offset + tensor.nbytes].copy_(self.encoded(typ, *tensor.shape))
                    offset += tensor.nbytes
            arena = host.cuda()
            for rows, topk in ((1, 8), (2, 8), (4, 8), (8, 8), (3, 3)):
                x = t.randn(rows, h, device='cuda')
                slots = [(token * 3 + rank * 5) % resident
                    for token in range(rows) for rank in range(topk)]
                actual = q.experts_rows(arena, slots, layout, x)
                expected = t.stack([q.experts(arena, slots[token * topk:(token + 1) * topk],
                    layout, x[token:token + 1]) for token in range(rows)])
                self.assertTrue(t.equal(actual.view(t.int32), expected.view(t.int32)),
                    (down_type, rows, topk))


if __name__ == '__main__':
    unittest.main(verbosity=2)
