"""CPU-only dispatch, arena lifetimes and model ordering checks for hybrid MoE."""
from contextlib import contextmanager
import threading
import unittest

from mana_engine.backends.shared.hf_hybrid import HybridExperts
from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel, interleaved_swiglu
from mana_engine.adapters.mimo.mimo import MiMoModel
from mana_engine.adapters.glm.glm_flash import GlmFlashModel
from tests.test_hf_grouped_store import store_fixture, pins, torch, arena
from tests.test_hf_grouped_store import Cuda, Event
from tests.test_hf_grouped_models import GroupStore, GroupedModelTests


class CpuOracle:
    def __init__(self):
        self.batches = []
        self.callback = None

    def compute(self, x, payloads, architecture, limit):
        self.batches.append([int(p['weight'][0]) for p in payloads])
        if self.callback is not None:
            self.callback()
        return torch.stack([torch.full_like(x[0], int(p['weight'][0])) for p in payloads])


class HybridDispatchTests(unittest.TestCase):
    def setUp(self):
        self.store = store_fixture(slots=2)
        self.store.index.architecture = 'gpt_oss'
        self.store.cpu_threads, self.store.cpu_experts = 1, -1
        self.cpu = CpuOracle()
        self.hybrid = HybridExperts(self.store, self.cpu)
        self.x = torch.ones((1, 4), dtype=torch.bfloat16)
        self.gpu_calls = []

    def tearDown(self):
        self.hybrid.close()
        self.store.reap(force=True)
        self.assertEqual(pins(self.store.host), 0)
        self.store.gpu.close()
        self.store.host.close()

    def gpu(self, payloads):
        self.gpu_calls.append([int(p['weight'][0]) for p in payloads])
        return torch.stack([torch.full_like(self.x[0], int(p['weight'][0])) for p in payloads])

    def test_only_misses_go_to_cpu_and_original_order_is_restored(self):
        with self.store.expert(0, 1):
            pass
        result = self.hybrid.run(self.x, 0, [2, 1, 0], self.gpu, 7.)
        self.assertEqual(result[:, 0].tolist(), [2., 1., 0.])
        self.assertEqual(self.gpu_calls, [[1]])
        self.assertEqual(self.cpu.batches, [[2, 0]])
        self.assertEqual(self.hybrid.stats()['hybrid_cpu_experts'], 2)
        self.assertEqual(self.hybrid.stats()['hybrid_gpu_experts'], 1)
        self.assertEqual(self.hybrid.activation_download_bytes, 8)
        self.assertEqual(self.hybrid.activation_upload_bytes, 16)

    def test_cpu_quota_and_gpu_hits_are_protected_before_miss_upload(self):
        with self.store.expert(0, 1):
            pass
        self.store.cpu_experts = 1
        result = self.hybrid.run(self.x, 0, [2, 0, 1], self.gpu, 7.)
        self.assertEqual(result[:, 0].tolist(), [2., 0., 1.])
        self.assertEqual(self.cpu.batches, [[2]])
        self.assertEqual(self.gpu_calls, [[1, 0]])

    def test_independent_work_overlaps_first_cpu_batch_once(self):
        # Three CPU experts exceed the two-slot arena, so callback duplication
        # across batches would be observable. No GPU expert is selected here.
        started, allowed = threading.Event(), threading.Event()
        calls = []
        def worker():
            started.set()
            self.assertTrue(allowed.wait(5))
            self.assertGreater(pins(self.store.host), 0)
        def independent():
            self.assertTrue(started.wait(5))
            self.assertEqual(len(self.cpu.batches), 1)
            calls.append(threading.get_ident())
            allowed.set()
        self.cpu.callback = worker
        result = self.hybrid.run(self.x, 0, [2, 0, 1], self.gpu, 7., overlap_work=independent)
        self.assertEqual(result[:, 0].tolist(), [2., 0., 1.])
        self.assertEqual(calls, [threading.get_ident()])
        self.assertEqual(len(self.cpu.batches), 2)

    def test_independent_work_once_with_all_gpu_hits_and_tiny_gpu_chunks(self):
        calls = []
        self.store.cpu_experts = 0
        result = self.hybrid.run(self.x, 0, [2, 0, 1], self.gpu, 7.,
            overlap_work=lambda: calls.append('chunked'))
        self.assertEqual(result[:, 0].tolist(), [2., 0., 1.])
        self.assertEqual(calls, ['chunked'])
        self.assertEqual(self.gpu_calls, [[2, 0], [1]])
        self.store.cpu_experts = -1
        # These entries were retained by the preceding bounded GPU chunks.
        hits = [e for e in range(3) if (0, e) in self.store.gpu.cache.entries]
        self.hybrid.run(self.x, 0, hits, self.gpu, 7., overlap_work=lambda: calls.append('hits'))
        self.assertEqual(calls, ['chunked', 'hits'])
        self.assertEqual(self.cpu.batches, [])

    def test_independent_work_after_gpu_chunks_still_overlaps_cpu(self):
        self.store.gpu.close()
        self.store.gpu = arena(self.store.torch, 'gpu', 1)
        self.store.cpu_experts = 1
        started, allowed = threading.Event(), threading.Event()
        def worker():
            started.set()
            self.assertTrue(allowed.wait(5))
        def independent():
            self.assertTrue(started.wait(5))
            self.assertEqual(self.gpu_calls, [[0], [1]])
            allowed.set()
        self.cpu.callback = worker
        result = self.hybrid.run(self.x, 0, [2, 0, 1], self.gpu, 7., overlap_work=independent)
        self.assertEqual(result[:, 0].tolist(), [2., 0., 1.])

    def test_independent_failure_joins_before_releasing_cpu_leases(self):
        started, allowed, finished = threading.Event(), threading.Event(), threading.Event()
        def worker():
            started.set()
            self.assertTrue(allowed.wait(5))
            self.assertEqual(pins(self.store.host), 2)
            finished.set()
        def independent():
            self.assertTrue(started.wait(5))
            allowed.set()
            raise RuntimeError('shared expert failure')
        self.cpu.callback = worker
        with self.assertRaisesRegex(RuntimeError, 'shared expert failure'):
            self.hybrid.run(self.x, 0, [2, 0, 1], self.gpu, 7., overlap_work=independent)
        self.assertTrue(finished.is_set())
        self.assertEqual(pins(self.store.host), 0)
        self.assertEqual(len(self.cpu.batches), 1)

    def test_cpu_group_larger_than_ram_capacity_is_bounded_and_reads_ssd(self):
        for layer in range(3):
            result = self.hybrid.run(self.x, layer, [2, 0, 1], self.gpu, 7.)
            self.assertEqual(result[:, 0].tolist(), [layer*3+2., layer*3., layer*3+1.])
            self.assertEqual(pins(self.store.host), 0)
        self.assertTrue(all(len(batch) <= 2 for batch in self.cpu.batches))
        self.assertEqual(self.store.expert_read_bytes, 9*16)
        self.assertEqual(self.store.upload_bytes, 0)
        self.assertEqual(self.gpu_calls, [])

    def test_no_cpu_uses_bounded_gpu_chunks(self):
        self.store.cpu_experts = 0
        result = self.hybrid.run(self.x, 0, [2, 0, 1], self.gpu, 7.)
        self.assertEqual(result[:, 0].tolist(), [2., 0., 1.])
        self.assertEqual(self.gpu_calls, [[2, 0], [1]])
        self.assertEqual(self.cpu.batches, [])
        self.assertEqual(self.hybrid.activation_download_bytes, 0)

    def test_worker_overlaps_gpu_and_gpu_failure_joins_before_releasing_cpu(self):
        with self.store.expert(0, 1):
            pass
        started, allowed = threading.Event(), threading.Event()
        def worker():
            self.assertEqual(pins(self.store.host), 2)
            started.set()
            self.assertTrue(allowed.wait(5))
            self.assertEqual(pins(self.store.host), 2)
        self.cpu.callback = worker
        def fail_gpu(payloads):
            self.assertTrue(started.wait(5))
            self.assertEqual(pins(self.store.host), 2)
            allowed.set()
            raise RuntimeError('GPU failure')
        with self.assertRaisesRegex(RuntimeError, 'GPU failure'):
            self.hybrid.run(self.x, 0, [2, 1, 0], fail_gpu, 7.)
        self.assertEqual(pins(self.store.host), 0)
        self.assertEqual(pins(self.store.gpu), 1)

    def test_large_ram_starts_cpu_before_gpu_miss_reads_and_uploads(self):
        self.store.host.close()
        self.store.host = arena(self.store.torch, 'ram', 4)
        self.store.cpu_experts = 1
        started, uploaded = threading.Event(), threading.Event()
        def worker():
            started.set()
            self.assertTrue(uploaded.wait(5))
            self.assertGreaterEqual(pins(self.store.host), 1)
        self.cpu.callback = worker
        original_copy = self.store.uploader.copy
        def copy(*args):
            self.assertTrue(started.wait(5), 'GPU upload must overlap the already running CPU job')
            result = original_copy(*args)
            uploaded.set()
            return result
        self.store.uploader.copy = copy
        result = self.hybrid.run(self.x, 0, [2, 0, 1], self.gpu, 7.)
        self.assertEqual(result[:, 0].tolist(), [2., 0., 1.])
        self.assertEqual(self.cpu.batches, [[2]])
        self.assertEqual(self.gpu_calls, [[0, 1]])
        self.assertEqual(pins(self.store.host), 0)

    def test_cpu_failure_and_partial_read_failure_release_host_leases(self):
        def fail():
            raise RuntimeError('CPU failure')
        self.cpu.callback = fail
        with self.assertRaisesRegex(RuntimeError, 'CPU failure'):
            self.hybrid.run(self.x, 0, [0, 1], self.gpu, 7.)
        self.assertEqual(pins(self.store.host), 0)
        self.cpu.callback = None
        self.store.reader.fail_offset = 4
        with self.assertRaisesRegex(IOError, 'injected shard'):
            self.hybrid.run(self.x, 1, [0, 1], self.gpu, 7.)
        self.assertEqual(pins(self.store.host), 0)
        self.assertEqual(len(self.cpu.batches), 1)

    def test_host_views_reuse_the_existing_arena_and_cached_tensor_objects(self):
        with self.store.host_expert(0, 1) as first:
            tensor = first['weight']
            pointer = tensor.data_ptr()
        reads = self.store.expert_read_bytes
        with self.store.host_expert(0, 1) as second:
            self.assertIs(second['weight'], tensor)
            self.assertEqual(second['weight'].data_ptr(), pointer)
        self.assertEqual(self.store.expert_read_bytes, reads)

    def test_invalid_input_quota_and_closed_executor_rejected(self):
        for ids in ([], [1, 1], [True], [99]):
            with self.assertRaises(ValueError):
                self.hybrid.run(self.x, 0, ids, self.gpu, 7.)
        self.store.cpu_experts = -2
        with self.assertRaises(ValueError):
            self.hybrid.run(self.x, 0, [1], self.gpu, 7.)
        self.hybrid.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            self.hybrid.run(self.x, 0, [1], self.gpu, 7.)


class HybridModelStore(GroupStore):
    def __init__(self, original):
        super().__init__(original)
        self.expert_backend = 'hybrid'
        self.hybrid_calls = []
        self.fused_expert_activation = True
        self.has_expert_activation = True
        self.activation_calls = []
        self.overlap_calls = 0

    def expert_activation(self, gate, up=None, architecture='gpt_oss', limit=7.):
        self.activation_calls.append(architecture)
        if architecture == 'gpt_oss':
            return interleaved_swiglu(gate, torch, limit)
        if architecture == 'glm5_next':
            gate, up = gate.clamp(max=limit), up.clamp(min=-limit, max=limit)
        return torch.nn.functional.silu(gate)*up

    def hybrid_expert_outputs(self, x, layer, ids, gpu_compute, limit=7., *, overlap_work=None):
        # Exercise the model callback and exact original aggregation independently
        # of native CPU floating-point differences, tested by the CPU kernel suite.
        self.hybrid_calls.append((layer, list(ids), limit))
        if overlap_work is not None:
            overlap_work()
            self.overlap_calls += 1
        with self.experts(layer, ids) as payloads:
            return gpu_compute(payloads)


class HybridModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_callbacks_and_original_aggregation_match_serial(self):
        for name, cfg, original, cls in GroupedModelTests().cases():
            if name == 'glm-torch.float32':
                continue
            with self.subTest(model=name):
                store = HybridModelStore(original)
                model = cls(cfg, store, context=16)
                reference = cls(cfg, original, context=16)
                for token in (1, 7, 3, 9):
                    torch.testing.assert_close(model.forward([token]), reference.forward([token]), rtol=0, atol=0)
                self.assertTrue(store.hybrid_calls)
                self.assertTrue(store.activation_calls)

    def test_prefill_keeps_original_serial_path(self):
        for name, cfg, original, cls in GroupedModelTests().cases():
            with self.subTest(model=name):
                store = HybridModelStore(original)
                model = cls(cfg, store, context=16)
                reference = cls(cfg, original, context=16)
                torch.testing.assert_close(model.forward([1, 7, 3]), reference.forward([1, 7, 3]), rtol=0, atol=0)
                self.assertEqual(store.hybrid_calls, [])

    def test_glm_overlapped_shared_expert_preserves_original_math(self):
        for name, cfg, original, cls in GroupedModelTests().cases():
            if name != 'glm-torch.bfloat16':
                continue
            store = HybridModelStore(original)
            store.overlap_shared_expert = True
            model = cls(cfg, store, context=16)
            reference = cls(cfg, original, context=16)
            torch.testing.assert_close(model.forward([1, 7, 3]), reference.forward([1, 7, 3]), rtol=0, atol=0)
            self.assertEqual(store.overlap_calls, 0)
            for token in (9, 4, 2):
                torch.testing.assert_close(model.forward([token]), reference.forward([token]), rtol=0, atol=0)
            self.assertGreater(store.overlap_calls, 0)
            self.assertEqual(store.overlap_calls, len(store.hybrid_calls))


class TransferTensor:
    """Advertise CUDA without allocating GPU memory; preserve alias/copy rules."""
    def __init__(self, value, owner, device='cpu'):
        self.value, self.owner, self.device = value, owner, torch.device(device)
        self.dtype, self.shape, self.ndim = value.dtype, value.shape, value.ndim
        self.is_cuda = self.device.type == 'cuda'

    def numel(self):
        return self.value.numel()

    def element_size(self):
        return self.value.element_size()

    def __getitem__(self, key):
        return TransferTensor(self.value[key], self.owner, self.device)

    def copy_(self, source, non_blocking=False):
        self.owner.copies.append((source.device.type, self.device.type, non_blocking))
        self.value.copy_(source.value if isinstance(source, TransferTensor) else source)
        return self

    def to(self, device, non_blocking=False):
        self.owner.copies.append((self.device.type, torch.device(device).type, non_blocking))
        return TransferTensor(self.value.clone(), self.owner, device)

    def detach(self):
        return self

    def contiguous(self):
        return self

    def tolist(self):
        return self.value.tolist()


class TransferEvent(Event):
    def record(self, stream):
        self.ready = False
        return super().record(stream)

    def synchronize(self):
        super().synchronize()
        # Every earlier operation on this test stream has completed as well.
        for event in self.cuda.events:
            if event is self:
                break
            event.ready = True


class TransferCuda(Cuda):
    def __init__(self):
        super().__init__()
        self.current.cuda_stream = 1

    def current_stream(self, device=None):
        return self.current

    def Event(self, **kwargs):
        if self.fail_event_create_once:
            self.fail_event_create_once = False
            raise RuntimeError('injected event creation failure')
        event = TransferEvent(self)
        self.events.append(event)
        return event


class TransferTorch:
    def __init__(self):
        self.cuda, self.copies = TransferCuda(), []

    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, shape, dtype, device='cpu', pin_memory=False):
        return TransferTensor(torch.empty(shape, dtype=dtype), self, device)

    def stack(self, values, dim=0):
        return TransferTensor(torch.stack([x.value for x in values], dim=dim), self, values[0].device)


class TransferCpu:
    def __init__(self):
        self.outputs = []

    def compute(self, x, payloads, architecture, limit, *, out=None):
        self.outputs.append(out)
        values = torch.stack([torch.full((x.shape[1],), int(p['weight'][0]), dtype=torch.bfloat16)
                              for p in payloads])
        out.copy_(values)
        return out


class HybridPinnedTransferTests(unittest.TestCase):
    def setUp(self):
        self.store = store_fixture(slots=2)
        self.store.index.architecture = 'gpt_oss'
        self.store.cpu_threads, self.store.cpu_experts = 1, -1
        self.store.torch = TransferTorch()
        self.store.profile_hybrid = True
        self.cpu = TransferCpu()
        self.hybrid = HybridExperts(self.store, self.cpu)
        self.x = TransferTensor(torch.ones((1, 4), dtype=torch.bfloat16), self.store.torch, 'cuda')

    def tearDown(self):
        self.hybrid.close()
        self.store.reap(force=True)
        self.assertEqual(pins(self.store.host), 0)
        self.store.gpu.close()
        self.store.host.close()

    def routes(self, values):
        return self.hybrid.route_to_host(
            TransferTensor(torch.tensor([values]), self.store.torch, 'cuda'), self.x)

    def no_gpu(self, payloads):
        self.fail('all selected experts should execute on CPU')

    def test_route_and_hidden_share_one_fence_and_ready_input_is_consumed(self):
        self.assertEqual(self.routes([1, 0]), [[1, 0]])
        self.assertEqual(self.store.torch.copies, [('cuda', 'cpu', True)]*2)
        self.assertEqual(sum(event.waits for event in self.store.torch.cuda.events), 1)
        value = self.hybrid.run(self.x, 0, [1, 0], self.no_gpu, 7.)
        self.assertEqual(value.value[:, 0].tolist(), [1., 0.])
        self.assertEqual(sum(a == 'cuda' and b == 'cpu' for a, b, _ in self.store.torch.copies), 2)
        self.assertTrue(self.hybrid._output_pending)
        self.assertIsNone(self.hybrid._ready_input)
        self.assertEqual(self.hybrid.profile_calls, 1)

    def test_next_route_fences_output_dma_without_an_extra_output_synchronize(self):
        self.routes([1, 0])
        self.hybrid.run(self.x, 0, [1, 0], self.no_gpu, 7.)
        output_event = self.hybrid._output_event
        pointer = self.hybrid._cpu_output.value.data_ptr()
        self.routes([2, 0])
        self.assertFalse(self.hybrid._output_pending)
        self.assertEqual(output_event.waits, 0)
        self.hybrid.run(self.x, 0, [2, 0], self.no_gpu, 7.)
        self.assertEqual(self.hybrid._cpu_output.value.data_ptr(), pointer)
        self.assertEqual(output_event.waits, 0)

    def test_multiple_cpu_batches_fence_reused_pinned_output(self):
        self.routes([2, 0, 1])
        value = self.hybrid.run(self.x, 0, [2, 0, 1], self.no_gpu, 7.)
        self.assertEqual(value.value[:, 0].tolist(), [2., 0., 1.])
        self.assertEqual(len(self.cpu.outputs), 2)
        self.assertEqual(self.hybrid._output_event.waits, 1)
        self.assertEqual(self.cpu.outputs[0].value.data_ptr(), self.cpu.outputs[1].value.data_ptr())

    def test_failed_output_event_record_keeps_stream_fence_for_retry(self):
        self.routes([1, 0])
        self.store.torch.cuda.fail_event_record_once = True
        with self.assertRaisesRegex(RuntimeError, 'event record'):
            self.hybrid.run(self.x, 0, [1, 0], self.no_gpu, 7.)
        self.assertTrue(self.hybrid._output_pending)
        self.assertIs(self.hybrid._output_fence, self.store.torch.cuda.current)
        self.hybrid._wait_output_dma()
        self.assertFalse(self.hybrid._output_pending)
        self.assertEqual(pins(self.store.host), 0)

    def test_failed_dma_fence_retains_buffer_until_successful_retry(self):
        self.routes([1, 0])
        self.hybrid.run(self.x, 0, [1, 0], self.no_gpu, 7.)
        buffer = self.hybrid._cpu_output
        self.hybrid._output_event.fail_once = True
        with self.assertRaisesRegex(RuntimeError, 'event synchronization'):
            self.hybrid._wait_output_dma()
        self.assertTrue(self.hybrid._output_pending)
        self.assertIs(self.hybrid._cpu_output, buffer)
        self.hybrid._wait_output_dma()
        self.assertFalse(self.hybrid._output_pending)


if __name__ == '__main__':
    unittest.main()
