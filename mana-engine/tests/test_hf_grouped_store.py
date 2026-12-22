"""CPU event simulation exercises real HF grouped leases and upload ownership."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest

from mana_engine.core.budget import BudgetManager
from mana_engine.core.cuda_upload import StagedUploader
from mana_engine.backends.shared.hf_runtime import HFWeights
from mana_engine.core.weight_runtime import BoundedCache, load_torch
from mana_engine.backends.minimax.minimax_runtime import ExpertArena


torch = load_torch()


class Event:
    def __init__(self, cuda):
        self.cuda, self.ready, self.recorded = cuda, False, False
        self.waits = 0
        self.fail_once = False

    def record(self, stream):
        stream.ready = False
        if self.cuda.fail_event_record_once:
            self.cuda.fail_event_record_once = False
            raise RuntimeError('injected event record failure')
        self.recorded = True

    def query(self):
        return self.ready

    def synchronize(self):
        self.waits += 1
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError('injected event synchronization failure')
        self.ready = True

    def elapsed_time(self, other):
        return 1.0


class Stream:
    def __init__(self, cuda):
        self.cuda, self.waited = cuda, []
        self.ready = False

    def query(self):
        return self.ready

    def wait_event(self, event):
        self.waited.append(event)

    def synchronize(self):
        self.cuda.synchronize()
        self.ready = True


class Cuda:
    def __init__(self):
        self.events = []
        self.current = Stream(self)
        self.registrations = []
        self.fail_event_record_once = self.fail_event_create_once = False

    def Event(self, **kwargs):
        if self.fail_event_create_once:
            self.fail_event_create_once = False
            raise RuntimeError('injected event creation failure')
        event = Event(self)
        self.events.append(event)
        return event

    def current_stream(self):
        return self.current

    @contextmanager
    def stream(self, stream):
        yield stream

    def synchronize(self):
        for event in self.events:
            event.ready = True
        self.current.ready = True

    def cudart(self):
        return self

    def cudaHostRegister(self, address, length, flags):
        self.registrations.append(('register', address, length))
        return 0

    def cudaHostUnregister(self, address):
        self.registrations.append(('unregister', address))
        return 0


class TorchWithFakeCuda:
    def __init__(self):
        self.cuda = Cuda()

    def __getattr__(self, name):
        return getattr(torch, name)


class DeviceAlias:
    """Destination advertises CUDA; tensor bytes remain local CPU test data."""
    def __init__(self, value):
        self.value = value
        self.device = SimpleNamespace(type='cuda')
        self.dtype = value.dtype

    def __getitem__(self, selection):
        return DeviceAlias(self.value[selection])

    def copy_(self, source, non_blocking=False):
        self.value.copy_(source)
        return self

    def numel(self):
        return self.value.numel()

    def is_contiguous(self):
        return self.value.is_contiguous()


class ImmediateUploader:
    def __init__(self):
        self.registered = None
        self.use_registered = True

    def reap(self, **kwargs):
        pass

    def copy(self, destination, source, count, owner):
        destination[:count].copy_(source[:count])
        return False


def arena(fake_torch, tier, slots, stride=16):
    # Exercise the actual arena acquisition, eviction, and WeightLease code;
    # only its backing allocation is replaced by a tiny CPU tensor.
    result = ExpertArena.__new__(ExpertArena)
    result.torch, result.tier = fake_torch, tier
    result.slots, result.stride, result.virtual = slots, stride, None
    result.data = torch.empty((slots, stride), dtype=torch.uint8)
    result.free = list(range(slots-1, -1, -1))
    budget = BudgetManager(slots*stride, slots*stride)
    result.reservation = budget.reserve(tier, slots*stride, 'test arena')
    result.cache = BoundedCache(budget, tier, slots*stride, tier+' test',
        dispose=result.dispose, adaptive=True, external_capacity=True, fill_resident=True)
    result.policy = 'retained'
    return result


def store_fixture(slots=2):
    store = HFWeights.__new__(HFWeights)
    store.torch = TorchWithFakeCuda()
    store.pending = []
    store.expert_backend = 'grouped'
    store.expert_read_bytes = store.upload_bytes = 0
    store.expert_read_seconds = 0.
    store.host = arena(store.torch, 'ram', 2)
    store.gpu = arena(store.torch, 'gpu', slots)
    store.uploader = ImmediateUploader()
    groups = {}
    for layer in range(3):
        for expert in range(3):
            groups[layer, expert] = {'weight': SimpleNamespace(nbytes=16, dtype='U8', shape=(16,),
                file='test', offset=layer*3+expert)}
    store.index = SimpleNamespace(groups=groups)

    class Reader:
        from mana_engine.core.weight_runtime import ShardReader
        read_packed = ShardReader.read_packed
        merge_reads = True
        read_bytes = calls = merged_ranges = 0
        fail_offset = None

        def read_into(self, file, offset, destination):
            if offset == self.fail_offset:
                raise IOError('injected shard failure')
            view=memoryview(destination).cast('B')
            try:view[:]=bytes([offset])*len(view)
            finally:view.release()
            self.read_bytes += len(destination)
            self.calls += 1

    store.reader = Reader()
    return store


def pins(arena):
    return sum(entry.pins for entry in arena.cache.entries.values())


class GroupedStoreTests(unittest.TestCase):
    def test_reused_payload_keeps_one_physical_read_and_fenced_ownership(self):
        store = store_fixture()
        try:
            with store.expert(1, 0) as payload:
                self.assertEqual(int(payload['weight'][0]), 3)
                self.assertEqual(pins(store.gpu), 1)
            self.assertEqual(store.host.cache.history[(1, 0)], 1)
            self.assertEqual(store.gpu.cache.history[(1, 0)], 1)
            self.assertEqual(store.expert_read_bytes, 16)
            self.assertEqual(store.upload_bytes, 16)
            self.assertEqual(pins(store.gpu), 1)
            store.reap(force=True)
            with store.expert(1, 0):
                pass
            self.assertEqual(store.gpu.cache.history[(1, 0)], 2)
            self.assertEqual(store.host.cache.history[(1, 0)], 1)
            self.assertEqual((store.gpu.cache.hits,store.gpu.cache.misses),(1,1))
            self.assertEqual(store.reader.calls, 1)
        finally:
            store.reap(force=True)
            store.gpu.close();store.host.close()

    def test_exactly_full_group_survives_and_evicts_across_layers(self):
        store = store_fixture(slots=2)
        for layer in range(3):
            with store.experts(layer, [0, 1]) as payloads:
                self.assertEqual(pins(store.gpu), 2)
                self.assertEqual(len(store.pending), 0)
                self.assertEqual([int(p['weight'][0]) for p in payloads], [layer*3, layer*3+1])
            self.assertEqual(pins(store.gpu), 2)
            store.reap()
            self.assertEqual(pins(store.gpu), 2, 'enqueuing a consumer does not complete it')
        self.assertEqual(store.gpu.cache.evictions, 4)
        self.assertTrue(all(event.waits == 1 for event in store.torch.cuda.events[:-2]))
        store.reap(force=True)
        self.assertEqual(pins(store.gpu), 0)
        self.assertEqual(pins(store.host), 0)
        store.gpu.close()
        store.host.close()

    def test_partial_group_load_failure_keeps_previous_payload_leased(self):
        store = store_fixture()
        store.reader.fail_offset = 1
        with self.assertRaisesRegex(IOError, 'injected shard'):
            with store.experts(0, [0, 1]):
                self.fail('a partially loaded group must not reach the consumer')
        self.assertEqual(pins(store.gpu), 1)
        self.assertEqual(len(store.pending), 1)
        self.assertEqual(pins(store.host), 0)
        store.reap()
        self.assertEqual(pins(store.gpu), 1)
        store.reap(force=True)
        self.assertEqual(pins(store.gpu), 0)
        store.reader.fail_offset = None
        with store.experts(1, [0, 1]) as values:
            self.assertEqual([int(p['weight'][0]) for p in values], [3, 4])
        store.reap(force=True)
        store.gpu.close()
        store.host.close()

    def test_kernel_failure_does_not_release_pending_consumers_early(self):
        store = store_fixture()
        with self.assertRaisesRegex(RuntimeError, 'consumer failure'):
            with store.experts(0, [0, 1]):
                raise RuntimeError('consumer failure')
        self.assertEqual(pins(store.gpu), 2)
        self.assertEqual(len(store.pending), 2)
        store.reap()
        self.assertEqual(pins(store.gpu), 2)
        store.torch.cuda.events[0].ready = True
        store.reap()
        self.assertEqual(pins(store.gpu), 1)
        store.reap(force=True)
        store.gpu.close()
        store.host.close()

    def test_tensor_view_failure_keeps_acquired_group_leases_until_fenced(self):
        store = store_fixture()
        store.index.groups[0, 1]['weight'].shape = (17,)
        with self.assertRaisesRegex(RuntimeError, 'shape'):
            with store.experts(0, [0, 1]):
                self.fail('invalid views must not reach the consumer')
        self.assertEqual(pins(store.gpu), 2)
        self.assertEqual(len(store.pending), 2)
        store.reap()
        self.assertEqual(pins(store.gpu), 2)
        store.reap(force=True)
        self.assertEqual(pins(store.gpu), 0)
        self.assertEqual(store.pending, [])
        store.gpu.close()
        store.host.close()

    def test_event_creation_or_record_failure_retains_stream_fence(self):
        for flag, message in (('fail_event_create_once', 'event creation'),
                              ('fail_event_record_once', 'event record')):
            with self.subTest(failure=flag):
                store = store_fixture()
                setattr(store.torch.cuda, flag, True)
                with self.assertRaisesRegex(RuntimeError, message):
                    with store.expert(0, 0):
                        pass
                self.assertEqual(pins(store.gpu), 1)
                self.assertEqual(len(store.pending), 1)
                self.assertIs(store.pending[0][0], store.torch.cuda.current_stream())
                store.reap()
                self.assertEqual(pins(store.gpu), 1)
                store.reap(force=True)
                self.assertEqual(pins(store.gpu), 0)
                self.assertEqual(store.pending, [])
                store.gpu.close()
                store.host.close()

    def test_invalid_group_does_not_load_or_drain_pending_consumers(self):
        store = store_fixture()
        with store.experts(0, [0, 1]):
            pass
        original_pending = list(store.pending)
        for ids, error in (([], ValueError), ([0, 0], ValueError), ([0, True], ValueError),
                           ([99], ValueError), ([0, 1, 2], MemoryError)):
            with self.subTest(ids=ids), self.assertRaises(error):
                with store.experts(0, ids):
                    pass
            self.assertEqual(store.pending, original_pending)
            self.assertEqual(pins(store.gpu), 2)
        store.reap(force=True)
        store.gpu.close()
        store.host.close()

    def test_failed_group_fence_keeps_pending_leases_for_retry(self):
        store = store_fixture()
        with store.experts(0, [0, 1]):
            pass
        pending = list(store.pending)
        pending[0][0].fail_once = True
        with self.assertRaisesRegex(RuntimeError, 'event synchronization'):
            store.reap(force=True)
        self.assertEqual(store.pending, pending)
        self.assertEqual(pins(store.gpu), 2)
        store.reap(force=True)
        self.assertEqual(store.pending, [])
        self.assertEqual(pins(store.gpu), 0)
        store.gpu.close()
        store.host.close()

    def test_failed_capacity_fence_keeps_pending_lease_for_retry(self):
        store = store_fixture()
        with store.expert(0, 0):
            pass
        pending = list(store.pending)
        pending[0][0].fail_once = True
        with self.assertRaisesRegex(RuntimeError, 'event synchronization'):
            with store.expert(1, 0):
                self.fail('failed fence must not admit a replacement consumer')
        self.assertEqual(store.pending, pending)
        self.assertEqual(pins(store.gpu), 1)
        with store.expert(1, 0) as payload:
            self.assertEqual(int(payload['weight'][0]), 3)
        store.reap(force=True)
        store.gpu.close()
        store.host.close()

    def test_registration_is_bounded_lazy_and_same_limit_reenable_is_safe(self):
        store = store_fixture()
        block = 64*2**20
        # Metadata only: no large allocation is needed to test registration.
        store.host.slots, store.host.stride = 4, block
        store.host.virtual = SimpleNamespace(address=0x100000000, committed=0)
        store.enable_host_registration(2*block+7)
        registration = store.uploader.registered
        self.assertEqual(registration.limit, 2*block)
        self.assertEqual(store.torch.cuda.registrations, [])
        store.host.virtual.committed = block
        registration.grow()
        store.host.virtual.committed = 4*block
        registration.grow()
        self.assertEqual(registration.bytes, 2*block)
        self.assertEqual([call[2] for call in store.torch.cuda.registrations], [block, block])
        store.uploader.use_registered = False
        store.enable_host_registration(2*block)
        self.assertIs(store.uploader.registered, registration)
        self.assertTrue(store.uploader.use_registered)
        with self.assertRaises(ValueError):
            store.enable_host_registration(3*block)
        registration.close()
        self.assertEqual([call[0] for call in store.torch.cuda.registrations],
                         ['register', 'register', 'unregister', 'unregister'])
        store.host.virtual = None
        store.gpu.close()
        store.host.close()

    def test_registered_dma_retains_host_lease_until_event_completion(self):
        store = store_fixture()
        uploader = StagedUploader.__new__(StagedUploader)
        uploader.torch = store.torch
        uploader.buffers = torch.empty((2, 16), dtype=torch.uint8)
        uploader.stream = Stream(store.torch.cuda)
        uploader.pending = []
        uploader.device_seconds = uploader.direct_bytes = 0
        uploader.use_registered = True
        uploader.registered = SimpleNamespace(grow=lambda: None, contains=lambda source, n: True,
                                             segments=lambda source, n: [(0, n)])
        lease = store.host.acquire((0, 0), lambda target: target.fill_(37))
        destination = DeviceAlias(torch.empty(16, dtype=torch.uint8))
        transferred = uploader.copy(destination, lease.value['data'], 16, lease)
        self.assertTrue(transferred)
        self.assertEqual(pins(store.host), 1)
        self.assertEqual(uploader.direct_bytes, 16)
        uploader.reap(max_pending=8)
        self.assertEqual(pins(store.host), 1)
        # A different host demand cannot evict the in-flight DMA source.
        other = store.host.acquire((1, 0), lambda target: target.fill_(99))
        with self.assertRaises(MemoryError):
            store.host.acquire((2, 0), lambda target: target.zero_())
        self.assertTrue(torch.equal(destination.value, torch.full((16,), 37, dtype=torch.uint8)))
        uploader.pending[0][1].ready = True
        uploader.reap(max_pending=8)
        self.assertEqual(pins(store.host), 1)  # Only the independent lease remains.
        self.assertTrue(lease._closed)
        self.assertEqual(uploader.pending, [])
        other.close()
        store.gpu.close()
        store.host.close()


if __name__ == '__main__':
    unittest.main()
