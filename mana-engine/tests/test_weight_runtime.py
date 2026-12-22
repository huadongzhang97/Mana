import json
import tempfile
import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mana_engine.reference.backend import F32ExpertExecutor, cpu_expert
from mana_engine.core.budget import BudgetComponent, BudgetExceeded, BudgetManager, size_bytes, slot_capacity
from mana_engine.core.cache import TierCache
from mana_engine.core.execution import WeightLease, submit_expert
from mana_engine.core.weights import Quantization, TensorLayout, WeightGroup, WeightDescriptor
from mana_engine.core.weight_adapters import NativeExpertIndex, describe_weights
from mana_engine.core.planner import Strategies
from mana_engine.reference.runtime import Runtime, SourceLease
from test_model import fixture


def group(layer=0, count=2, hidden=2, ffn=3, offset=0):
    size = hidden*ffn*4
    tensors = tuple(TensorLayout(role, "weights.bin", offset + i*size, size, 3*size,
                                 shape, Quantization("none", "F32"))
                    for i, (role, shape) in enumerate((("gate", (ffn, hidden)),
                                                      ("up", (ffn, hidden)), ("down", (hidden, ffn)))))
    return WeightGroup("layer.%d.experts" % layer, "expert", layer, count, tensors, 3*size, 3*size,
                       operation="swiglu")


class DescriptorTests(unittest.TestCase):
    def test_qwen_gguf_manifest_uses_native_descriptor_without_a_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "weights.bin").write_bytes(bytes(144))
            (root / "qwen.json").write_text(json.dumps(dict(
                schema=2, format="gguf", source_repo="sample", source_revision="revision",
                quantization="GSQ-RCO-Q2_0")), encoding="utf-8")
            with patch("mana_engine.core.gguf_index.NativeGGUFIndex") as create:
                index = create.return_value
                index.architecture = "qwen4exp"
                index.descriptor.return_value = WeightDescriptor("qwen4exp", (group(),))
                actual = describe_weights(root)
                create.assert_called_once_with(root)
                self.assertEqual((actual.source_repo, actual.source_revision), ("sample", "revision"))
                index.architecture = "other"
                with self.assertRaisesRegex(ValueError, "expected Qwen GGUF"):
                    describe_weights(root)

    def test_unregistered_safetensors_architecture_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {}}), encoding="utf-8")
            for config in ({"model_type": "unregistered_moe"}, {}):
                with self.subTest(config=config):
                    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "unsupported sharded safetensors model_type"):
                        describe_weights(root)

    def test_heterogeneous_layers_roundtrip_and_exact_tensor_ranges(self):
        groups = (group(), group(layer=3, count=1, hidden=3, ffn=5, offset=144))
        original = WeightDescriptor("test-mixed", groups)
        descriptor = WeightDescriptor.from_dict(json.loads(json.dumps(original.to_dict())))
        self.assertEqual(descriptor, original)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = bytes(i % 256 for i in range(324))
            (root / "weights.bin").write_bytes(payload)
            descriptor.validate_files(root)
            for g in descriptor.groups:
                for index in range(g.count):
                    for t in g.block(index).tensors:
                        with (root / t.file).open("rb") as f:
                            f.seek(t.offset)
                            self.assertEqual(f.read(t.nbytes), payload[t.offset:t.offset+t.nbytes])
            self.assertEqual(descriptor.summary()["blocks"], 3)
            self.assertEqual(descriptor.summary()["encoded_bytes"], 324)
            (root / "weights.bin").write_bytes(payload[:-1])
            with self.assertRaisesRegex(ValueError, "truncated"):
                descriptor.validate_files(root)

    def test_packed_quantization_scales_and_cross_file_offsets(self):
        q = Quantization("example-int4", "U8", 32)
        tensors = (TensorLayout("gate", "shard-a.bin", 32, 64, 64, (4, 32), q),
                   TensorLayout("gate.scales", "shard-b.bin", 8, 8, 8, (4,), Quantization("none", "F16")))
        d = WeightDescriptor("quant-fixture", (WeightGroup("experts", "expert", 0, 3, tensors, 80, 256),))
        self.assertEqual(d.groups[0].block(2).tensors[0].offset, 160)
        self.assertEqual(d.groups[0].block(2).tensors[1].offset, 24)
        self.assertEqual(d.summary()["encoded_bytes"], 216)
        self.assertEqual(WeightDescriptor.from_dict(json.loads(json.dumps(d.to_dict()))), d)
        self.assertFalse(F32ExpertExecutor().supports(d.groups[0].block(0), "cpu"))
        self.assertFalse(F32ExpertExecutor().supports(replace(group(), operation="gelu").block(0), "cpu"))

    def test_bad_schema_ranges_sizes_and_paths_are_rejected(self):
        for path in ("../weights.bin", "C:/weights.bin", "/weights.bin", "a\\b", "a:b"):
            with self.assertRaises(ValueError):
                replace(group().tensors[0], file=path)
        for field in (dict(offset=-1), dict(nbytes=25), dict(stride=-1), dict(shape=(0, 2))):
            with self.assertRaises(ValueError):
                replace(group().tensors[0], **field)
        with self.assertRaises(ValueError):
            WeightDescriptor.from_dict(dict(schema=99))
        with self.assertRaises(ValueError):
            WeightDescriptor("duplicate", (group(), group()))
        with self.assertRaises(IndexError):
            group().block(2)

    def test_uniform_slot_bridge_accounts_for_largest_block(self):
        groups = (group(), group(3, 3, 3, 5))
        self.assertEqual(slot_capacity(groups, 400),
                         dict(slots=2, stride_bytes=180, reserved_bytes=360, unused_bytes=40))
        self.assertEqual(slot_capacity(groups, 10**6)["slots"], 5)
        self.assertEqual(slot_capacity(groups, 0)["slots"], 0)

    def test_index_has_explicit_expert_count_and_validates_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "native_experts.txt"
            path.write_text("# strata native experts v3: (n_expert 2)\n0 42 42 0 24 0 16 32\n1 42 42 48 48 48 80 112\n")
            index = NativeExpertIndex.read(tmp)
            self.assertEqual(index.experts_per_layer, 2)
            self.assertEqual([g.count for g in index.descriptor("weights.bin").groups], [2, 2])
            path.write_text(path.read_text().replace("1 42 42 48", "1 42 42 49"))
            with self.assertRaises(ValueError):
                NativeExpertIndex.read(tmp)

    def test_q4_v4_per_role_shards_and_mixed_projection_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "native_experts.txt"
            # h=2560, f=640, Q4_K gate/up=921600 B, Q5_1 down=1228800 B.
            p.write_text("# strata native experts v4: (n_expert 512)\n"
                         "0 12 7 0 3072000 64 128 256 a.gguf,a.gguf,b.gguf\n")
            index = NativeExpertIndex.read(tmp)
            g = index.descriptor("UD-Q4_K_XL/main.gguf", "UD-Q4_K_XL", 2560, 640).groups[0]
            self.assertEqual([t.file for t in g.tensors], ["UD-Q4_K_XL/a.gguf"]*2+["UD-Q4_K_XL/b.gguf"])
            self.assertEqual([t.nbytes for t in g.tensors], [921600, 921600, 1228800])
            self.assertEqual(g.block(511).tensors[2].offset, 256+511*1228800)
            self.assertEqual(g.device_bytes, 3072000)
            with self.assertRaises(ValueError):
                index.descriptor("main.gguf", "UD-Q4_K_XL", 2560, 512)
            p.write_text(p.read_text().replace("v4:", "v3:"))
            with self.assertRaises(ValueError):
                NativeExpertIndex.read(tmp)
            p.write_text("# strata native experts v4: (n_expert 512)\n"
                         "0 12 7 0 3072000 64 128 256 a.gguf,b.gguf\n")
            with self.assertRaises(ValueError):
                NativeExpertIndex.read(tmp)


class BudgetTests(unittest.TestCase):
    def test_atomic_placement_failure_and_idempotent_release(self):
        memory = BudgetManager(100, 20)
        with self.assertRaises(BudgetExceeded):
            memory.reserve_many((BudgetComponent("dense", "ram", 80), BudgetComponent("kv", "gpu", 21)))
        self.assertEqual(memory.snapshot()["peak"], dict(ram=0, gpu=0))
        parts = memory.reserve_many((BudgetComponent("dense", "ram", 80), BudgetComponent("kv", "gpu", 20)))
        self.assertIsNone(memory.try_reserve("ram", 21, "expert"))
        for part in parts:
            part.close()
            part.close()
        self.assertEqual(memory.snapshot()["current"], dict(ram=0, gpu=0))

    def test_concurrent_admission_never_exceeds_limit(self):
        memory = BudgetManager(64, 0)
        barrier = threading.Barrier(8)
        def allocate(_):
            reservation = memory.try_reserve("ram", 16, "inflight")
            barrier.wait(timeout=3)
            if reservation:
                reservation.close()
            return reservation is not None
        with ThreadPoolExecutor(max_workers=8) as pool:
            accepted = list(pool.map(allocate, range(8)))
        self.assertEqual(sum(accepted), 4)
        self.assertEqual(memory.snapshot()["peak"]["ram"], 64)
        self.assertEqual(memory.snapshot()["current"]["ram"], 0)

    def test_two_caches_share_capacity_with_variable_sized_entries(self):
        memory = BudgetManager(20, 0)
        a = TierCache(20, lambda k: 0, memory=memory)
        b = TierCache(20, lambda k: 0, memory=memory)
        entry = a.reserve((0, 0), 10, pin=True)
        self.assertIsNone(b.reserve((0, 1), 12))
        with self.assertRaisesRegex(RuntimeError, "leased"):
            a.abort(entry)
        a.publish(entry, b"payload")
        a.release(entry)
        a.publish(a.reserve((0, 1), 11), b"new")
        self.assertIsNotNone(b.reserve((0, 2), 9))
        self.assertEqual(memory.snapshot()["current"]["ram"], 20)
        a.close()
        b.close()
        self.assertEqual(memory.snapshot()["current"]["ram"], 0)

    def test_invalid_budgets_are_rejected(self):
        for value in (-1, float("nan"), float("inf"), True, 1e308):
            with self.assertRaises(ValueError):
                size_bytes(value, 2**20)
        with self.assertRaises(ValueError):
            BudgetManager(1.5, 0)

    def test_disposal_failure_keeps_ownership_and_inflight_close_is_rejected(self):
        memory = BudgetManager(8, 0)
        def fail(value):
            raise RuntimeError("disposal failed")
        cache = TierCache(8, lambda k: 0, dispose=fail, memory=memory)
        entry = cache.reserve((0, 0), 8)
        cache.publish(entry, "device pointer")
        with self.assertRaisesRegex(RuntimeError, "disposal"):
            cache.close()
        self.assertEqual(cache.bytes, 8)
        self.assertEqual(memory.snapshot()["current"]["ram"], 8)
        cache.dispose = lambda value: None
        cache.close()
        entry = cache.reserve((0, 1), 8)
        entry.value = Future()
        with self.assertRaisesRegex(RuntimeError, "in-flight"):
            cache.close()
        with self.assertRaisesRegex(RuntimeError, "in-flight"):
            cache.abort(entry)
        entry.value.cancel()
        cache.abort(entry)
        self.assertEqual(memory.snapshot()["current"]["ram"], 0)


class ExecutionTests(unittest.TestCase):
    def test_completed_read_waiting_for_publication_keeps_its_cache_entry(self):
        # Future.result() may return before its publication callback acquires
        # the cache lock. Releasing the last consumer must not abort that load.
        runtime = Runtime.__new__(Runtime)
        runtime.ram = TierCache(8, lambda k: 0)
        entry = runtime.ram.reserve((0, 0), 8, pin=True)
        future = Future()
        entry.value = future
        future.set_result(b"payload")
        runtime.release_source(SourceLease(future, entry))
        self.assertIs(runtime.ram.entries[(0, 0)], entry)
        self.assertTrue(runtime.ram.publish(entry, future))
        runtime.ram.close()

    def delayed(self, future):
        class Backend:
            def supports(self, block, device):
                return True
            def submit(self, block, value, inputs, device):
                return future
        return Backend()

    def test_pending_execution_and_timeout_hold_cache_lease(self):
        memory = BudgetManager(72, 0)
        cache = TierCache(72, lambda k: 0, memory=memory)
        entry = cache.reserve((0, 0), 72, pin=True)
        cache.publish(entry, np.ones(18, dtype=np.float32))
        lease = WeightLease(entry.value, lambda: cache.release(entry))
        future = Future()
        ticket = submit_expert(self.delayed(future), group().block(0), lease, np.ones((1, 2)))
        with self.assertRaises(TimeoutError):
            ticket.result(timeout=0)
        with self.assertRaisesRegex(RuntimeError, "still used"):
            lease.close()
        self.assertIsNone(cache.reserve((1, 0), 72))
        future.set_result("finished")
        self.assertEqual(ticket.result(), "finished")
        self.assertEqual(ticket.result(), "finished")
        self.assertIsNotNone(cache.reserve((1, 0), 72))
        cache.close()
        self.assertEqual(memory.snapshot()["current"]["ram"], 0)

    def test_failed_completion_releases_once_and_unsupported_is_not_submitted(self):
        released, future = [], Future()
        lease = WeightLease("data", lambda: released.append(1))
        ticket = submit_expert(self.delayed(future), group().block(0), lease, None)
        future.set_exception(IOError("failed execution"))
        with self.assertRaises(IOError):
            ticket.result()
        lease.close()
        self.assertEqual(released, [1])
        lease = WeightLease("data", lambda: released.append(2))
        with self.assertRaisesRegex(ValueError, "does not support"):
            submit_expert(F32ExpertExecutor(), group().block(0), lease, None, "gpu")
        self.assertEqual(released, [1])
        lease.close()
        self.assertEqual(released, [1, 2])

    def test_fp32_execution_preserves_existing_math(self):
        rng = np.random.RandomState(37)
        blob, inputs = rng.randn(18).astype(np.float32), rng.randn(4, 2).astype(np.float32)
        released = []
        expected = cpu_expert(blob, inputs, 2, 3)
        actual = submit_expert(F32ExpertExecutor(), group().block(0),
                               WeightLease(blob, lambda: released.append(True)), inputs).result()
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(released, [True])

    def test_runtime_read_failure_does_not_leak_reserved_cache_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            descriptor = describe_weights(root)
            self.assertEqual(descriptor.summary()["blocks"], 8)
            runtime = Runtime(root, Strategies(), 4096, 0, maximum=8, io_workers=1)
            try:
                with patch.object(runtime.store, "read", side_effect=IOError("read failed")):
                    lease = runtime.source((0, 0))
                    with self.assertRaises(IOError):
                        lease.future.result()
                    runtime.release_source(lease)
                self.assertEqual(runtime.ram.bytes, 0)
                lease = runtime.source((0, 0))
                lease.future.result()
                runtime.release_source(lease)
                self.assertEqual(runtime.ram.bytes, 4096)
            finally:
                runtime.close()
            self.assertEqual(runtime.memory.snapshot()["current"], dict(ram=0, gpu=0))
