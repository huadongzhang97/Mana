"""Opt-in real pinned-DMA lifecycle checks with tiny original encoded experts.

Run with MANA_ENGINE_TEST_TINY_CUDA=1. No model downloads or large arena are needed.
Results remain on CUDA until every iteration has completed, so per-result CPU
copies cannot accidentally fence the pinned-output reuse under test.
"""
from contextlib import contextmanager
import os
from types import SimpleNamespace
import unittest


class TinyHybridStore:
    def __init__(self, torch, architecture, groups, host_slots, gpu_hits):
        self.torch = torch
        self.index = SimpleNamespace(architecture=architecture, groups=groups)
        self.host = SimpleNamespace(slots=host_slots)
        self.gpu = SimpleNamespace(slots=4, cache=SimpleNamespace(entries=dict.fromkeys(gpu_hits)))
        self.uploader = SimpleNamespace(reap=lambda **kwargs: None)
        self.cpu_threads, self.cpu_experts = 2, -1
        self.profile_hybrid = False
        self.host_active = self.host_peak = 0
        self.gpu_active = 0
        self.payloads = groups
        self.device_payloads = {key: {name: value.cuda() for name, value in groups[key].items()}
                                for key in gpu_hits}

    def reap(self, force=False):
        pass

    @contextmanager
    def host_expert(self, layer, expert):
        self.host_active += 1
        self.host_peak = max(self.host_peak, self.host_active)
        if self.host_active > self.host.slots:
            raise AssertionError('CPU readers exceeded the bounded host slots')
        try:
            yield self.payloads[layer, expert]
        finally:
            self.host_active -= 1

    @contextmanager
    def experts(self, layer, ids):
        self.gpu_active += len(ids)
        try:
            payloads = []
            for expert in ids:
                key = layer, expert
                if key not in self.device_payloads:
                    self.device_payloads[key] = {name: value.cuda() for name, value in self.payloads[key].items()}
                payloads.append(self.device_payloads[key])
            yield payloads
        finally:
            self.gpu_active -= len(ids)


@unittest.skipUnless(os.environ.get('MANA_ENGINE_TEST_TINY_CUDA') == '1', 'opt-in tiny CUDA probe')
class HybridPinnedCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mana_engine.core.weight_runtime import load_torch
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        from mana_engine.backends.shared.hf_quant import HFKernels
        from mana_engine.backends.shared.hf_hybrid import HybridExperts
        import tests.test_hf_cpu as fixtures
        cls.t = load_torch()
        if not cls.t.cuda.is_available():
            raise unittest.SkipTest('CUDA unavailable')
        cls.cpu_type = HFCpuExperts
        cls.kernels = HFKernels(cls.t)
        if not cls.kernels.has_grouped:
            raise unittest.SkipTest('grouped native GPU kernel unavailable')
        cls.hybrid_type = HybridExperts
        cls.fixture = fixtures.HFCpuTests()
        cls.fixture.t = cls.t

    def gpu_compute(self, x, payloads, architecture):
        t, k = self.t, self.kernels
        if architecture == 'gpt_oss':
            from mana_engine.adapters.gpt_oss.gpt_oss import interleaved_swiglu
            gate = k.grouped_linear(x, payloads, 'gate_up_proj')
            activated = interleaved_swiglu(gate, t, 7.)
        else:
            gate = k.grouped_linear(x, payloads, 'gate_proj')
            up = k.grouped_linear(x, payloads, 'up_proj')
            if architecture == 'glm5_next':
                gate, up = gate.clamp(max=7.), up.clamp(min=-7., max=7.)
            activated = t.nn.functional.silu(gate)*up
        return k.grouped_linear(activated, payloads, 'down_proj')

    def exercise(self, architecture, *, host_slots, mixed, cross_stream):
        t = self.t
        t.manual_seed(247)
        groups = {(layer, expert): self.fixture.payload(architecture)
                  for layer in range(3) for expert in range(3)}
        hits = [(layer, 1) for layer in range(3)] if mixed else []
        store = TinyHybridStore(t, architecture, groups, host_slots, hits)
        # HybridExperts owns and closes its CPU service. Each exercise needs
        # a fresh instance, including subtests of the same architecture sweep.
        cpu = self.cpu_type(t, threads=2)
        self.addCleanup(cpu.close)
        executor = self.hybrid_type(store, cpu)
        inputs = (t.randn(12, 64)*.25).bfloat16()
        routes = [[(row+offset)%3 for offset in range(3)] for row in range(len(inputs))]
        expected = [cpu.compute(inputs[row:row+1], [groups[row%3, e] for e in routes[row]], architecture)
                    for row in range(len(inputs))]
        device_inputs = inputs.cuda()
        device_routes = t.tensor(routes, device='cuda')
        streams = [t.cuda.Stream(), t.cuda.Stream()] if cross_stream else [t.cuda.current_stream()]
        t.cuda.synchronize()  # Fixture readiness only; no per-result fence below.
        outputs, output_pointers, input_pointers = [], [], []
        try:
            for row in range(len(inputs)):
                with t.cuda.stream(streams[row%len(streams)]), t.inference_mode():
                    x = device_inputs[row:row+1]
                    got_routes = executor.route_to_host(device_routes[row:row+1], x)
                    self.assertEqual(got_routes, [routes[row]])
                    # Keep a small real stream backlog ahead of result DMA.
                    if hasattr(t.cuda, '_sleep'):
                        t.cuda._sleep(100000)
                    output = executor.run(x, row%3, routes[row],
                        lambda payloads: self.gpu_compute(x, payloads, architecture), 7.)
                    outputs.append(output)
                    output_pointers.append(executor._cpu_output.data_ptr())
                    input_pointers.append(executor._hidden_host.data_ptr())
                    self.assertTrue(executor._cpu_output.is_pinned())
                    self.assertTrue(executor._hidden_host.is_pinned())
                    self.assertEqual(store.host_active, 0)
                    self.assertEqual(store.gpu_active, 0)
            executor.close()  # Fences final pinned-source DMA before disposal.
            t.cuda.synchronize()
            self.assertEqual(len(set(output_pointers)), 1)
            self.assertEqual(len(set(input_pointers)), 1)
            self.assertLessEqual(store.host_peak, host_slots)
            for actual, reference in zip(outputs, expected):
                t.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0, equal_nan=True)
            if mixed:
                self.assertEqual(executor.gpu_experts, len(inputs))
                self.assertEqual(executor.cpu_experts, 2*len(inputs))
            else:
                self.assertEqual(executor.gpu_experts, 0)
                self.assertEqual(executor.cpu_experts, 3*len(inputs))
        finally:
            executor.close()
            t.cuda.synchronize()

    def test_cross_layer_pinned_reuse_keeps_old_cuda_results(self):
        for architecture in ('gpt_oss', 'mimo_v2', 'glm5_next'):
            with self.subTest(architecture=architecture):
                self.exercise(architecture, host_slots=4, mixed=False, cross_stream=False)

    def test_alternating_streams_fence_preceding_output_dma(self):
        for architecture in ('gpt_oss', 'mimo_v2', 'glm5_next'):
            with self.subTest(architecture=architecture):
                self.exercise(architecture, host_slots=4, mixed=False, cross_stream=True)

    def test_tiny_ram_requires_multiple_cpu_batches_per_layer(self):
        self.exercise('mimo_v2', host_slots=2, mixed=False, cross_stream=False)

    def test_gpu_hit_and_cpu_misses_keep_original_route_order(self):
        for architecture in ('gpt_oss', 'mimo_v2', 'glm5_next'):
            with self.subTest(architecture=architecture):
                self.exercise(architecture, host_slots=4, mixed=True, cross_stream=True)


if __name__ == '__main__':
    unittest.main()
