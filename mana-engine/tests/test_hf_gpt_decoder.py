"""CPU-only ownership and commit tests for the complete native decoder."""
import ctypes
from types import SimpleNamespace
import unittest

from mana_engine.backends.gpt_oss.hf_gpt_decoder import GptDecoderReport, GptNativeDecoder


class Tensor:
    device = 'cuda'
    dtype = 'bf16'
    shape = (1, 32)

    def data_ptr(self):
        return 100

    def is_contiguous(self):
        return True


class Epoch:
    def __init__(self, events, allowed=None):
        self.events, self.allowed = events, allowed
        self.gpu_keys = {(0, 1)}

    def record_successes(self, traces, after_token=None):
        for trace in traces:
            self.events.append(('trace', trace))
            if after_token is not None:
                after_token()

    def record_partial_success(self, trace, begin, end, already_recorded=()):
        if self.allowed is not None and any(layer not in self.allowed for layer in range(begin, end)):
            raise AssertionError('earlier evicted layer recorded against a later resident epoch')
        self.events.append(('partial', begin, end, set(already_recorded)))


def setup_decoder():
    events = []
    model = SimpleNamespace(closed=False, config=dict(vocab_size=32, num_hidden_layers=3,
        num_experts_per_tok=2, num_local_experts=4), position=5, context=32,
        torch=SimpleNamespace(bfloat16='bf16'), device='cuda', last_routes=[])
    model.store = SimpleNamespace(host=SimpleNamespace(retain=lambda: events.append('host-retain')),
                                 gpu=SimpleNamespace(retain=lambda: events.append('gpu-retain')))
    counters = dict.fromkeys(('native_tokens', 'native_fault_tokens', 'native_jobs',
        'native_cpu_experts', 'native_gpu_experts', 'native_cpu_ns', 'native_cpu_seconds',
        'native_cpu_hits', 'native_gpu_hits'), 0)
    decoder = GptNativeDecoder(model)
    decoder.pipeline = SimpleNamespace(_counters=counters, epoch=Epoch(events),
        abort=lambda: events.append('abort'))
    decoder.ctx, decoder.logits, decoder._stream = 1, Tensor(), SimpleNamespace(cuda_stream=7)
    decoder.prepare = lambda: events.append('prepare')
    decoder.dll = SimpleNamespace(gpt_decoder_last_error=lambda: b'injected failure')
    model._forward_impl = lambda *a, **kw: (_ for _ in ()).throw(AssertionError('Python model execution'))
    return decoder, model, events


def fill_report(pointer, position, completed, emitted=0, status=0, fault_layer=-1, fault_input=-1):
    report = ctypes.cast(pointer, ctypes.POINTER(GptDecoderReport)).contents
    report.status, report.position = status, position+completed
    report.completed, report.emitted = completed, emitted
    report.fault_layer, report.fault_expert, report.fault_input = fault_layer, 2, fault_input
    report.jobs, report.cpu_experts, report.gpu_experts = completed*3, completed*5, completed
    report.cpu_ns, report.elapsed_ns, report.sampling_ns = 100, 200, 20


def fill_routes(routes, tokens=1):
    for i in range(tokens*6):
        routes[i] = i % 2


def generator(decoder, sequence):
    def run(ctx, initial, position, maximum, eos, eos_count, final,
            output, times, routes, stream, callback, user, report):
        emitted, status = 0, 0
        for token in sequence[:maximum]:
            output[emitted], times[emitted] = token, 1000*(emitted+1)
            stop = callback(token, emitted, times[emitted], user)
            emitted += 1
            if stop:
                status = 4
                break
            if token in list(eos[:eos_count]):
                break
        completed = max(0, emitted-1)
        fill_routes(routes, completed)
        fill_report(report, position, completed, emitted, status)
        return 0
    decoder.dll.gpt_decoder_generate = run


class NativeDecoderCoordinationTests(unittest.TestCase):
    def test_generation_commits_consumed_prefix_and_retention_per_token(self):
        decoder, model, events = setup_decoder()
        generator(decoder, [8, 9, 10])
        emitted = []
        result = decoder.generate_from_logits(Tensor(), 3, on_token=emitted.append)
        self.assertEqual(result['token_ids'], [8, 9, 10])
        self.assertEqual(result['consumed_ids'], [8, 9])
        self.assertEqual(emitted, [8, 9, 10])
        self.assertEqual(model.position, 7)
        self.assertEqual(events.count('host-retain'), 2)
        self.assertEqual(events.count('gpu-retain'), 2)
        self.assertTrue(result['retention_committed'])
        self.assertFalse(decoder.active)
        self.assertEqual(decoder.stats()['decoder_tokens'], 2)

    def test_eos_first_does_not_consume_or_freeze_retention(self):
        decoder, model, events = setup_decoder()
        generator(decoder, [8, 9, 10])
        result = decoder.generate_from_logits(Tensor(), 3, eos=[8])
        self.assertEqual(result['token_ids'], [8])
        self.assertEqual(result['consumed_ids'], [])
        self.assertEqual(model.position, 5)
        self.assertNotIn('host-retain', events)

    def test_callback_stop_has_no_unemitted_consumed_token(self):
        decoder, model, _ = setup_decoder()
        generator(decoder, [8, 9, 10])
        seen = []
        def emit(token):
            seen.append(token)
            return len(seen) == 2
        result = decoder.generate_from_logits(Tensor(), 3, on_token=emit)
        self.assertEqual(result['token_ids'], [8, 9])
        self.assertEqual(result['consumed_ids'], [8])
        self.assertEqual(model.position, 6)
        self.assertTrue(result['cancelled'])

    def test_callback_exception_drains_and_preserves_original_error(self):
        decoder, model, events = setup_decoder()
        generator(decoder, [8, 9, 10])
        error = ValueError('display failure')
        def emit(token):
            raise error
        with self.assertRaises(ValueError) as caught:
            decoder.generate_from_logits(Tensor(), 3, on_token=emit)
        self.assertIs(caught.exception, error)
        self.assertEqual(events[-1], 'abort')
        self.assertEqual(model.position, 5)
        self.assertFalse(decoder.active)

    def test_invalid_budget_and_eos_are_rejected_before_prepare(self):
        for budget, eos in ((0, []), (True, []), (40, []), (2, [True]), (2, [32])):
            decoder, model, events = setup_decoder()
            with self.subTest(budget=budget, eos=eos), self.assertRaises(ValueError):
                decoder.generate_from_logits(Tensor(), budget, eos)
            self.assertEqual(events, [])
            self.assertEqual(model.position, 5)

    def test_forward_commits_once_and_leaves_retention_to_session(self):
        decoder, model, events = setup_decoder()
        def forward(ctx, token, position, output, routes, stream, report):
            fill_routes(routes)
            fill_report(report, position, 1)
            return 0
        decoder.dll.gpt_decoder_forward = forward
        self.assertIs(decoder.forward(8), decoder.logits)
        self.assertEqual(model.position, 6)
        self.assertNotIn('host-retain', events)
        self.assertEqual(decoder.pipeline._counters['native_tokens'], 1)

    def test_fault_continuation_records_each_layer_under_its_own_epoch(self):
        decoder, model, events = setup_decoder()
        decoder.pipeline.epoch.allowed = {0}
        faults = [1, 2]
        def get_routes(ctx, routes, layer_ptr):
            fill_routes(routes)
            ctypes.cast(layer_ptr, ctypes.POINTER(ctypes.c_int32)).contents.value = faults[0]
            return 0
        def load(layer, ids):
            events.append(('load', layer, list(ids)))
            decoder.pipeline.epoch = Epoch(events, {layer})
            return {(layer, 1)}
        def resume(ctx, output, routes, stream, report):
            layer = faults.pop(0)
            fill_routes(routes)
            fill_report(report, model.position, int(layer == 2),
                        status=1 if layer == 1 else 0, fault_layer=2)
            return 0
        decoder.dll.gpt_decoder_get_fault_routes = get_routes
        decoder.dll.gpt_decoder_resume = resume
        decoder._load_fault_layer = load
        report = GptDecoderReport(status=1, fault_layer=1, fault_input=8, position=5)
        decoder._resolve_fault(report, retain=True)
        self.assertEqual(model.position, 6)
        self.assertEqual([e for e in events if isinstance(e, tuple) and e[0] == 'partial'],
                         [('partial', 0, 1, set()), ('partial', 1, 2, {(1, 1)}),
                          ('partial', 2, 3, {(2, 1)})])
        self.assertEqual(events.count('host-retain'), 1)
        self.assertEqual(decoder.pipeline._counters['native_tokens'], 1)

    def test_destroy_failure_keeps_borrowed_owners_until_retry(self):
        decoder, _, events = setup_decoder()
        graph = SimpleNamespace(close=lambda: events.append('graph-close'))
        decoder.graphs = graph
        decoder._owners = [object()]
        decoder.dll.gpt_decoder_destroy = lambda ctx: -1
        with self.assertRaisesRegex(RuntimeError, 'gpt_decoder_destroy'):
            decoder.close()
        self.assertEqual(decoder.ctx, 1)
        self.assertIs(decoder.graphs, graph)
        self.assertEqual(len(decoder._owners), 1)
        self.assertNotIn('graph-close', events)
        decoder.dll.gpt_decoder_destroy = lambda ctx: 0
        decoder.close()
        self.assertTrue(decoder.closed)
        self.assertEqual(events, ['graph-close'])

    def test_deleted_context_cleanup_error_never_retries_opaque_pointer(self):
        decoder, _, events = setup_decoder()
        decoder.graphs = SimpleNamespace(close=lambda: events.append('graph-close'))
        calls = []
        decoder.dll.gpt_decoder_destroy = lambda ctx: calls.append(ctx) or -2
        with self.assertRaises(RuntimeError):
            decoder.close()
        self.assertIsNone(decoder.ctx)
        decoder.close()
        self.assertEqual(calls, [1])
        self.assertEqual(events, ['graph-close'])

    def test_active_close_and_state_discard_are_rejected(self):
        decoder, _, _ = setup_decoder()
        decoder.active = True
        with self.assertRaises(RuntimeError):
            decoder.close()
        with self.assertRaises(RuntimeError):
            decoder.discard_fault()


if __name__ == '__main__':
    unittest.main()
