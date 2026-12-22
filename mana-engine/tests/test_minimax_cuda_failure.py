"""Regressions for an asynchronous fault during MiniMax expert prefill."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mana_engine.adapters.minimax.minimax import MiniMaxModel
from mana_engine.core.execution import CudaCompletion, ExecutionTicket, WeightLease, cuda_context_failed
from mana_engine.core.prefill_loan import WindowLoan
from mana_engine.adapters.minimax.minimax import _DEFAULT_PINNING, _host_pin_budget


class MiniMaxFailureTests(unittest.TestCase):
    def setUp(self):
        self.fault = RuntimeError("CUDA error: an illegal memory access was encountered")

    def test_event_failure_does_not_poll_again_or_release(self):
        event = Mock()
        event.synchronize.side_effect = self.fault
        event.query.side_effect = AssertionError("secondary device query")
        torch = Mock()
        torch.cuda.Event.return_value = event
        release = Mock()
        lease = WeightLease(object(), release)
        lease._claim()
        ticket = ExecutionTicket(CudaCompletion(torch, object()), lease, object())
        with self.assertRaises(RuntimeError) as error:
            ticket.result()
        self.assertIs(error.exception, self.fault)
        self.assertIs(ticket.lease, lease)
        event.query.assert_not_called()
        release.assert_not_called()

    def test_failed_window_cannot_republish_payloads(self):
        gpu = Mock()
        window = WindowLoan(SimpleNamespace(gpu=gpu), 1)
        window.rows.append((3, None, None))
        window.__exit__(RuntimeError, self.fault, None)
        gpu.torch.cuda.current_stream.assert_not_called()
        gpu.free.append.assert_not_called()

    def test_failed_request_cannot_reuse_or_refence_device(self):
        model = MiniMaxModel.__new__(MiniMaxModel)
        model.closed = False
        model.torch = Mock()
        model._generate = Mock(side_effect=self.fault)
        with self.assertRaises(RuntimeError) as error:
            model.generate('prompt')
        self.assertIs(error.exception, self.fault)
        self.assertTrue(model.cuda_failed)
        with self.assertRaisesRegex(RuntimeError, 'Restart'):
            model.generate('second')
        with self.assertRaisesRegex(RuntimeError, 'Restart'):
            model.forward([1])
        model.close()
        model.torch.cuda.synchronize.assert_not_called()
        self.assertEqual(model._generate.call_count, 1)

    def test_recoverable_errors_do_not_quarantine_device(self):
        for exc in (MemoryError(), RuntimeError('CUDA out of memory'),
                    TimeoutError('CUDA event has not completed'), ValueError('bad input')):
            self.assertFalse(cuda_context_failed(exc))

    def test_dflash_upload_policy(self):
        for system in ('nt', 'posix'):
            with patch('mana_engine.adapters.minimax.minimax.os', SimpleNamespace(name=system)):
                self.assertEqual(_host_pin_budget('draft', _DEFAULT_PINNING), 0 if system=='nt' else 64)
                self.assertEqual(_host_pin_budget('draft', None), 0 if system=='nt' else None)
                self.assertEqual(_host_pin_budget('draft', 2), 2)
                self.assertEqual(_host_pin_budget('draft', 0), 0)
                self.assertEqual(_host_pin_budget(None, _DEFAULT_PINNING), 64)
                self.assertIsNone(_host_pin_budget(None, None))
