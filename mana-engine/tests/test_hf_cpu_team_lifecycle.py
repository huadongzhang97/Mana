"""CPU team ownership/store lifetime; fake DLLs, no native workloads."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from mana_engine.backends.shared import hf_cpu as cpu
from mana_engine.backends.shared import hf_runtime as runtime
TORCH = NS(backends=NS(cpu=NS(get_cpu_capability=lambda: 'AVX512')))


class Function:
    def __init__(self, value=0):
        self.value, self.calls = value, []
    def __call__(self, *args):
        self.calls.append(args)
        return self.value


class Library:
    def __init__(self, handle=100):
        self._handle = handle
        for name in ('hf_cpu_abi', 'hf_cpu_supported', 'hf_cpu_ffn', 'hf_cpu_gemv',
                'hf_cpu_ffn_rows', 'hf_cpu_team_configure', 'hf_cpu_team_diagnostics',
                'hf_cpu_team_close', 'hf_cpu_team_stats'):
            setattr(self, name, Function(1 if name in ('hf_cpu_abi', 'hf_cpu_supported') else 0))


class TeamOwnership(unittest.TestCase):
    def setUp(self):
        self.assertFalse(cpu._TEAM_OWNERS)
        self.lib = Library()
        self.exists = patch.object(cpu.Path, 'exists', return_value=True)
        self.cdll = patch.object(cpu.ctypes, 'CDLL', return_value=self.lib)
        self.exists.start(); self.cdll.start()
    def tearDown(self):
        self.exists.stop(); self.cdll.stop()
        self.assertFalse(cpu._TEAM_OWNERS)
    def backend(self, **kwargs):
        return cpu.HFCpuExperts(TORCH, **kwargs)
    def test_default_original_has_no_team_owner(self):
        obj = self.backend()
        self.assertEqual(obj.execution, 'openmp')
        self.assertIn('hf_cpu.', Path(obj.library_path).name)
        self.assertFalse(self.lib.hf_cpu_team_configure.calls)
        obj.close(); obj.close()
        self.assertFalse(self.lib.hf_cpu_team_close.calls)
    def test_two_owners_configure_once_and_last_close(self):
        a, b = self.backend(execution='team'), self.backend(execution='team')
        self.assertEqual(self.lib.hf_cpu_team_configure.calls, [(1, 0, 1, 64)])
        self.assertEqual(cpu._TEAM_OWNERS[100]['owners'], 2)
        a.close(); self.assertFalse(self.lib.hf_cpu_team_close.calls)
        b.close(); self.assertEqual(len(self.lib.hf_cpu_team_close.calls), 1)
    def test_busy_close_retains_owner_and_can_retry(self):
        obj = self.backend(execution='team')
        self.lib.hf_cpu_team_close.value = 4
        with self.assertRaisesRegex(RuntimeError, 'drained'):
            obj.close()
        self.assertFalse(obj.closed)
        self.assertEqual(cpu._TEAM_OWNERS[100]['owners'], 1)
        self.lib.hf_cpu_team_close.value = 0
        obj.close()
    def test_conflicting_threads_do_not_reconfigure_live_dll(self):
        obj = self.backend(execution='team', threads=16)
        with self.assertRaisesRegex(RuntimeError, 'matching'):
            self.backend(execution='team', threads=8)
        self.assertEqual(len(self.lib.hf_cpu_team_configure.calls), 1)
        obj.close()
    def test_shared_os_handle_not_python_wrapper_identity(self):
        a = self.backend(execution='team')
        other = Library(100)
        with patch.object(cpu.ctypes, 'CDLL', return_value=other):
            b = self.backend(execution='team')
        self.assertFalse(other.hf_cpu_team_configure.calls)
        a.close(); b.close()
        self.assertEqual(len(self.lib.hf_cpu_team_close.calls), 1)
    def test_closed_executor_rejects_calls_before_tensor_work(self):
        obj = self.backend()
        obj.close()
        for method, args in ((obj.compute, (None, None, 'gpt_oss')),
                (obj.compute_rows, (None, None, 'gpt_oss')),
                (obj.linear, (None, None, None, 4))):
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                method(*args)
    def test_unknown_execution_rejected(self):
        with self.assertRaises(ValueError):
            self.backend(execution='implicit')


class StoreOwner(unittest.TestCase):
    def store(self, architecture='gpt_oss'):
        value = runtime.HFWeights.__new__(runtime.HFWeights)
        value.index = NS(architecture=architecture)
        value.cpu_execution, value.cpu_threads = 'openmp', 16
        value._cpu_executor, value._cpu_executor_closed = None, False
        value._cpu_executor_lock = threading.RLock()
        value.torch = TORCH
        return value
    def test_getter_is_single_owner_for_concurrent_consumers(self):
        value = self.store(); value.configure_cpu_execution('team')
        created = []
        def make(torch, threads=16, **kwargs):
            obj = NS(threads=threads, kwargs=kwargs); created.append(obj); return obj
        with patch.dict(sys.modules, {'mana_engine.backends.shared.hf_cpu': cpu}), patch.object(cpu, 'HFCpuExperts', side_effect=make):
            with ThreadPoolExecutor(max_workers=4) as pool:
                objects = list(pool.map(lambda _: value.get_cpu_executor(), range(12)))
        self.assertEqual(len(created), 1)
        self.assertTrue(all(obj is objects[0] for obj in objects))
        self.assertEqual(created[0].kwargs, {'execution': 'team'})
    def test_default_preserves_old_constructor_keywords(self):
        value = self.store()
        with patch.dict(sys.modules, {'mana_engine.backends.shared.hf_cpu': cpu}), patch.object(cpu, 'HFCpuExperts', return_value=object()) as factory:
            value.get_cpu_executor()
        factory.assert_called_once_with(TORCH, threads=16)
    def test_mode_change_after_creation_rejected(self):
        value = self.store(); value._cpu_executor = object()
        value.configure_cpu_execution('openmp')
        with self.assertRaisesRegex(RuntimeError, 'cannot change'):
            value.configure_cpu_execution('team')
    def test_team_supported_for_each_native_expert_format(self):
        for architecture in ('gpt_oss','glm5_next','mimo_v2'):
            value=self.store(architecture)
            value.configure_cpu_execution('team')
            self.assertEqual(value.cpu_execution,'team')
            self.assertIsNone(value._cpu_executor)
    def test_borrow_helper_retains_fake_store_contract(self):
        tiny = NS(cpu_threads=7)
        with patch.object(cpu, 'HFCpuExperts', return_value='legacy') as constructor:
            self.assertEqual(cpu.borrow_cpu_executor(tiny, TORCH), 'legacy')
        constructor.assert_called_once_with(TORCH, threads=7)
        shared = NS(get_cpu_executor=lambda: 'shared')
        self.assertEqual(cpu.borrow_cpu_executor(shared), 'shared')
    def test_close_orders_pool_drain_before_single_backend_close(self):
        value = self.store(); order = []
        value._hybrid = NS(close=lambda: order.append('pool drained'))
        value.torch = NS(cuda=NS(synchronize=lambda: order.append('CUDA drained')))
        value.reap = lambda wait: order.append('reap')
        value.uploader = value.host = value.gpu = None
        value.dense, value.encoded_dense, value._dense_scales = {}, {}, {}
        value.reader = NS(close=lambda: order.append('reader closed'))
        value.reservations = []
        value._cpu_executor = NS(close=lambda: order.append('CPU closed'))
        value.close()
        self.assertEqual(order, ['pool drained', 'CUDA drained', 'reap', 'CPU closed', 'reader closed'])
        self.assertTrue(value._cpu_executor_closed)
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            value.get_cpu_executor()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            value.configure_cpu_execution('openmp')
    def test_busy_cpu_close_preserves_all_weight_owners(self):
        value = self.store(); order = []
        value._hybrid = NS(close=lambda: order.append('pool drained'))
        value.torch = NS(cuda=NS(synchronize=lambda: order.append('CUDA drained')))
        value.reap = lambda wait: order.append('reap')
        value.uploader = NS(close=lambda: order.append('uploader freed'))
        value.reader = NS(close=lambda: order.append('reader freed'))
        value.host = NS(close=lambda: order.append('host freed'))
        value.gpu = NS(close=lambda: order.append('GPU freed'))
        value.dense, value.encoded_dense, value._dense_scales = {'dense': 1}, {'encoded': 2}, {'scale': 3}
        value.reservations = [NS(close=lambda: order.append('budget freed'))]
        def busy():
            order.append('CPU busy')
            raise RuntimeError('CPU busy')
        backend = NS(close=busy)
        value._cpu_executor = backend
        with self.assertRaisesRegex(RuntimeError, 'CPU busy'):
            value.close()
        self.assertEqual(order, ['pool drained', 'CUDA drained', 'reap', 'CPU busy'])
        self.assertIs(value._cpu_executor, backend)
        self.assertFalse(value._cpu_executor_closed)
        self.assertEqual(value.dense, {'dense': 1})
        self.assertEqual(value.encoded_dense, {'encoded': 2})
        self.assertEqual(value._dense_scales, {'scale': 3})
        self.assertIsNotNone(value.host)
        self.assertIsNotNone(value.uploader)


if __name__ == '__main__':
    unittest.main()
