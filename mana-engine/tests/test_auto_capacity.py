import argparse
import unittest
from unittest.mock import Mock,patch
from mana_engine.core.memory import inference_capacity, parse_gib


class AutoCapacityTests(unittest.TestCase):
    def cuda(self, free=23, total=24):
        torch=Mock();torch.cuda.mem_get_info.return_value=(int(free*2**30),int(total*2**30))
        torch.cuda.current_device.return_value=0
        return torch

    def test_auto_uses_dedicated_free_and_windows_headroom(self):
        torch=self.cuda();receipt={}
        with patch('mana_engine.core.memory.os.name','nt'),patch('mana_engine.core.memory.available_memory',return_value=dict(physical=200*2**30,commit=180*2**30)),\
                patch('mana_engine.core.windows_gpu.query_budget',return_value=dict(available=True,budget_bytes=23*2**30,usage_bytes=2**30)),\
                patch('subprocess.run',return_value=Mock(stdout='20480\n')) as query,\
                patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':'GPU-example'}):
            ram,gpu=inference_capacity(torch,None,None,receipt=receipt)
        self.assertEqual((ram,gpu),(156*2**30,16*2**30))
        self.assertEqual(receipt['gpu_headroom_bytes'],4*2**30)
        self.assertTrue(receipt['gpu_auto'])
        torch.cuda.set_per_process_memory_fraction.assert_called_once_with(1.0)
        self.assertEqual(query.call_args.args[0][-1],'GPU-example')

    def test_wddm_budget_can_be_lower_than_card_free_memory(self):
        torch=self.cuda()
        with patch('mana_engine.core.memory.os.name','nt'),patch('mana_engine.core.memory.dedicated_free_memory',return_value=22*2**30),\
                patch('mana_engine.core.windows_gpu.query_budget',return_value=dict(available=True,budget_bytes=19*2**30,usage_bytes=2**30)):
            ram,gpu=inference_capacity(torch,64,None)
        self.assertEqual((ram,gpu),(64*2**30,14*2**30))

    def test_driver_fallback_remains_conservative_and_exhaustion_nonnegative(self):
        for free,expected in [(22,18),(2,0)]:
            with self.subTest(free=free),patch('mana_engine.core.memory.os.name','nt'),\
                    patch('mana_engine.core.memory.dedicated_free_memory',return_value=free*2**30),\
                    patch('mana_engine.core.windows_gpu.query_budget',return_value=dict(available=False,reason='unavailable')):
                plan={};_,gpu=inference_capacity(self.cuda(),64,None,receipt=plan)
                self.assertEqual(gpu,expected*2**30)
                self.assertEqual(plan['windows_budget']['reason'],'unavailable')

    def test_headroom_scales_with_small_cards(self):
        with patch('mana_engine.core.memory.os.name','nt'),\
                patch('mana_engine.core.memory.dedicated_free_memory',return_value=11*2**30),\
                patch('mana_engine.core.windows_gpu.query_budget',return_value=dict(available=False)):
            _,gpu=inference_capacity(self.cuda(11,12),32,None)
        self.assertEqual(gpu,9*2**30)

    def test_linux_keeps_previous_headroom_and_does_not_charge_gpu_commit(self):
        with patch('mana_engine.core.memory.os.name','posix'),\
                patch('mana_engine.core.memory.dedicated_free_memory',return_value=20*2**30),\
                patch('mana_engine.core.memory.available_memory',return_value=dict(physical=100*2**30,commit=180*2**30)):
            ram,gpu=inference_capacity(self.cuda(),None,None)
        self.assertEqual((ram,gpu),(92*2**30,int(19.5*2**30)))

    def test_explicit_capacity_preserves_existing_limit_contract(self):
        torch=self.cuda(20);plan={}
        with patch('mana_engine.core.windows_gpu.query_budget') as query:
            ram,gpu=inference_capacity(torch,64,12,receipt=plan)
        self.assertEqual((ram,gpu),(64*2**30,12*2**30))
        self.assertFalse(plan['gpu_auto']);query.assert_not_called()
        torch.cuda.set_per_process_memory_fraction.assert_called_once_with(.5)

    def test_cli_auto_is_available_for_both_adapters(self):
        from mana_engine.adapters.minimax.minimax_cli import add_commands as mini
        from mana_engine.adapters.deepseek.deepseek_cli import add_commands as deep
        p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command');mini(sub);deep(sub)
        for command in ('minimax-run','deepseek-run'):
            args=p.parse_args([command, '--model', 'fixture-weights','--ram-gib','auto','--vram-gib','auto','--pinned-ram-gib','auto'])
            self.assertIsNone(args.ram_gib);self.assertIsNone(args.vram_gib);self.assertIsNone(args.pinned_ram_gib)
        for value in ('nan','inf','-1'):
            with self.assertRaises(ValueError):parse_gib(value)


if __name__=='__main__':unittest.main()
