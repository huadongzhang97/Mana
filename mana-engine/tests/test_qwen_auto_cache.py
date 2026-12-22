import argparse
import unittest

from mana_engine.adapters.qwen.qwen_cli import live_arguments


class AutoCacheTests(unittest.TestCase):
    def test_cli_auto_and_explicit_budgets(self):
        parser=argparse.ArgumentParser();live_arguments(parser)
        args=parser.parse_args([])
        self.assertIsNone(args.gpu_cache_gib);self.assertIsNone(args.ram_cache_gib)
        self.assertIsNone(args.cpu_experts);self.assertFalse(args.adaptive_ram)
        args=parser.parse_args(['--gpu-cache-gib','auto','--ram-cache-gib','8'])
        self.assertIsNone(args.gpu_cache_gib);self.assertEqual(args.ram_cache_gib, 8)

    def test_cli_preserves_schedule_and_activation_ceiling(self):
        parser = argparse.ArgumentParser()
        live_arguments(parser)
        self.assertIsNone(parser.parse_args([]).prefill_schedule)
        for schedule in ("none", "auto", "joint", "warm", "reuse"):
            args = parser.parse_args(["--prefill-schedule", schedule, "--activation-gib", "2"])
            self.assertEqual(args.prefill_schedule, schedule)
            self.assertEqual(args.activation_gib, 2)
