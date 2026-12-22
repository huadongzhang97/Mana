import argparse
import unittest
from unittest.mock import patch
from mana_engine.adapters.hf import hf_cli
from mana_engine.adapters.minimax import minimax_cli
from mana_engine.core.execution_defaults import resolve_hf, resolve_minimax


def parse(command, *flags):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    hf_cli.add_commands(sub)
    minimax_cli.add_commands(sub)
    args = p.parse_args([command, '--model', 'fixture-weights', *flags])
    return resolve_minimax(args) if command.startswith('minimax') else resolve_hf(args)


class ExecutionDefaultsTests(unittest.TestCase):
    def test_gpt_prefill_follows_compatible_execution(self):
        with patch.dict('os.environ',{'MANA_ENGINE_PREFILL_REUSE':'1'}):
            a=parse('gpt-oss-run')
            self.assertTrue(a.prefill_reuse)
            self.assertEqual(a.chunk,512)
            self.assertEqual(parse('gpt-oss-run','--chunk','128').chunk,128)
            for args in [('--no-prefill-reuse',),('--prefill-residency','existing'),('--reference-kernels',)]:
                self.assertFalse(parse('gpt-oss-run',*args).prefill_reuse)
        with patch.dict('os.environ',{'MANA_ENGINE_PREFILL_REUSE':'0'}):
            self.assertFalse(parse('gpt-oss-run').prefill_reuse)

    def test_plain_commands_select_complete_validated_stack(self):
        for family in ('minimax', 'mimo', 'glm'):
            with self.subTest(family=family):
                a = parse(family+'-run')
                self.assertEqual(a.decode_execution, 'native')
                self.assertEqual(a.native_cpu_handoff, 'persistent')
                self.assertTrue(a.native_expert_graph)
                self.assertTrue(a.native_deferred_faults)
                self.assertTrue(a.native_copy_engine)
                if family=='minimax':
                    self.assertTrue(a.native_gqa_broadcast)
                    self.assertTrue(a.native_attention)
                self.assertEqual(a.native_fault_group,8)
                self.assertEqual(a.prefill_window, 512)
                self.assertEqual(a.cpu_experts, 7 if family=='mimo' else 6)
                if family!='minimax':
                    self.assertEqual((a.expert_backend,a.expert_execution,a.cpu_execution),
                                     ('hybrid','optimized','team'))
                    self.assertEqual(a.compact_dense, family=='glm')
                if family=='glm':self.assertTrue(a.native_wide_graphs)

    def test_explicit_worker_and_disable_flags_are_respected(self):
        for family in ('minimax','mimo','glm'):
            a = parse(family+'-run','--native-cpu-handoff','worker','--prefill-window','0')
            self.assertEqual(a.decode_execution,'native')
            self.assertFalse(a.native_expert_graph)
            self.assertFalse(a.native_deferred_faults)
            self.assertFalse(a.native_copy_engine)
            self.assertEqual(a.native_fault_group,0)
            self.assertEqual(a.prefill_window,0)
            a = parse(family+'-run','--no-native-expert-graph','--no-native-deferred-faults',
                      '--cpu-experts','0')
            self.assertFalse(a.native_expert_graph)
            self.assertFalse(a.native_deferred_faults)
            self.assertEqual(a.cpu_experts,0)
        a = parse('glm-run','--no-native-wide-graphs','--no-compact-dense')
        self.assertFalse(a.native_wide_graphs)
        self.assertFalse(a.compact_dense)

    def test_reference_serial_draft_and_eager_remain_usable(self):
        for flags in (('--reference',),('--execution','serial'),('--draft-model','draft'),
                      ('--decode-execution','python')):
            a = parse('minimax-run',*flags)
            self.assertEqual(a.decode_execution,'python')
            self.assertEqual((a.cpu_experts,a.prefill_window),(0,0))
            self.assertFalse(a.native_attention)
            self.assertFalse(a.native_expert_graph)
        for family in ('mimo','glm'):
            for flags in (('--reference-kernels',),('--expert-backend','serial'),
                          ('--decode-execution','eager')):
                a = parse(family+'-run',*flags)
                self.assertEqual(a.decode_execution,'eager')
                self.assertEqual(a.native_cpu_handoff,'worker')
                self.assertFalse(a.native_expert_graph)
                self.assertEqual(a.prefill_window,0)

    def test_transfer_and_fault_overrides(self):
        for family in ('minimax','mimo','glm'):
            a=parse(family+'-run','--no-native-copy-engine')
            self.assertFalse(a.native_copy_engine)
        self.assertFalse(parse('minimax-run','--no-native-gqa-broadcast').native_gqa_broadcast)
        self.assertFalse(parse('minimax-run','--no-native-attention').native_attention)
        self.assertEqual(parse('glm-run','--native-fault-group','0').native_fault_group,0)
        self.assertEqual(parse('glm-run','--no-native-deferred-faults').native_fault_group,0)
        a=parse('glm-run','--no-native-deferred-faults','--native-fault-group','8')
        with patch.object(hf_cli,'HFIndex') as index,patch.object(hf_cli,'load_torch') as load:
            index.return_value.architecture='glm5_next'
            with self.assertRaisesRegex(ValueError,'fault group requires deferred'):
                hf_cli.run_command(a)
            load.assert_not_called()

    def test_window_adapts_to_nonstandard_chunks_and_small_context(self):
        self.assertEqual(parse('mimo-run','--chunk','100').prefill_window,500)
        self.assertEqual(parse('mimo-run','--chunk','1024').prefill_window,1024)
        self.assertEqual(parse('minimax-run','--context','128').prefill_window,128)
        self.assertEqual(parse('minimax-run','--chunk','1').prefill_window,0)

    def test_explicit_conflicts_are_not_silently_erased(self):
        a = parse('minimax-run','--reference','--native-expert-graph')
        self.assertTrue(a.native_expert_graph)  # constructor rejects the conflict
        a = parse('mimo-run','--decode-execution','eager','--native-expert-graph')
        self.assertTrue(a.native_expert_graph)
        with patch.object(hf_cli,'HFIndex') as index, patch.object(hf_cli,'load_torch') as load:
            index.return_value.architecture='mimo_v2'
            with self.assertRaisesRegex(ValueError,'expert graph requires'):
                hf_cli.run_command(a)
            load.assert_not_called()

    def test_compact_dense_gemv_remains_explicit_and_can_be_disabled(self):
        for family in ('gpt-oss', 'mimo', 'glm'):
            self.assertFalse(parse(family+'-run').compact_dense_gemv)
        a = parse('glm-run', '--compact-dense-gemv')
        self.assertTrue(a.compact_dense_gemv)
        self.assertTrue(a.compact_dense)
        self.assertFalse(parse('glm-run', '--compact-dense-gemv',
                               '--no-compact-dense-gemv').compact_dense_gemv)

    def test_compact_dense_gemv_rejects_unsupported_configuration_before_cuda(self):
        cases = [('gpt-oss', 'gpt_oss', ()), ('mimo', 'mimo_v2', ()),
                 ('glm', 'glm5_next', ('--no-compact-dense',)),
                 ('glm', 'glm5_next', ('--reference-kernels',))]
        for family, architecture, flags in cases:
            with self.subTest(family=family, flags=flags):
                a = parse(family+'-run', '--compact-dense-gemv', *flags)
                with patch.object(hf_cli, 'HFIndex') as index, patch.object(hf_cli, 'load_torch') as load:
                    index.return_value.architecture = architecture
                    with self.assertRaisesRegex(ValueError, 'compact dense GEMV requires'):
                        hf_cli.run_command(a)
                    load.assert_not_called()

    def test_gpt_native_defaults_and_explicit_budgets(self):
        a=parse('gpt-oss-run')
        self.assertEqual((a.decode_execution,a.expert_backend,a.native_cpu_handoff),
                         ('native','hybrid','persistent'))
        self.assertTrue(a.native_token_graph)
        for family,flag in (('minimax','--vram-gib'),('mimo','--gpu-gib'),('glm','--gpu-gib')):
            a=parse(family+'-run','--ram-gib','32',flag,'8')
            self.assertEqual(a.ram_gib,32)
            self.assertEqual(getattr(a,'vram_gib',getattr(a,'gpu_gib',None)),8)


if __name__=='__main__':unittest.main()
