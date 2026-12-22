import unittest
from unittest.mock import Mock,patch

from mana_engine.serving.qwen_workspace import load_model


class WorkspaceBudgetTests(unittest.TestCase):
    def model(self):
        return Mock(plan={'gpu_reserve_bytes':2**30},capacity_plan={})

    def test_long_mtp_load_accounts_for_target_draft_and_other_allocations(self):
        first,second=self.model(),self.model()
        factory=Mock(side_effect=[first,second])
        with patch('mana_engine.serving.qwen_workspace.free_device_bytes',side_effect=[20*2**30,10*2**30,4*2**30]):
            result=load_model(factory,'model',context=114688,mtp_model='draft',gpu_mode='single',gpu_gib=18)
        self.assertIs(result,second)
        self.assertEqual([call.kwargs['gpu_gib'] for call in factory.call_args_list],[1,9])
        self.assertTrue(all(call.kwargs['context']==114688 and call.kwargs['chunk']==256
                            for call in factory.call_args_list))
        first.close.assert_called_once()
        second.close.assert_not_called()

    def test_short_window_uses_the_original_options(self):
        factory=Mock()
        options=dict(context=4096,mtp_model='draft',gpu_mode='single',gpu_gib=18)
        with patch('mana_engine.serving.qwen_workspace.free_device_bytes') as query:
            load_model(factory,'model',**options)
        factory.assert_called_once_with('model',**options)
        query.assert_not_called()
