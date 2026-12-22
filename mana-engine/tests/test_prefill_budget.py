import unittest
from types import SimpleNamespace
from mana_engine.core.prefill_budget import window_budget, validate_window_budget


class PrefillBudgetTests(unittest.TestCase):
    def test_large_window_needs_both_reservations_before_state_mutation(self):
        config=dict(hidden_size=3072,num_experts_per_tok=8,vocab_size=200064)
        model=SimpleNamespace(config=config,position=128,store=SimpleNamespace())
        budget=window_budget(config,1,4096)
        self.assertGreater(budget.gpu_bytes,256*2**20)
        self.assertLess(budget.gpu_bytes,512*2**20)
        self.assertGreater(budget.host_bytes,0)
        for gpu,host in ((0,0),(budget.gpu_bytes,0),(budget.gpu_bytes-1,budget.host_bytes)):
            model.store.prefill_gpu_bytes,model.store.prefill_host_bytes=gpu,host
            with self.assertRaisesRegex(ValueError,'reserved'):
                validate_window_budget(model,1,4096)
            self.assertEqual(model.position,128)
        model.store.prefill_gpu_bytes=budget.gpu_bytes
        validate_window_budget(model,1,4096)

    def test_hc_streams_and_all_logits_are_not_hidden_in_operator_budget(self):
        c=dict(hidden_size=4096,num_experts_per_tok=8,vocab_size=150000,hc_mult=4)
        simple=window_budget(c,1,4096)
        recurrent=window_budget(c,2,4096)
        all_logits=window_budget(c,2,4096,True)
        self.assertGreater(recurrent.gpu_bytes,2*simple.gpu_bytes)
        self.assertGreater(all_logits.gpu_bytes-recurrent.gpu_bytes,4*2**30)
        model=SimpleNamespace(config=c,store=SimpleNamespace(prefill_gpu_bytes=recurrent.gpu_bytes,
                              prefill_host_bytes=recurrent.host_bytes))
        with self.assertRaisesRegex(ValueError,'reserved'):
            validate_window_budget(model,2,4096,True)

    def test_small_windows_keep_existing_budget_and_invalid_sizes_fail(self):
        for tokens in (0,512,1024):
            self.assertEqual(window_budget({},1,tokens).gpu_bytes,0)
            self.assertEqual(window_budget({},1,tokens).host_bytes,0)
        for tokens in (-1,4097,True,2048.0):
            with self.assertRaises(ValueError):window_budget({},1,tokens)
        with self.assertRaises(ValueError):window_budget({},0,4096)


if __name__=='__main__':unittest.main()
