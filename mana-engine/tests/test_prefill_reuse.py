import unittest
from contextlib import contextmanager
from unittest.mock import patch
from mana_engine.core.weight_runtime import load_torch

t=load_torch()


class PrefillReuseTests(unittest.TestCase):
    def model(self,family,context=24,device='cpu'):
        if family==1:
            from tests.test_mimo_decode_graph import fixture
            return fixture(context=context,device=device,fused=device=='cuda')
        from tests.test_glm_flash import tiny_fixture
        from mana_engine.adapters.glm.glm_flash import GlmFlashModel
        c,s=tiny_fixture(t.bfloat16,hc_mult=4 if context>1024 else 2)
        c['max_position_embeddings']=max(c['max_position_embeddings'],context)
        if device=='cuda':
            from mana_engine.backends.shared.hf_quant import HFKernels
            s.weights={name:value.cuda() for name,value in s.weights.items()}
            s.device=t.device(device);s.kernels=HFKernels(t)
        return GlmFlashModel(c,s,context=context)

    def test_4k_window_matches_512_windows_and_preserves_next_token(self):
        self.exercise_large_window('cpu')

    def exercise_large_window(self,device):
        from mana_engine.core.prefill_budget import window_budget
        old=t.get_num_threads();t.set_num_threads(1)
        try:
            for family,step in ((1,False),(1,True),(2,True)):
                with self.subTest(family=family,bf16_accumulation=step):
                    a,b=self.model(family,4100,device),self.model(family,4100,device)
                    if step:a.config['expert_accumulation']=b.config['expert_accumulation']='bf16_step'
                    a.prefill_micro=b.prefill_micro=128
                    a.prefill_window=512;b.prefill_window=4096
                    budget=window_budget(b.config,family,4096,all_logits=True)
                    b.store.prefill_gpu_bytes=budget.gpu_bytes
                    b.store.prefill_host_bytes=budget.host_bytes
                    ids=[(i*3+1)%13 for i in range(4096)]
                    try:
                        with t.inference_mode():
                            expected=t.cat([a.forward(ids[i:i+512],all_logits=True) for i in range(0,4096,512)])
                            actual=b.forward(ids,all_logits=True)
                            t.testing.assert_close(actual,expected,atol=0,rtol=0)
                            self.assertEqual(a.position,b.position)
                            self.assertLess(b.prefill_reuse_stats['expert_leases'],a.prefill_reuse_stats['expert_leases'])
                            for token in (3,2):
                                t.testing.assert_close(b.forward([token]),a.forward([token]),atol=0,rtol=0)
                    finally:a.close();b.close()
        finally:t.set_num_threads(old)

    def test_window_does_not_bypass_glm_microblock_workspace(self):
        m=self.model(2)
        try:
            m.prefill_micro=4;m.prefill_window=16;m.max_chunk=2
            with self.assertRaisesRegex(ValueError,'chunk workspace'):
                m.forward([1,2,3,4,5,6,7,8])
            self.assertEqual(m.position,0)
            m.max_chunk=512;m.workspace_limit=1
            with self.assertRaisesRegex(ValueError,'operator workspace'):
                m.forward([1,2,3,4,5,6,7,8])
            self.assertEqual(m.position,0)
        finally:m.close()

    def test_microblock_math_state_and_prefix(self):
        old=t.get_num_threads();t.set_num_threads(1)
        try:
            for family,step_bf16 in ((1,False),(2,True),(1,True)):
                for length in (8,9,10):
                    a,b=self.model(family),self.model(family)
                    if step_bf16:
                        a.config["expert_accumulation"]=b.config["expert_accumulation"]="bf16_step"
                    try:
                        b.prefill_micro=2;b.prefill_window=16
                        ids=[(i*3+1)%13 for i in range(length)]
                        with t.inference_mode():
                            expected=t.cat([a.forward(ids[i:i+2],all_logits=True) for i in range(0,length,2)])
                            actual=b.forward(ids,all_logits=True)
                            t.testing.assert_close(actual,expected,atol=0,rtol=0)
                            self.assertEqual(a.position,b.position)
                            self.assertGreater(b.prefill_reuse_stats['microblock_uses'],
                                               b.prefill_reuse_stats['expert_leases'])
                            snapshot=b.save_prefix()
                            next_a=a.forward([3,2]);next_b=b.forward([3,2])
                            t.testing.assert_close(next_a,next_b,atol=0,rtol=0)
                            b.restore_prefix(snapshot)
                            t.testing.assert_close(b.forward([3,2]),next_b,atol=0,rtol=0)
                    finally:a.close();b.close()
        finally:t.set_num_threads(old)

    def test_failure_invalidates_recurrence_and_closes_expert(self):
        old=t.get_num_threads();t.set_num_threads(1)
        try:
            m=self.model(2);m.prefill_micro=2;m.prefill_window=8
            original=m.store.expert
            @contextmanager
            def broken(layer,expert):
                with original(layer,expert) as payload:
                    raise OSError('injected expert failure')
                    yield payload
            try:
                with patch.object(m.store,'expert',broken),self.assertRaisesRegex(OSError,'injected'):
                    m.forward([1,2,3,4,5,6])
                self.assertEqual(m.position,0)
                self.assertEqual(m.store.active,0)
                self.assertEqual(m.store.maximum_active,1)
            finally:m.close()
        finally:t.set_num_threads(old)


if __name__=='__main__':unittest.main()
