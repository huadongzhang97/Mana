import unittest
from tests.test_glm_flash import torch,tiny_fixture
from mana_engine.adapters.glm.glm_flash import GlmFlashModel
from mana_engine.adapters.glm.glm_verify import VerifyState, GlmMtpGeneration

class VerifyTests(unittest.TestCase):
    def test_midpoint_restore_at_every_pool_alignment(self):
        torch.set_num_threads(1)
        for length in (1,2,3,4,5):
            c,s=tiny_fixture()
            a,b=GlmFlashModel(c,s,context=32),GlmFlashModel(c,s,context=32)
            a.capture_hidden=b.capture_hidden=True
            ids=[1,7,4,2,5][:length]
            a.forward(ids);b.forward(ids)
            expected=b.forward([3]);h=b.last_hidden.clone();after=b.forward([8])
            state=VerifyState(a);state.begin()
            try:verified=a.forward([3,6],True)
            finally:state.end()
            torch.testing.assert_close(verified[0],expected,atol=2e-6,rtol=2e-5)
            state.restore(a.last_hidden[:1])
            self.assertEqual(a.position,length+1)
            torch.testing.assert_close(a.last_hidden,h,atol=2e-6,rtol=2e-5)
            torch.testing.assert_close(a.forward([8]),after,atol=2e-6,rtol=2e-5)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cuda_two_row_graph_replay_restores_midpoint(self):
        from tests.test_compiled_decoder import CompiledControlTests
        reference=CompiledControlTests().models(2)
        candidate=CompiledControlTests().models(2)
        candidate.decode_graphs=True;candidate.stateful_decode_graphs=True
        candidate.capture_hidden=reference.capture_hidden=True
        checkpoint=VerifyState(candidate)
        try:
            with torch.inference_mode():
                for prefix in ([1,7,4],[1,2,3,5]):
                    reference.reset();candidate.reset()
                    reference.forward(prefix);candidate.forward(prefix)
                    first=reference.forward([3]);reference.forward([8])
                    checkpoint.begin()
                    try:actual=candidate.forward([3,6],True)
                    finally:checkpoint.end()
                    torch.testing.assert_close(actual[0],first,atol=.002,rtol=.01)
                    checkpoint.restore(candidate.last_hidden[:1])
                    candidate.forward([8])
                    for layer,state in reference.states.items():
                        for name in ('conv','recurrent','keys','gates'):
                            if name in state:
                                torch.testing.assert_close(candidate.states[layer][name],state[name],atol=.003,rtol=.02)
        finally:candidate.close();reference.close()

    def test_generation_accept_reject_stop_and_consumed_history(self):
        torch.set_num_threads(1)
        c,s=tiny_fixture();ref=GlmFlashModel(c,s,context=32)
        logits=ref.forward([1,7,4]);gold=[]
        for _ in range(14):
            token=int(logits.argmax());gold.append(token);logits=ref.forward([token])
        class Draft:
            def __init__(self,wrong):self.step=0;self.wrong=wrong
            def forward(self,hidden,ids,logits=True):
                self.step+=len(ids)
                out=torch.zeros(1,13);out[0,(gold[self.step]+int(self.wrong))%13]=1
                return out
        for wrong in (False,True):
            for maximum,stop in ((9,None),(8,None),(9,2),(9,3)):
                model=GlmFlashModel(c,s,context=32);initial=model.forward([1,7,4])
                controller=GlmMtpGeneration(model,Draft(wrong));delivered=[]
                def emit(token):delivered.append(token);return stop is not None and len(delivered)==stop
                try:result=controller.generate(initial,maximum,on_token=emit)
                finally:controller.close()
                expected=gold[:stop or maximum]
                self.assertEqual(result['token_ids'],expected)
                self.assertEqual(delivered,expected)
                self.assertEqual(model.position,3+len(expected)-1)
                self.assertEqual(result['consumed_ids'],expected[:-1])
                self.assertIsNone(model.verify_state)
if __name__=='__main__':unittest.main()
