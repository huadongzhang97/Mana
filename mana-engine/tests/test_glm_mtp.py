import unittest
from tests.test_glm_flash import torch,tiny_fixture
from mana_engine.adapters.glm.glm_flash import GlmFlashModel, PREFIX
from mana_engine.adapters.glm.glm_mtp import GlmMtpDraft

class GlmMtpTests(unittest.TestCase):
    def test_draft_is_causal_and_does_not_modify_target(self):
        torch.set_num_threads(1)
        c,store=tiny_fixture()
        source=PREFIX+'.layers.3.';dest=PREFIX+'.layers.4.'
        for key,value in list(store.weights.items()):
            if key.startswith(source) and '.hc_' not in key:
                store.weights[dest+key[len(source):]]=value.clone()
        gen=torch.Generator().manual_seed(45)
        store.weights[dest+'eh_proj.weight']=torch.randn((8,16),generator=gen)*.1
        for name in ['enorm','hnorm','shared_head.norm']:
            store.weights[dest+name+'.weight']=torch.ones(8)
        target=GlmFlashModel(c,store,context=16)
        target.forward([1,4,6])
        state={l:{k:v.clone() for k,v in values.items()} for l,values in target.states.items()}
        draft=GlmMtpDraft(target)
        h=torch.randn((7,8),generator=gen)
        tokens=[3,4,5,1,7,8,2]
        all_rows=draft.forward(h,tokens)
        draft.reset()
        serial=torch.cat([draft.forward(h[i:i+1],[token]) for i,token in enumerate(tokens)])
        torch.testing.assert_close(all_rows,serial,atol=2e-6,rtol=2e-5)
        self.assertEqual(target.position,3)
        for l,values in state.items():
            for k,v in values.items():
                if k in ('recurrent','conv'):torch.testing.assert_close(v,target.states[l][k],atol=0,rtol=0)
        draft.reset()
        changed=draft.forward(h,tokens[:-1]+[9])
        torch.testing.assert_close(all_rows[:-1],changed[:-1],atol=0,rtol=0)
if __name__=='__main__':unittest.main()
