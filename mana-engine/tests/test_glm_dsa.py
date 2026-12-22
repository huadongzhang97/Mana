"""Sparse union reuse must preserve causal attention and exact pool state."""
import unittest
from tests.test_glm_flash import torch, tiny_fixture
from mana_engine.adapters.glm.glm_flash import GlmFlashModel

class GlmDsaBatchTests(unittest.TestCase):
    def test_reuse_matches_sparse_reference_across_pool_boundaries(self):
        torch.set_num_threads(1)
        for dtype, atol, rtol in [(torch.float32, 2e-6, 2e-5), (torch.bfloat16, .03, .03)]:
            for expansion in [0, 1024 * 1024]:
                c, store = tiny_fixture(dtype)
                ref = GlmFlashModel(c, store, context=32, expanded_kv_limit=expansion)
                ref.dsa_prefill_batch = False
                new = GlmFlashModel(c, store, context=32, expanded_kv_limit=expansion)
                for ids in [[1,7,4], [2,9,11,3,5,8], [1,4,5,7,2], [3]]:
                    a, b = ref.forward(ids, True), new.forward(ids, True)
                    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
                    for layer in ref.states:
                        if 'pooled' in ref.states[layer]:
                            for field in ['keys','gates']:
                                torch.testing.assert_close(ref.states[layer][field],new.states[layer][field],atol=atol,rtol=rtol)
                self.assertEqual(ref.position,new.position)

if __name__ == '__main__': unittest.main()
