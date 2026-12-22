"""Actual CUDA schedule/state gate before admitting larger product windows."""
import unittest
from tests import test_prefill_reuse as reuse


@unittest.skipUnless(reuse.t.cuda.is_available(),'CUDA required')
class PrefillWindowCudaTests(unittest.TestCase):
    def test_4k_window_preserves_cuda_logits_and_recurrent_state(self):
        # Use the same complete adapters and original microblock shapes.
        reuse.PrefillReuseTests().exercise_large_window('cuda')


if __name__=='__main__':unittest.main()
