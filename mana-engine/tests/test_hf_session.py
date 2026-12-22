"""Prefix reuse must match a cold causal run and never invent reusable KV."""
import unittest

from mana_engine.backends.shared.hf_session import HFSession


class Store:
    def __init__(self):
        self.calls = 0
        self.fail = False

    def retain(self):
        self.calls += 1
        if self.fail:
            raise OSError('retention failure')


class RecurrentModel:
    """History-dependent state that intentionally cannot rewind."""
    def __init__(self):
        self.position = 0
        self.history = []
        self.calls = []
        self.resets = 0
        self.fail = False
        self.state = 0

    def reset(self):
        self.history.clear()
        self.position = self.state = 0
        self.resets += 1

    def forward(self, ids):
        self.calls.append(list(ids))
        for token in ids:
            self.state = self.state*17+token
            self.history.append(token)
            self.position += 1
            if self.fail:
                raise OSError('partial forward failure')
        return [self.state, self.position]


class RewindableModel(RecurrentModel):
    def __init__(self):
        super().__init__()
        self.truncations = []
        self.fail_truncate = False

    def truncate(self, position):
        self.truncations.append(position)
        self.history[:] = self.history[:position]
        self.position = position
        self.state = 0
        for token in self.history:
            self.state = self.state*17+token
        if self.fail_truncate:
            raise OSError('partial truncate failure')


class CheckpointModel(RecurrentModel):
    def __init__(self):
        super().__init__()
        self.saves = self.restores = 0
        self.fail_save = self.fail_restore = False

    def save_prefix(self):
        self.saves += 1
        if self.fail_save:
            raise OSError('checkpoint save failure')
        return tuple(self.history), self.state

    def restore_prefix(self, snapshot):
        self.restores += 1
        self.history[:], self.state = snapshot
        self.position = len(self.history)
        if self.fail_restore:
            raise OSError('checkpoint restore failure')


def cold(ids):
    return RecurrentModel().forward(ids)


class HFSessionTests(unittest.TestCase):
    def setUp(self):
        self.model, self.store = RecurrentModel(), Store()
        self.session = HFSession(self.model, self.store)

    def test_append_reuses_only_existing_prefix_and_matches_cold(self):
        a, reused = self.session.prefill([1, 2, 3], chunk=2)
        self.assertEqual((a, reused), (cold([1, 2, 3]), 0))
        b, reused = self.session.prefill([1, 2, 3, 4, 5], chunk=2)
        self.assertEqual((b, reused), (cold([1, 2, 3, 4, 5]), 3))
        self.assertEqual(self.model.calls, [[1, 2], [3], [4, 5]])
        self.assertEqual(self.store.calls, 3)

    def test_exact_prefix_uses_cached_logits_without_running_model(self):
        expected, _ = self.session.prefill([1, 2, 3])
        expected[0] = -1
        a, reused = self.session.prefill([1, 2, 3])
        self.assertEqual((a, reused), (cold([1, 2, 3]), 3))
        a[0] = -2
        self.assertEqual(self.session.prefill([1, 2, 3])[0], cold([1, 2, 3]))
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(self.store.calls, 1)

    def test_recurrent_branch_recomputes_entire_prompt(self):
        self.session.prefill([1, 2, 3, 4])
        output, reused = self.session.prefill([1, 2, 9, 8])
        self.assertEqual((output, reused), (cold([1, 2, 9, 8]), 0))
        self.assertEqual(self.model.calls[-1], [1, 2, 9, 8])

    def test_recurrent_shorter_prompt_cannot_reuse_lost_state(self):
        self.session.prefill([1, 2, 3, 4])
        output, reused = self.session.prefill([1, 2])
        self.assertEqual((output, reused), (cold([1, 2]), 0))
        self.assertEqual(self.model.history, [1, 2])

    def test_rewindable_branch_reuses_common_prefix(self):
        model = RewindableModel()
        session = HFSession(model, self.store)
        session.prefill([1, 2, 3, 4])
        output, reused = session.prefill([1, 2, 9, 8])
        self.assertEqual((output, reused), (cold([1, 2, 9, 8]), 2))
        self.assertEqual(model.truncations, [2])
        self.assertEqual(model.calls[-1], [9, 8])

    def test_rewindable_short_prefix_replays_last_token_for_logits(self):
        model = RewindableModel()
        session = HFSession(model, self.store)
        session.prefill([1, 2, 3, 4])
        output, reused = session.prefill([1, 2])
        self.assertEqual((output, reused), (cold([1, 2]), 1))
        self.assertEqual(model.truncations, [1])
        self.assertEqual(model.calls[-1], [2])
        output, reused = session.prefill([1])
        self.assertEqual((output, reused), (cold([1]), 0))

    def test_rewindable_checkpoint_restores_original_logits_without_last_token_replay(self):
        model = RewindableModel()
        session = HFSession(model, self.store, checkpoint_prefix=True)
        original, _ = session.prefill([1, 2, 3], chunk=2)
        session.forward([4, 5])
        calls = list(model.calls)
        restored, reused = session.prefill([1, 2, 3], chunk=1)
        self.assertEqual((restored, reused), (original, 3))
        self.assertEqual(model.calls, calls)
        self.assertEqual(model.truncations, [3])
        self.assertEqual(model.history, [1, 2, 3])
        # A branch before the checkpoint must use the ordinary rewind path,
        # then replace the saved boundary and its logits.
        changed, reused = session.prefill([1, 2, 9])
        self.assertEqual((changed, reused), (cold([1, 2, 9]), 2))
        session.forward([7])
        self.assertEqual(session.prefill([1, 2, 9]), (changed, 3))

    def test_rewindable_checkpoint_restore_failure_discards_session(self):
        model = RewindableModel()
        session = HFSession(model, self.store, checkpoint_prefix=True)
        session.prefill([1, 2, 3])
        session.forward([4])
        model.fail_truncate = True
        with self.assertRaisesRegex(OSError, 'truncate'):
            session.prefill([1, 2, 3])
        self.assertEqual(session.consumed, [])
        self.assertEqual(session.checkpoint_position, 0)

    def test_sampled_but_unconsumed_output_is_not_counted_as_reused(self):
        self.session.prefill([1, 2])
        self.session.forward([3])
        # Token4 was sampled externally; it has not yet entered the KV cache.
        output, reused = self.session.prefill([1, 2, 3, 4, 5])
        self.assertEqual((output, reused), (cold([1, 2, 3, 4, 5]), 3))
        self.assertEqual(self.model.calls[-1], [4, 5])

    def test_partial_forward_failure_discards_all_live_state(self):
        self.session.prefill([1, 2])
        self.model.fail = True
        with self.assertRaisesRegex(OSError, 'partial forward'):
            self.session.forward([3, 4])
        self.assertEqual(self.session.consumed, [])
        self.assertEqual(self.model.position, 0)
        self.assertIsNone(self.session.last_logits)
        self.model.fail = False
        self.assertEqual(self.session.prefill([5, 6]), (cold([5, 6]), 0))

    def test_retain_failure_does_not_commit_consumed_tokens(self):
        self.session.prefill([1, 2])
        self.store.fail = True
        with self.assertRaisesRegex(OSError, 'retention'):
            self.session.forward([3])
        self.assertEqual(self.session.consumed, [])
        self.assertEqual(self.model.history, [])

    def test_truncate_failure_discards_partially_rewound_state(self):
        model = RewindableModel()
        session = HFSession(model, self.store)
        session.prefill([1, 2, 3, 4])
        model.fail_truncate = True
        with self.assertRaisesRegex(OSError, 'truncate'):
            session.prefill([1, 2, 8])
        self.assertEqual(session.consumed, [])
        self.assertEqual(model.history, [])

    def test_out_of_band_model_mutation_cannot_claim_prefix_reuse(self):
        self.session.prefill([1, 2])
        self.model.forward([3])
        with self.assertRaisesRegex(RuntimeError, 'outside HFSession'):
            self.session.prefill([1, 2, 3, 4])
        self.assertEqual(self.session.consumed, [])
        self.assertEqual(self.model.position, 0)

    def test_adapter_chunk_limit_and_invalid_inputs(self):
        self.model.max_chunk = 2
        self.assertEqual(self.session.prefill([1, 2, 3, 4, 5], chunk=10), (cold([1, 2, 3, 4, 5]), 0))
        self.assertEqual(self.model.calls, [[1, 2], [3, 4], [5]])
        for ids in ([], [[1]], [True], [1.0], [-1]):
            with self.assertRaises(ValueError):
                self.session.forward(ids)
        for chunk in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                self.session.prefill([1], chunk)

    def test_reset_clears_logits_but_preserves_store_cache(self):
        self.session.prefill([1, 2])
        self.session.reset()
        self.assertEqual(self.store.calls, 1)
        self.assertEqual(self.session.consumed, [])
        self.assertIsNone(self.session.last_logits)
        self.assertEqual(self.session.prefill([1, 2]), (cold([1, 2]), 0))

    def test_torch_logit_cache_does_not_retain_or_alias_full_prefill(self):
        try:
            from mana_engine.core.weight_runtime import load_torch
            torch = load_torch()
        except (ImportError, RuntimeError):
            self.skipTest('PyTorch is not installed')
        original = self.model.forward
        def forward(ids):
            original(ids)
            return torch.arange(len(ids)*7).reshape(len(ids), 7).float()
        self.model.forward = forward
        output = self.session.forward([1, 2, 3])
        expected = output[-1].clone()
        self.assertEqual(self.session.last_logits.shape, (7,))
        self.assertEqual(self.session.last_logits.untyped_storage().nbytes(), 7*4)
        output.zero_()
        cached, reused = self.session.prefill([1, 2, 3])
        self.assertTrue(torch.equal(cached, expected))
        self.assertEqual(reused, 3)

    def test_checkpoint_capture_is_opt_in_and_only_at_prefill_boundary(self):
        model = CheckpointModel()
        session = HFSession(model, self.store)
        session.prefill([1, 2, 3])
        self.assertEqual(model.saves, 0)
        session = HFSession(model, self.store, checkpoint_prefix=True)
        session.prefill([1, 2, 3])
        session.forward([4, 5, 6])
        self.assertEqual(model.saves, 1)
        self.assertEqual(session.checkpoint_position, 3)
        output, reused = session.prefill([1, 2, 3])
        self.assertEqual((output, reused), (cold([1, 2, 3]), 3))
        self.assertEqual((model.restores, model.saves), (1, 1))

    def test_checkpoint_branch_reuse_replaces_old_checkpoint(self):
        model = CheckpointModel()
        session = HFSession(model, self.store, checkpoint_prefix=True)
        session.prefill([1, 2, 3])
        session.forward([4, 5, 6, 7])
        output, reused = session.prefill([1, 2, 3, 8, 9])
        self.assertEqual((output, reused), (cold([1, 2, 3, 8, 9]), 3))
        self.assertEqual(model.calls[-1], [8, 9])
        self.assertEqual(session.checkpoint_position, 5)
        self.assertEqual(model.saves, 2)
        # Only the latest checkpoint exists; an earlier prefix needs recompute.
        output, reused = session.prefill([1, 2, 3])
        self.assertEqual((output, reused), (cold([1, 2, 3]), 0))

    def test_checkpoint_never_reuses_a_changed_saved_prefix(self):
        model = CheckpointModel()
        session = HFSession(model, self.store, checkpoint_prefix=True)
        session.prefill([1, 2, 3])
        session.forward([4, 5])
        output, reused = session.prefill([1, 8, 3, 4])
        self.assertEqual((output, reused), (cold([1, 8, 3, 4]), 0))
        self.assertEqual(model.restores, 0)

    def test_checkpoint_failure_invalidates_session_state(self):
        model = CheckpointModel()
        session = HFSession(model, self.store, checkpoint_prefix=True)
        model.fail_save = True
        with self.assertRaisesRegex(OSError, 'checkpoint save'):
            session.prefill([1, 2, 3])
        self.assertEqual(session.consumed, [])
        self.assertEqual(session.checkpoint_position, 0)
        model.fail_save = False
        session.prefill([1, 2, 3])
        session.forward([4, 5])
        model.fail_restore = True
        with self.assertRaisesRegex(OSError, 'checkpoint restore'):
            session.prefill([1, 2, 3])
        self.assertEqual(session.consumed, [])
        self.assertEqual(session.checkpoint_position, 0)
        self.assertEqual(model.position, 0)


if __name__ == '__main__':
    unittest.main()
