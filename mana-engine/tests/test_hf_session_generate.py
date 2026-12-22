"""Native generation must commit consumed inputs, never sampled-only output."""
import unittest
from types import SimpleNamespace

from mana_engine.backends.shared.hf_session import HFSession


class Logits:
    shape = (1, 32)

    def __init__(self, token):
        self.token = token

    def reshape(self, *args):
        return [self]

    def argmax(self):
        return self

    def item(self):
        return self.token


class Model:
    def __init__(self, native):
        self.native_decoder = native
        self.reset()

    def reset(self):
        self.position = 0

    def forward(self, ids):
        self.position += len(ids)
        return Logits(ids[-1]+1)

    def generate_native(self, logits, count, eos, emit):
        generated, consumed = [], []
        for i in range(count):
            token = logits.token
            generated.append(token)
            if emit(token) or token in eos or i+1 == count:
                break
            consumed.append(token)
            self.position += 1
            logits = Logits(token+1)
        return dict(token_ids=generated, consumed_ids=consumed, logits=logits)


class SessionGenerateTests(unittest.TestCase):
    def session(self, native=True):
        model = Model(native)
        session = HFSession(model, SimpleNamespace(retain=lambda: None))
        return session, session.forward([2, 3])

    def test_both_loops_commit_identical_history_and_eos_is_not_consumed(self):
        for native in (False, True):
            session, logits = self.session(native)
            delivered = []
            result = session.generate(logits, 10, {6}, delivered.append)
            self.assertEqual(delivered, [4, 5, 6])
            self.assertEqual(result['consumed_ids'], [4, 5])
            self.assertEqual(session.consumed, [2, 3, 4, 5])
            self.assertEqual(session.model.position, 4)
            self.assertEqual(session.last_logits.token, 6)

    def test_delivery_stop_preserves_only_consumed_prefix(self):
        session, logits = self.session()
        result = session.generate(logits, 10, on_token=lambda token: token == 5)
        self.assertEqual(result['token_ids'], [4, 5])
        self.assertEqual(session.consumed, [2, 3, 4])

    def test_callback_exception_resets_partial_native_state(self):
        session, logits = self.session()
        def fail(token):
            if token == 5:
                raise OSError('output closed')
        with self.assertRaisesRegex(OSError, 'output closed'):
            session.generate(logits, 10, on_token=fail)
        self.assertEqual(session.consumed, [])
        self.assertEqual(session.model.position, 0)
        self.assertIsNone(session.last_logits)

    def test_inconsistent_native_delivery_cannot_commit_reusable_history(self):
        session, logits = self.session()
        session.model.generate_native = lambda *args: dict(token_ids=[4], consumed_ids=[], logits=logits)
        with self.assertRaisesRegex(RuntimeError, 'inconsistent'):
            session.generate(logits, 1)
        self.assertEqual(session.consumed, [])
        self.assertEqual(session.model.position, 0)

    def test_empty_budget_and_invalid_arguments_leave_prefix_intact(self):
        session, logits = self.session()
        self.assertEqual(session.generate(logits, 0)['token_ids'], [])
        for budget in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                session.generate(logits, budget)
        self.assertEqual(session.consumed, [2, 3])
        self.assertEqual(session.model.position, 2)


if __name__ == '__main__':
    unittest.main()
