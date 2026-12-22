import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from mana_engine.adapters.minimax.minimax_speculative import accepted_prefix, generate_tail


class AcceptanceTests(unittest.TestCase):
    def test_first_reject(self):
        self.assertEqual(accepted_prefix([5,6,7],[8,6,7,9],8,-1),([8],0))

    def test_middle_reject(self):
        self.assertEqual(accepted_prefix([5,6,7],[5,8,7,9],8,-1),([5,8],1))

    def test_full_accept_bonus(self):
        self.assertEqual(accepted_prefix([5,6,7],[5,6,7,9],8,-1),([5,6,7,9],3))

    def test_stop_inside_accepted_prefix(self):
        self.assertEqual(accepted_prefix([5,6,7],[5,6,7,9],8,6),([5,6],2))

    def test_target_stop(self):
        self.assertEqual(accepted_prefix([5,6,7],[5,-1,7,9],8,-1),([5,-1],1))

    def test_length_limit(self):
        self.assertEqual(accepted_prefix([5,6,7],[5,6,7,9],2,-1),([5,6],2))

    def test_no_draft_final_token(self):
        self.assertEqual(accepted_prefix([],[8],1,-1),([8],0))

    def test_wrong_shape(self):
        with self.assertRaises(ValueError):accepted_prefix([5],[5],1,-1)


class TailStateTests(unittest.TestCase):
    def test_rejected_kv_is_overwritten_and_only_committed_features_are_observed(self):
        from unittest.mock import Mock
        calls=[]
        class Predictions:
            def __init__(self,ids):self.ids=ids
            def argmax(self,axis):return self
            def tolist(self):return self.ids
        class Draft:
            def __init__(self):self.used=4;self.seen=[]
            def propose(self,anchor,position,count):
                self.assert_position(position)
                return [12,99,100][:count]
            def assert_position(self,position):
                if position!=self.used:raise AssertionError('stale draft context')
            def observe(self,features,position):
                self.assert_position(position);self.seen.extend(features);self.used+=len(features)
        draft=Draft()
        model=SimpleNamespace(used_context=4,draft=draft,last_features=None,
            torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None)),
            kernels=SimpleNamespace(verification_rows=lambda n:nullcontext()),
            tokenizer=SimpleNamespace(eos=15,decode=str),_invalidate_prefix=Mock())
        def forward(ids,all_logits):
            position=model.used_context
            calls.append((position,list(ids)))
            model.last_features=list(ids)
            model.used_context+=len(ids)
            # Target always increments the previous token. Draft first token
            # matches once, then mismatches; EOS appears as target correction.
            return Predictions([i+1 for i in ids])
        model._forward=forward
        stats=dict(draft_tokens=3,rounds=0,proposed_tokens=0,accepted_tokens=0,
                   draft_seconds=0.,verify_seconds=0.,observe_seconds=0.)
        generated=[11];deliveries=[]
        generate_tail(model,generated,8,stats,lambda ids,text:deliveries.append(list(ids)))
        self.assertEqual(generated,[11,12,13,14,15])
        self.assertEqual(draft.seen,[11,12,13,14])
        self.assertEqual(model.used_context,8)
        self.assertEqual(draft.used,8)
        self.assertEqual(calls[1][0],6)  # Rows of rejected 99/100 were rewound.
        self.assertEqual(deliveries,[[11,12,13],[11,12,13,14],[11,12,13,14,15]])
        self.assertEqual(stats['accepted_tokens'],1)


if __name__=='__main__':unittest.main()
