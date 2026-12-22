"""CPU-only request lifecycle checks using chunk-sensitive simulated KV rows."""
import argparse
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mana_engine.adapters.minimax.minimax import MiniMaxModel


class Logits:
    def __init__(self,token):self.token=token
    def argmax(self,axis):return self
    def item(self):return self.token


def model_fixture(chunk=4):
    """Exercise real generate/forward plumbing without CUDA or model weights.

    KV state intentionally depends on chunk width as well as preceding tokens.
    Reusing partial chunks or decode-computed rows changes the output, so these
    checks detect mistakes that token-count-only assertions would miss.
    """
    model=MiniMaxModel.__new__(MiniMaxModel)
    model.chunk=chunk;model.context=256;model.used_context=0
    model.capacity_plan={}
    model._prefix_tokens=();model._prefix_configuration=None
    model.execution='optimized';model.reference=False
    model.kv=[None]*model.context;model.calls=[];model.fail=False
    model.decode=SimpleNamespace(mode='baseline')
    model.torch=SimpleNamespace(inference_mode=nullcontext,cuda=SimpleNamespace(
        max_memory_allocated=lambda:0,max_memory_reserved=lambda:0))
    model.tokenizer=SimpleNamespace(encode=lambda prompt,raw,messages,tools=None:(list(prompt),''),
                                    decode=lambda ids:str(ids),eos=-1)
    arena=SimpleNamespace(policy='retained',slots=2,stride=8,virtual=None,
                          cache=SimpleNamespace(used=0))
    model.store=SimpleNamespace(host=arena,gpu=arena,uploader=None,
                               stats=lambda:dict(expert_read_bytes=0,upload_bytes=0),
                               reader=SimpleNamespace(direct=True),
                               budget=SimpleNamespace(snapshot=lambda:{}))
    model.index=SimpleNamespace(summary=lambda:{},files=[])
    model.load_seconds=0

    def forward(ids):
        position=model.used_context
        model.calls.append((position,tuple(ids)))
        state=model.kv[position-1][1] if position else 7
        for offset,token in enumerate(ids):
            state=(state*131+token*17+len(ids))%104729
            model.kv[position+offset]=(token,state)
        if model.fail:raise RuntimeError('injected failure after KV write')
        model.used_context+=len(ids)
        return Logits(state%503+1)
    model._forward=forward
    return model


class MiniMaxPrefixTests(unittest.TestCase):
    def setUp(self):
        patcher=patch('mana_engine.adapters.minimax.minimax.process_memory',return_value={})
        patcher.start();self.addCleanup(patcher.stop)

    def run_request(self,model,prompt,**kwargs):
        return model.generate(prompt,tokens=3,raw=True,reuse_prefix=True,**kwargs)

    def assert_cold_parity(self,model,prompt,result):
        cold=model_fixture(model.chunk)
        expected=self.run_request(cold,prompt)
        self.assertEqual(result['generated_ids'],expected['generated_ids'])
        self.assertEqual(model.kv[:model.used_context],cold.kv[:cold.used_context])

    def test_repeat_replays_final_partial_chunk_and_matches_cold(self):
        model=model_fixture();prompt=list(range(10))
        first=self.run_request(model,prompt);model.calls.clear()
        second=self.run_request(model,prompt)
        self.assertEqual(second['generated_ids'],first['generated_ids'])
        self.assertEqual(second['prefix_cache']['reused_tokens'],8)
        self.assertEqual(second['prefix_cache']['prefilled_tokens'],2)
        self.assertEqual(model.calls[0],(8,(8,9)))
        self.assert_cold_parity(model,prompt,second)

    def test_exact_chunk_repeat_replays_entire_final_chunk(self):
        model=model_fixture();prompt=list(range(8))
        self.run_request(model,prompt);model.calls.clear()
        result=self.run_request(model,prompt)
        self.assertEqual(result['prefix_cache']['reused_tokens'],4)
        self.assertEqual(model.calls[0],(4,(4,5,6,7)))
        self.assert_cold_parity(model,prompt,result)

    def test_extension_does_not_reuse_partial_prefill_or_decode_rows(self):
        model=model_fixture();prompt=list(range(6))
        first=self.run_request(model,prompt)
        extended=prompt+first['generated_ids'][:2]+[101]
        model.calls.clear();result=self.run_request(model,extended)
        self.assertEqual(result['prefix_cache']['reused_tokens'],4)
        self.assertEqual(model.calls[0],(4,tuple(extended[4:8])))
        self.assert_cold_parity(model,extended,result)

    def test_aligned_prompt_can_be_fully_reused_by_extension(self):
        model=model_fixture();prompt=list(range(8))
        self.run_request(model,prompt);extended=prompt+[71,72,73]
        result=self.run_request(model,extended)
        self.assertEqual(result['prefix_cache']['reused_tokens'],8)
        self.assert_cold_parity(model,extended,result)

    def test_divergence_discards_stale_suffix_and_caches_new_branch(self):
        model=model_fixture();original=list(range(12))
        self.run_request(model,original)
        branch=original[:6]+[90,91,92,93,94]
        result=self.run_request(model,branch)
        self.assertEqual(result['prefix_cache']['reused_tokens'],4)
        self.assert_cold_parity(model,branch,result)
        result=self.run_request(model,original)
        self.assertEqual(result['prefix_cache']['reused_tokens'],4)
        self.assert_cold_parity(model,original,result)

    def test_shorter_prompt_replays_final_chunk(self):
        model=model_fixture();self.run_request(model,list(range(16)))
        short=list(range(8));result=self.run_request(model,short)
        self.assertEqual(result['prefix_cache']['reused_tokens'],4)
        self.assert_cold_parity(model,short,result)

    def test_first_token_mismatch_and_short_prompt_have_no_hit(self):
        for prompt in ([99]+list(range(1,10)),[0,1,2]):
            with self.subTest(prompt=prompt):
                model=model_fixture();self.run_request(model,list(range(12)))
                result=self.run_request(model,prompt)
                self.assertEqual(result['prefix_cache']['reused_tokens'],0)
                self.assert_cold_parity(model,prompt,result)

    def test_default_and_explicit_disable_do_not_retain_prefix(self):
        model=model_fixture();prompt=list(range(10))
        self.run_request(model,prompt)
        result=model.generate(prompt,tokens=3,raw=True)
        self.assertEqual(result['prefix_cache']['reason'],'disabled')
        self.assertEqual(model._prefix_tokens,())
        result=self.run_request(model,prompt)
        self.assertEqual(result['prefix_cache']['reused_tokens'],0)

    def test_reset_and_manual_forward_invalidate_prefix(self):
        for action in ('reset','forward'):
            with self.subTest(action=action):
                model=model_fixture();prompt=list(range(10))
                self.run_request(model,prompt)
                if action=='reset':model.reset()
                else:model.forward([94])
                self.assertEqual(model._prefix_tokens,())
                result=self.run_request(model,prompt)
                self.assertEqual(result['prefix_cache']['reused_tokens'],0)
                self.assert_cold_parity(model,prompt,result)

    def test_configuration_and_kv_ownership_changes_force_cold_prefill(self):
        for field,value in [('chunk',2),('execution','serial'),('reference',True),
                            ('kv',[None]*256)]:
            with self.subTest(field=field):
                model=model_fixture();prompt=list(range(10))
                self.run_request(model,prompt);setattr(model,field,value)
                result=self.run_request(model,prompt)
                self.assertEqual(result['prefix_cache']['reason'],'configuration-changed')
                self.assertEqual(result['prefix_cache']['reused_tokens'],0)
                self.assert_cold_parity(model,prompt,result)

    def test_forward_failure_and_callback_failure_invalidate_prefix(self):
        for failure in ('forward','callback'):
            with self.subTest(failure=failure):
                model=model_fixture();prompt=list(range(10))
                self.run_request(model,prompt)
                def callback(*args):raise RuntimeError('injected callback failure')
                model.fail=failure=='forward'
                with self.assertRaises(RuntimeError):
                    self.run_request(model,prompt,on_token=callback if failure=='callback' else None)
                self.assertEqual(model._prefix_tokens,())
                model.fail=False
                result=self.run_request(model,prompt)
                self.assertEqual(result['prefix_cache']['reused_tokens'],0)
                self.assert_cold_parity(model,prompt,result)

    def test_validation_failure_invalidates_previous_prefix(self):
        model=model_fixture();self.run_request(model,list(range(10)))
        with self.assertRaises(ValueError):self.run_request(model,[])
        self.assertEqual(model._prefix_tokens,())

    def test_manually_rewound_context_cannot_reuse_beyond_valid_rows(self):
        model=model_fixture();prompt=list(range(12))
        self.run_request(model,prompt);model.used_context=4
        result=self.run_request(model,prompt)
        self.assertEqual(result['prefix_cache']['reused_tokens'],4)
        self.assert_cold_parity(model,prompt,result)

    def test_cli_prefix_cache_is_explicit_and_default_off(self):
        from mana_engine.adapters.minimax.minimax_cli import add_commands
        parser=argparse.ArgumentParser();add_commands(parser.add_subparsers(dest='command'))
        self.assertEqual(parser.parse_args(['minimax-chat', '--model', 'fixture-weights']).prefix_cache,'off')
        self.assertEqual(parser.parse_args(['minimax-chat', '--model', 'fixture-weights','--prefix-cache','on']).prefix_cache,'on')


if __name__=='__main__':unittest.main()
