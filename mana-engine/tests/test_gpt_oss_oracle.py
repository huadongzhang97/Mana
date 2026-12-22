"""CPU comparison against pinned OpenAI forward math, independent of Mana Engine.

Normal tests read frozen official logits and need no network. Regenerate with
--regenerate PATH_TO_PINNED_SOURCE, or optionally verify live with the environment
variable MANA_ENGINE_GPT_OSS_OFFICIAL_SOURCE. Only the unused checkpoint import is
removed; future annotations allow the official source to run on Python 3.9.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import types
import unittest
from contextlib import contextmanager

from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel
from mana_engine.core.weight_runtime import load_torch

SOURCE_COMMIT = '243a1b02767da73bd2e3975be250afa801635866'
SOURCE_SHA256 = '319ba3c6e4d827eb3115fe4838942af448376b513c02cea4b6b471bf6c21a346'
SOURCE_URL = 'https://raw.githubusercontent.com/openai/gpt-oss/'+SOURCE_COMMIT+'/gpt_oss/torch/model.py'
FIXTURE = Path(__file__).parent/'fixtures/gpt_oss_official_logits.json'
IDS = [1, 7, 4, 2, 9, 11, 3, 5, 8]
SEED = 120419


class OracleStore:
    def __init__(self, torch):
        self.torch, self.device = torch, torch.device('cpu')
        self.config = dict(model_type='gpt_oss', quantization_config={'quant_method':'mxfp4'},
            hidden_size=32, intermediate_size=32, head_dim=16, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2, num_local_experts=4,
            num_experts_per_tok=2, vocab_size=31, sliding_window=3,
            layer_types=['sliding_attention','full_attention'], attention_bias=True,
            hidden_act='silu', swiglu_limit=7.0, rms_norm_eps=1e-5, rope_theta=150000.,
            max_position_embeddings=32,
            rope_scaling=dict(rope_type='yarn', factor=32., beta_fast=32., beta_slow=1.,
                             original_max_position_embeddings=4096, truncate=False))
        t = torch
        generator = t.Generator().manual_seed(SEED)
        def weight(shape, scale=.09):
            return (t.randn(shape, generator=generator)*scale).bfloat16()
        self.weights = {'model.embed_tokens.weight': weight((31,32),.3),
                        'lm_head.weight': weight((31,32),.2),
                        'model.norm.weight': (1+weight((32,),.1)).bfloat16()}
        self.experts = {}
        for layer in range(2):
            base = 'model.layers.%d.' % layer
            for name in ('input_layernorm.weight','post_attention_layernorm.weight'):
                self.weights[base+name] = (1+weight((32,),.1)).bfloat16()
            self.weights[base+'self_attn.sinks'] = weight((4,),.3)
            for name, shape in [('q_proj',(64,32)),('k_proj',(32,32)),
                                ('v_proj',(32,32)),('o_proj',(32,64))]:
                self.weights[base+'self_attn.'+name+'.weight'] = weight(shape)
                self.weights[base+'self_attn.'+name+'.bias'] = weight((shape[0],),.03)
            self.weights[base+'mlp.router.weight'] = weight((4,32),.2)
            self.weights[base+'mlp.router.bias'] = weight((4,),.1)
            for expert in range(4):
                self.experts[layer,expert] = dict(gate_up_proj_blocks=t.zeros((64,1,16),dtype=t.uint8),
                    gate_up_proj_decoded=weight((64,32)), gate_up_proj_bias=weight((64,),.03),
                    down_proj_blocks=t.zeros((32,1,16),dtype=t.uint8),
                    down_proj_decoded=weight((32,32)), down_proj_bias=weight((32,),.03))

    def tensor(self, name):
        return self.weights[name]

    def linear(self, x, prefix, weights=None):
        if weights is None:
            weight, bias = self.weights[prefix+'.weight'], self.weights.get(prefix+'.bias')
            return self.torch.nn.functional.linear(x, weight, bias)
        else:
            weight, bias = weights[prefix+'_decoded'], weights[prefix+'_bias']
        result = self.torch.nn.functional.linear(x, weight)
        return result+bias if bias is not None else result

    @contextmanager
    def expert(self, layer, expert):
        yield self.experts[layer,expert]


def official_logits(path, store, ids):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError('official GPT-OSS source does not match pinned SHA256')
    body = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
    body += [node for node in ast.parse(raw).body
             if not (isinstance(node, ast.ImportFrom) and node.module == 'gpt_oss.torch.weights')]
    module = types.ModuleType('_mana_engine_gpt_oss_official_oracle')
    sys.modules[module.__name__] = module
    try:
        exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])), str(path), 'exec'), module.__dict__)
        c, t = store.config, store.torch
        config = module.ModelConfig(num_hidden_layers=c['num_hidden_layers'],
            num_experts=c['num_local_experts'], experts_per_token=c['num_experts_per_tok'],
            vocab_size=c['vocab_size'], hidden_size=c['hidden_size'], intermediate_size=c['intermediate_size'],
            swiglu_limit=c['swiglu_limit'], head_dim=c['head_dim'], num_attention_heads=c['num_attention_heads'],
            num_key_value_heads=c['num_key_value_heads'], sliding_window=c['sliding_window'])
        model = module.Transformer(config, device=t.device('cpu')).eval()
        state = {'embedding.weight':store.tensor('model.embed_tokens.weight'),
                 'norm.scale':store.tensor('model.norm.weight').float(),
                 'unembedding.weight':store.tensor('lm_head.weight')}
        for layer in range(c['num_hidden_layers']):
            src, dst = 'model.layers.%d.'%layer, 'block.%d.'%layer
            state[dst+'attn.norm.scale'] = store.tensor(src+'input_layernorm.weight').float()
            state[dst+'mlp.norm.scale'] = store.tensor(src+'post_attention_layernorm.weight').float()
            state[dst+'attn.sinks'] = store.tensor(src+'self_attn.sinks')
            for part in ('weight','bias'):
                state[dst+'attn.qkv.'+part] = t.cat([store.tensor(src+'self_attn.'+p+'_proj.'+part)
                                                     for p in ('q','k','v')])
                state[dst+'attn.out.'+part] = store.tensor(src+'self_attn.o_proj.'+part)
                state[dst+'mlp.gate.'+part] = store.tensor(src+'mlp.router.'+part)
            for refname, ourname in (('mlp1','gate_up_proj'),('mlp2','down_proj')):
                for part, key in (('weight','decoded'),('bias','bias')):
                    state[dst+'mlp.'+refname+'_'+part] = t.stack([store.experts[layer,e][ourname+'_'+key]
                                                                              for e in range(c['num_local_experts'])])
        model.load_state_dict(state, strict=True)
        with t.inference_mode():
            return model(t.tensor(ids, dtype=t.long)).float()
    finally:
        del sys.modules[module.__name__]


def regenerate(source):
    t = load_torch()
    t.set_num_threads(1)
    store = OracleStore(t)
    logits = official_logits(source, store, IDS)
    result = dict(source=SOURCE_URL, source_commit=SOURCE_COMMIT, source_sha256=SOURCE_SHA256,
                  weight_seed=SEED, torch_version=t.__version__, dtype='bfloat16', ids=IDS,
                  configuration=store.config,
                  implementation='Unmodified OpenAI Torch forward math; unused checkpoint import removed; future annotations enabled.',
                  logits=logits.tolist())
    FIXTURE.parent.mkdir(exist_ok=True)
    FIXTURE.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')


class GptOssOfficialOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = load_torch()
        cls.previous_threads = cls.torch.get_num_threads()
        cls.torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def test_frozen_official_logits_prefill_and_incremental(self):
        t = self.torch
        fixture = json.loads(FIXTURE.read_text(encoding='utf-8'))
        self.assertEqual(fixture['source_sha256'], SOURCE_SHA256)
        store = OracleStore(t)
        self.assertEqual(fixture['configuration'], store.config)
        expected = t.tensor(fixture['logits'])
        model = GptOssModel(store.config,store,context=16)
        actual = model.forward(fixture['ids'],all_logits=True).float()
        model.reset()
        incremental = t.cat([model.forward([token]) for token in fixture['ids']]).float()
        for name, value in [('prefill',actual),('incremental',incremental)]:
            with self.subTest(execution=name):
                t.testing.assert_close(value,expected,atol=0,rtol=0)
                self.assertTrue(t.equal(value.argmax(-1),expected.argmax(-1)))

    @unittest.skipUnless(os.environ.get('MANA_ENGINE_GPT_OSS_OFFICIAL_SOURCE'), 'optional pinned official source not supplied')
    def test_live_official_source_matches_frozen_fixture(self):
        fixture = json.loads(FIXTURE.read_text(encoding='utf-8'))
        actual = official_logits(os.environ['MANA_ENGINE_GPT_OSS_OFFICIAL_SOURCE'],OracleStore(self.torch),fixture['ids'])
        self.torch.testing.assert_close(actual,self.torch.tensor(fixture['logits']),atol=0,rtol=0)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--regenerate':
        regenerate(sys.argv[2])
    else:
        unittest.main()
