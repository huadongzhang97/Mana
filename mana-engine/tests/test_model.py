import json
import struct
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer, models, pre_tokenizers

from mana_engine.reference.model import MixtralModel
from mana_engine.core.planner import Strategies
from mana_engine.reference.prepare import aligned
from mana_engine.reference.runtime import Runtime

ROOT = Path(__file__).resolve().parents[1]


def fixture(root):
    rng = np.random.RandomState(9)
    h, f, layers, experts, vocab = 8, 16, 2, 4, 16
    cfg = {"model_type": "mixtral", "hidden_act": "silu", "hidden_size": h,
           "intermediate_size": f, "num_hidden_layers": layers, "num_local_experts": experts,
           "num_experts_per_tok": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
           "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000,
           "vocab_size": vocab, "bos_token_id": 0, "eos_token_id": 15}
    (root / "config.json").write_text(json.dumps(cfg))
    tensors = {}
    def weight(name, shape):
        tensors[name] = rng.normal(0, .15, shape).astype(np.float32)
    weight("model.embed_tokens.weight", (vocab, h))
    weight("lm_head.weight", (vocab, h))
    tensors["model.norm.weight"] = np.ones(h, dtype=np.float32)
    for layer in range(layers):
        p = "model.layers.%d." % layer
        for name in ("input_layernorm", "post_attention_layernorm"):
            tensors[p+name+".weight"] = np.ones(h, dtype=np.float32)
        for name, shape in [("q_proj", (h, h)), ("k_proj", (h//2, h)),
                            ("v_proj", (h//2, h)), ("o_proj", (h, h))]:
            weight(p+"self_attn."+name+".weight", shape)
        weight(p+"block_sparse_moe.gate.weight", (experts, h))
        for expert in range(experts):
            for name, shape in [("w1", (f, h)), ("w3", (f, h)), ("w2", (h, f))]:
                weight(p+"block_sparse_moe.experts.%d.%s.weight" % (expert, name), shape)
    header, payload, offset = {}, [], 0
    for name, value in tensors.items():
        data = value.tobytes()
        header[name] = {"dtype": "F32", "shape": list(value.shape), "data_offsets": [offset, offset+len(data)]}
        payload.append(data)
        offset += len(data)
    raw = json.dumps(header).encode()
    raw += b" "*((-len(raw)) % 8)
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(raw))+raw+b"".join(payload))
    entries = {}
    with (root / "experts.bin").open("wb") as out:
        for layer in range(layers):
            for expert in range(experts):
                p = "model.layers.%d.block_sparse_moe.experts.%d." % (layer, expert)
                data = b"".join(tensors[p+n+".weight"].tobytes() for n in ("w1", "w3", "w2"))
                entries["%d:%d" % (layer, expert)] = {"offset": out.tell(), "bytes": len(data), "read_bytes": aligned(len(data))}
                out.write(data+b"\0"*(aligned(len(data))-len(data)))
    manifest = {"format": "mana_engine-f32-v1", "hidden": h, "ffn": f, "layers": layers,
                "experts": experts, "entries": entries, "source_repo": "test-fixture", "source_revision": "seed9"}
    (root / "experts.json").write_text(json.dumps(manifest))
    vocabulary = {"[UNK]": 0, **{"t%d" % i: i for i in range(1, vocab)}}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(root / "tokenizer.json"))


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def create(self, name, ram=64*1024):
        return MixtralModel(self.root, Strategies.named(name), ram, 0, maximum=8, context=64)

    def test_all_six_strategies_preserve_greedy_outputs_and_budgets(self):
        with threadpool_limits(limits=1):
            outputs = []
            for name in ("baseline", "cache", "prefetch", "dispatch", "batching", "all"):
                model = self.create(name)
                try:
                    result = model.generate("t1 t2 t3 t4", 12, stop_eos=False)
                    outputs.append(result["output_ids"])
                    self.assertLessEqual(result["managed_ram_peak_bound_bytes"], 64*1024)
                    self.assertGreater(result["expert_read_calls"], 0)
                    self.assertEqual(result["weight_descriptor"]["architecture"], "mixtral")
                    budget = result["managed_budget"]
                    self.assertLessEqual(budget["peak"]["ram"], budget["limits"]["ram"])
                    self.assertGreater(budget["categories"]["ram"]["dense_weights"], 0)
                finally:
                    model.close()
                self.assertEqual(model.memory.snapshot()["current"], dict(ram=0, gpu=0))
            self.assertTrue(all(o == outputs[0] for o in outputs))

    def test_speculative_rejection_rolls_back_committed_kv(self):
        with threadpool_limits(limits=1):
            reference = self.create("baseline")
            try:
                expected = reference.generate("t1 t2", 15, stop_eos=False)["output_ids"]
            finally:
                reference.close()
            class ControlledDraft:
                def __init__(self, tokens):
                    self.prompt_length = len(tokens)-1
                    self.calls = 0
                def observe(self, tokens):
                    pass
                def propose(self, history, count):
                    start = len(history)-self.prompt_length
                    values = expected[start:start+count]
                    self.calls += 1
                    if self.calls % 2 == 0 and values:
                        values[-1] = (values[-1]+1) % 16
                    return values
            model = self.create("all")
            model.runtime.planner.width = lambda maximum, remaining: min(3, maximum, remaining)
            try:
                with patch("mana_engine.reference.model.NgramDraft", ControlledDraft):
                    result = model.generate("t1 t2", 15, stop_eos=False)
                self.assertEqual(result["output_ids"], expected)
                self.assertTrue(any(w["accepted"] < w["width"] for w in result["windows"]))
                self.assertTrue(any(w["accepted"] == w["width"] and w["width"] > 1 for w in result["windows"]))
            finally:
                model.close()

    def test_low_budget_and_context_fail_before_inference(self):
        with self.assertRaises(ValueError):
            self.create("all", ram=1024)
        model = self.create("all")
        try:
            with self.assertRaises(ValueError):
                model.generate("t1 "*60, 10)
        finally:
            model.close()

    def test_evicted_read_buffers_release_without_garbage_collection(self):
        runtime = Runtime(self.root, Strategies(), 4096, 0, maximum=8,
                          cpu_workers=1, io_workers=1)
        try:
            first = runtime.source((0, 0))
            array = first.future.result()
            reference = weakref.ref(array)
            del array
            runtime.release_source(first)
            second = runtime.source((1, 0))
            second.future.result()
            runtime.release_source(second)
            self.assertIsNone(reference(), "evicted buffer retained by Future/callback/idle I/O worker")
        finally:
            runtime.close()


if __name__ == "__main__":
    unittest.main()
