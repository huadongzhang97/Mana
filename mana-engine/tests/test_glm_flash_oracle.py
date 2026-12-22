"""Optional live comparison to pinned official Transformers math, CPU only.

Set MANA_ENGINE_GLM_OFFICIAL_SOURCE to the downloaded v5.16.1
modeling_glm5_next.py to regenerate/verify the checked-in oracle fixture.
Normal tests use the frozen logits without network or Transformers imports.
"""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import types
import unittest
import warnings

from tests.test_glm_flash import torch, tiny_fixture
from mana_engine.adapters.glm.glm_flash import GlmFlashModel, PREFIX


SOURCE_SHA256 = "2092bbb4efa2a8087b74f4a4da37635c503fe1df9ae73f1e6e8342af8b4b8e8b"
FIXTURE = Path(__file__).parent / "fixtures" / "glm5_next_official_logits.json"
IDS = [1, 7, 4, 2, 9, 11, 3, 5, 8]


def official_logits(source, config, store, ids):
    raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("official GLM reference source does not match pinned v5.16.1 SHA256")
    names = {
        "Glm5NextTextRMSNorm", "Glm5NextTextMLP", "Glm5NextTextExperts", "Glm5NextTextTopkRouter",
        "Glm5NextTextMoE", "Glm5NextTextUnweightedRMSNorm", "Glm5NextTextHyperConnection",
        "Glm5NextTextForgetGate", "Glm5NextTextRMSNormGated", "apply_mask_to_padding_states",
        "causal_conv1d_update", "causal_conv1d_fn", "l2norm", "recurrent_kimi_delta_attention",
        "chunk_kimi_delta_attention", "Glm5NextTextLinearAttention", "Glm5NextTextIndexer",
        "repeat_kv", "eager_attention_forward", "Glm5NextTextAttention", "Glm5NextTextDecoderLayer"}
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    body += [n for n in ast.parse(raw).body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    for n in body:
        for child in ast.walk(n):
            if isinstance(child, (ast.FunctionDef, ast.ClassDef)):
                child.decorator_list = []  # Force official eager CPU math, no optional kernel dispatch.
    namespace = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, math=math, warnings=warnings,
        ACT2FN={"silu": torch.nn.functional.silu, "sigmoid": torch.sigmoid},
        GradientCheckpointingLayer=torch.nn.Module,
        ALL_ATTENTION_FUNCTIONS=types.SimpleNamespace(get_interface=lambda kind, default: default))
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(source), "exec"), namespace)
    cfg, layers = types.SimpleNamespace(**config), []
    for layer in range(config["num_hidden_layers"]):
        ref = namespace["Glm5NextTextDecoderLayer"](cfg, layer).eval()
        data, prefix = {}, f"{PREFIX}.layers.{layer}."
        for name in ref.state_dict():
            disk_name = name.replace("self_attn.forget_gate.", "self_attn.")
            for site in ("attn", "ffn"):
                for part in ("fn", "base", "scale"):
                    disk_name = disk_name.replace(f"{site}_hc.{part}", f"hc_{site}_{part}")
            if disk_name == "self_attn.conv1d.weight":
                value = torch.cat([store.weights[prefix + f"self_attn.{r}_conv1d.weight"] for r in ("q", "k", "v")])
            elif disk_name == "mlp.experts.gate_up_proj":
                value = torch.stack([torch.cat([store.weights[prefix + f"mlp.experts.{e}.{r}_proj.weight"]
                    for r in ("gate", "up")]) for e in range(config["n_routed_experts"])])
            elif disk_name == "mlp.experts.down_proj":
                value = torch.stack([store.weights[prefix + f"mlp.experts.{e}.down_proj.weight"]
                    for e in range(config["n_routed_experts"])])
            else:
                value = store.weights[prefix + disk_name]
            data[name] = value.clone()
        ref.load_state_dict(data, assign=True)
        layers.append(ref)
    with torch.inference_mode():
        hidden = store.weights[PREFIX + ".embed_tokens.weight"][ids].unsqueeze(0).unsqueeze(2)
        hidden = hidden.expand(-1, -1, config["hc_mult"], -1).contiguous()
        for ref in layers:
            hidden, _ = ref(hidden, attention_mask=torch.ones(1, len(ids), dtype=torch.bool))
        hidden = hidden.mean(2)
        norm = namespace["Glm5NextTextRMSNorm"](config["hidden_size"], config["rms_norm_eps"])
        norm.load_state_dict({"weight": store.weights[PREFIX + ".norm.weight"]}, assign=True)
        return torch.nn.functional.linear(norm(hidden), store.weights["lm_head.weight"])[0].float()


def regenerate(source):
    torch.set_num_threads(1)
    result = dict(source="https://raw.githubusercontent.com/huggingface/transformers/v5.16.1/src/transformers/models/glm5_next/modeling_glm5_next.py",
        source_sha256=SOURCE_SHA256, weight_seed=753, ids=IDS, implementation="unmodified eager math; decorators removed", logits={})
    for name, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
        c, store = tiny_fixture(dtype)
        result["logits"][name] = official_logits(source, c, store, IDS).tolist()
    FIXTURE.parent.mkdir(exist_ok=True)
    FIXTURE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


class GlmOfficialOracleTests(unittest.TestCase):
    def test_frozen_official_logits(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(fixture["source_sha256"], SOURCE_SHA256)
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for name, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
                with self.subTest(dtype=name):
                    c, store = tiny_fixture(dtype)
                    actual = GlmFlashModel(c, store, context=16).forward(fixture["ids"], all_logits=True)
                    expected = torch.tensor(fixture["logits"][name])
                    torch.testing.assert_close(actual, expected, atol=3e-6 if name == "float32" else 0,
                        rtol=3e-5 if name == "float32" else 0)
                    self.assertTrue(torch.equal(actual.argmax(-1), expected.argmax(-1)))
        finally:
            torch.set_num_threads(old_threads)

    @unittest.skipUnless(os.environ.get("MANA_ENGINE_GLM_OFFICIAL_SOURCE"), "optional pinned official source not supplied")
    def test_live_official_source_matches_frozen_fixture(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for name, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
                c, store = tiny_fixture(dtype)
                actual = official_logits(os.environ["MANA_ENGINE_GLM_OFFICIAL_SOURCE"], c, store, IDS)
                torch.testing.assert_close(actual, torch.tensor(fixture["logits"][name]), atol=0, rtol=0)
        finally:
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--regenerate":
        regenerate(sys.argv[2])
    else:
        unittest.main()
