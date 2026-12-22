"""Opt-in GPT-OSS/EAGLE-3 draft checkpoint loader (greedy, single sequence).

Equations/checkpoint conventions reference the Apache-2.0 implementations:
https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/llama_eagle3.py
https://github.com/SafeAILab/EAGLE/blob/main/eagle/model/cnets.py
No upstream Python checkpoint code or pickle is executed.
"""
import json
from pathlib import Path


class EagleDraft:
    def __init__(self, directory, torch, target_embedding, context=4096):
        from safetensors import safe_open
        self.t = torch
        self.config = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))
        c = self.config
        if (c["num_hidden_layers"] != 1 or c.get("rope_scaling") is not None
                or c.get("attention_bias", False)):
            raise ValueError("Unsupported EAGLE checkpoint geometry")
        self.layers = c["eagle_config"]["eagle_aux_hidden_state_layer_ids"]
        self.device, self.dtype = target_embedding.device, target_embedding.dtype
        self.w = {}
        with safe_open(str(Path(directory) / "model.safetensors"), framework="pt", device="cpu") as f:
            # Embeddings are frozen during draft training, but verify the whole
            # tensor before sharing the target allocation.
            self.shared_embedding = torch.equal(f.get_tensor("embed_tokens.weight"), target_embedding.cpu())
            for key in f.keys():
                if key == "t2d":
                    continue
                if key == "embed_tokens.weight" and self.shared_embedding:
                    self.w[key] = target_embedding
                else:
                    self.w[key] = f.get_tensor(key).to(self.device)
        self.d2t = self.w["d2t"].long() + torch.arange(c["draft_vocab_size"], device=self.device)
        if self.d2t.min().item() < 0 or self.d2t.max().item() >= c["vocab_size"]:
            raise ValueError("Invalid draft-to-target vocabulary map")
        h, q, k, d = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        expected = {"fc.weight": (h, 3*h), "lm_head.weight": (c["draft_vocab_size"], h),
                    "midlayer.self_attn.q_proj.weight": (q*d, 2*h),
                    "midlayer.self_attn.k_proj.weight": (k*d, 2*h)}
        for key, shape in expected.items():
            if tuple(self.w[key].shape) != shape:
                raise ValueError("Invalid EAGLE tensor " + key)
        self.kv = torch.empty((2, context, k, d), device=self.device, dtype=self.dtype)
        inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, d, 2, device=self.device).float()/d))
        angles = torch.arange(context, device=self.device).float()[:, None]*inv[None]
        self.cos, self.sin = angles.cos().to(self.dtype), angles.sin().to(self.dtype)
        self.position = 0
        self.owned_bytes = sum(v.numel()*v.element_size() for key, v in self.w.items()
                               if key != "embed_tokens.weight" or not self.shared_embedding)
        self.owned_bytes += self.kv.numel()*self.kv.element_size()

    def reset(self):
        self.position = 0

    def truncate(self, position):
        if not 0 <= position <= self.position:
            raise ValueError("Invalid draft KV truncation")
        self.position = position

    def norm(self, x, name):
        t = self.t
        f = x.float()
        # Llama convention casts normalized activation before the learned scale.
        return (f*t.rsqrt(f.square().mean(-1, keepdim=True)+self.config["rms_norm_eps"])).to(x.dtype)*self.w[name]

    def linear(self, x, name):
        return self.t.nn.functional.linear(x, self.w[name])

    def advance(self, features, ids, attention="sdpa"):
        t, c, p = self.t, self.config, self.position
        if not isinstance(ids, t.Tensor):
            ids = t.tensor(ids, device=self.device, dtype=t.long)
        ids = ids.reshape(-1)
        n, d = ids.numel(), c["head_dim"]
        if not n or features.shape[0] != n or p+n > self.kv.shape[1]:
            raise ValueError("Invalid EAGLE rows or capacity")
        embed = self.w["embed_tokens.weight"][ids]
        hidden = self.linear(features, "fc.weight") if features.shape[-1] != c["hidden_size"] else features
        residual = hidden
        x = t.cat((self.norm(embed, "midlayer.input_layernorm.weight"),
                   self.norm(hidden, "midlayer.hidden_norm.weight")), dim=-1)
        q, k, v = [self.linear(x, "midlayer.self_attn."+name+"_proj.weight").reshape(n, heads, d)
                   for name, heads in (("q", c["num_attention_heads"]),
                                       ("k", c["num_key_value_heads"]), ("v", c["num_key_value_heads"]))]
        co, si = self.cos[p:p+n, None], self.sin[p:p+n, None]
        def rotate(value):
            a, b = value.chunk(2, dim=-1)
            return t.cat((a*co-b*si, b*co+a*si), dim=-1)
        q, k = rotate(q), rotate(k)
        self.kv[0, p:p+n].copy_(k)
        self.kv[1, p:p+n].copy_(v)
        groups = c["num_attention_heads"]//c["num_key_value_heads"]
        keys = self.kv[0, :p+n].transpose(0, 1).repeat_interleave(groups, dim=0)
        values = self.kv[1, :p+n].transpose(0, 1).repeat_interleave(groups, dim=0)
        query = q.transpose(0, 1)
        mask = (t.arange(p+n, device=self.device)[None, :] <=
                t.arange(p, p+n, device=self.device)[:, None])
        if attention == "eager":
            scores = (query@keys.transpose(-1, -2))*(d**-0.5)
            scores = scores.masked_fill(~mask, -float("inf"))
            out = t.softmax(scores, dim=-1, dtype=t.float32).to(self.dtype)@values
        elif attention == "sdpa":
            out = t.nn.functional.scaled_dot_product_attention(query, keys, values, attn_mask=mask)
        else:
            raise ValueError("Unknown draft attention")
        hidden = residual+self.linear(out.transpose(0, 1).reshape(n, -1),
                                      "midlayer.self_attn.o_proj.weight")
        x = self.norm(hidden, "midlayer.post_attention_layernorm.weight")
        hidden = hidden+self.linear(t.nn.functional.silu(self.linear(x, "midlayer.mlp.gate_proj.weight"))*
                                    self.linear(x, "midlayer.mlp.up_proj.weight"),
                                    "midlayer.mlp.down_proj.weight")
        logits = self.linear(self.norm(hidden[-1:], "norm.weight"), "lm_head.weight")
        self.position = p+n
        return hidden, logits

    def proposals(self, hidden, logits, count):
        tokens = []
        for i in range(count):
            token = self.d2t[logits[-1].argmax()].reshape(1)
            tokens.append(token)
            if i+1 < count:
                hidden, logits = self.advance(hidden[-1:], token)
        return self.t.cat(tokens).tolist() if tokens else []

