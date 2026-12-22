"""Standard Mixtral FP32 reference decoder with bounded preallocated KV storage."""
import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from mana_engine.reference.prepare import TensorFile
from mana_engine.core.memory import process_memory
from mana_engine.reference.runtime import Runtime
from mana_engine.core.budget import BudgetManager, BudgetComponent


def softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def rms(x, weight, eps):
    return x * (1.0 / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + eps)) * weight


def route(x, gate, topk):
    probabilities = softmax(x @ gate.T)
    ids = np.argsort(-probabilities, axis=-1, kind="stable")[:, :topk]
    weights = np.take_along_axis(probabilities, ids, axis=-1)
    return ids, weights / weights.sum(axis=-1, keepdims=True), probabilities


class NgramDraft:
    """Prompt/generated-token lookup. Drafts never alter target-model routing."""
    def __init__(self, tokens):
        self.next = {}
        self.observe(tokens)

    def observe(self, tokens):
        for i in range(len(tokens)-1):
            for n in (1, 2, 3):
                if i+1 >= n:
                    self.next[tuple(tokens[i+1-n:i+1])] = tokens[i+1]

    def propose(self, history, count):
        history = list(history)
        out = []
        for _ in range(count):
            token = history[-1]
            for n in (3, 2, 1):
                context = tuple(history[-n:])
                if context in self.next:
                    token = self.next[context]
                    break
            history.append(token)
            out.append(token)
        return out


class MixtralModel:
    def __init__(self, root, strategies, ram_bytes, gpu_bytes, maximum=32,
                 context=256, direct=True, trace=None, cpu_workers=2, io_workers=2,
                 eviction_policy="cost", retention="none", retain_fraction=.75, retention_alpha=.5, retention_handoff=False):
        self.root = Path(root)
        self.config = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        c = self.config
        if c.get("model_type") != "mixtral" or c.get("rope_scaling") or c.get("hidden_act") != "silu":
            raise ValueError("unsupported architecture or RoPE scaling")
        self.h, self.layers = c["hidden_size"], c["num_hidden_layers"]
        self.heads, self.kvheads = c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c.get("head_dim") or self.h // self.heads
        if self.hd % 2 or self.heads % self.kvheads:
            raise ValueError("invalid attention dimensions")
        self.context = min(context, c["max_position_embeddings"])
        if self.context <= 0 or maximum <= 0:
            raise ValueError("context and batch must be positive")
        self.maximum = min(maximum, self.context)
        self.position = 0
        tensors = TensorFile(self.root / "model.safetensors")
        dense_names = [name for name in tensors.names if ".experts." not in name]
        self.dense_bytes = sum(int(np.prod(tensors.header[n]["shape"]))*4 for n in dense_names)
        self.kv_bytes = 2*self.layers*self.context*self.kvheads*self.hd*4
        # Conservative declared workspace reserve (includes concurrent expert inputs/outputs,
        # attention intermediates, LM logits, and small host-side CUDA transfer arrays).
        self.workspace_bytes = (self.maximum*(c["vocab_size"] + 16*self.h + 8*c["intermediate_size"])*4
                                + 4*self.heads*self.maximum*self.context*4 + 2*self.h*self.context*4)
        manifest = json.loads((self.root / "experts.json").read_text(encoding="utf-8"))
        stage = max(e["read_bytes"] for e in manifest["entries"].values()) * io_workers
        self.fixed_ram_bytes = self.dense_bytes + self.kv_bytes + self.workspace_bytes + stage
        if ram_bytes < self.fixed_ram_bytes:
            raise ValueError("RAM budget %.1f MiB below dense/KV/workspace/staging floor %.1f MiB" %
                             (ram_bytes/2**20, self.fixed_ram_bytes/2**20))
        self.ram_budget = ram_bytes
        self.gpu_budget = gpu_bytes
        self.memory = BudgetManager(ram_bytes, gpu_bytes,
            "reference model dense/KV/workspace, expert caches, staging and CUDA scratch; excludes libraries/driver")
        self.reservations = self.memory.reserve_many((
            BudgetComponent("dense_weights", "ram", self.dense_bytes),
            BudgetComponent("kv_state", "ram", self.kv_bytes),
            BudgetComponent("workspace", "ram", self.workspace_bytes)))
        try:
            self.weights = {name: tensors.read(name) for name in dense_names}
            self.tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))
            shape = (self.layers, self.context, self.kvheads, self.hd)
            self.keys = np.empty(shape, dtype=np.float32)
            self.values = np.empty(shape, dtype=np.float32)
            self.runtime = Runtime(root, strategies, ram_bytes-self.fixed_ram_bytes, gpu_bytes,
                               self.maximum, cpu_workers, io_workers, direct, trace,
                               eviction_policy, retention, retain_fraction, retention_alpha, retention_handoff,
                               memory=self.memory)
        except BaseException:
            self.weights = {}
            self.keys = self.values = None
            for reservation in self.reservations:
                reservation.close()
            raise
        self.runtime.recorder.write({"type": "metadata", "schema": "mana_engine-live-v1",
                                     "source": manifest["source_repo"], "revision": manifest["source_revision"],
                                     "strategies": vars(strategies), "ram_budget_bytes": ram_bytes,
                                     "gpu_budget_bytes": gpu_bytes, "expert_bytes": manifest["entries"]["0:0"]["bytes"]})

    def _weight(self, layer, suffix):
        return self.weights["model.layers.%d.%s" % (layer, suffix)]

    def _rotary(self, x, positions):
        inverse = 1.0 / (self.config.get("rope_theta", 10000.0) **
                         (np.arange(0, self.hd, 2, dtype=np.float32)/self.hd))
        angle = positions[:, None].astype(np.float32) * inverse[None, :]
        angles = np.concatenate([angle, angle], axis=-1)[:, None, :]
        half = self.hd // 2
        rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
        return x*np.cos(angles) + rotated*np.sin(angles)

    def forward(self, tokens, phase="decode", window=0):
        if len(tokens) > self.maximum or not tokens:
            raise ValueError("forward batch outside configured bounds")
        start, end = self.position, self.position + len(tokens)
        if end > self.context:
            raise ValueError("context budget exceeded")
        if min(tokens) < 0 or max(tokens) >= self.config["vocab_size"]:
            raise ValueError("token outside vocabulary")
        positions = np.arange(start, end)
        x = self.weights["model.embed_tokens.weight"][tokens].copy()
        for layer in range(self.layers):
            residual = x
            z = rms(x, self._weight(layer, "input_layernorm.weight"), self.config["rms_norm_eps"])
            q = (z @ self._weight(layer, "self_attn.q_proj.weight").T).reshape(len(tokens), self.heads, self.hd)
            k = (z @ self._weight(layer, "self_attn.k_proj.weight").T).reshape(len(tokens), self.kvheads, self.hd)
            v = (z @ self._weight(layer, "self_attn.v_proj.weight").T).reshape(len(tokens), self.kvheads, self.hd)
            q, k = self._rotary(q, positions), self._rotary(k, positions)
            self.keys[layer, start:end] = k
            self.values[layer, start:end] = v
            # Process one query head at a time to avoid duplicating the full GQA KV cache.
            attention = np.empty_like(q)
            key_positions = np.arange(end)
            mask = key_positions[None, :] <= positions[:, None]
            sliding = self.config.get("sliding_window")
            if sliding:
                mask &= key_positions[None, :] > positions[:, None] - sliding
            groups = self.heads // self.kvheads
            for head in range(self.heads):
                kvhead = head // groups
                scores = (q[:, head] @ self.keys[layer, :end, kvhead].T) * np.float32(self.hd**-0.5)
                scores = np.where(mask, scores, np.float32(-np.inf))
                attention[:, head] = softmax(scores) @ self.values[layer, :end, kvhead]
            x = residual + attention.reshape(len(tokens), self.h) @ self._weight(layer, "self_attn.o_proj.weight").T
            residual = x
            z = rms(x, self._weight(layer, "post_attention_layernorm.weight"), self.config["rms_norm_eps"])
            ids, weights, _ = route(z, self._weight(layer, "block_sparse_moe.gate.weight"), self.config["num_experts_per_tok"])
            predictions = []
            if self.runtime.planner.strategies.prefetch:
                for ahead in (1, 2):
                    if layer + ahead >= self.layers:
                        break
                    guess_ids, _, probabilities = route(z, self._weight(layer+ahead, "block_sparse_moe.gate.weight"),
                                                          self.config["num_experts_per_tok"])
                    for expert in np.unique(guess_ids):
                        confidence = min(1.0, float(probabilities[:, expert].max()) * self.config["num_experts_per_tok"])
                        predictions.append(((layer+ahead, int(expert)), confidence, ahead))
            x = residual + self.runtime.layer(layer, z, ids, weights, predictions, phase, window)
        x = rms(x, self.weights["model.norm.weight"], self.config["rms_norm_eps"])
        head = self.weights.get("lm_head.weight", self.weights["model.embed_tokens.weight"])
        return x @ head.T

    def commit(self, count):
        if count < 0 or self.position + count > self.context:
            raise ValueError("invalid KV commit")
        self.position += count

    def generate(self, prompt, max_tokens=24, spec=4, stop_eos=True):
        if max_tokens <= 0 or spec <= 0:
            raise ValueError("max_tokens and spec must be positive")
        self.position = 0
        self.runtime.residency.reset()
        tokens = self.tokenizer.encode(prompt).ids
        if not tokens:
            tokens = [self.config.get("bos_token_id", 1)]
        if len(tokens) + max_tokens > self.context:
            raise ValueError("prompt plus output exceeds context; increase --context within model limits")
        start = time.perf_counter()
        logits = None
        chunk = self.maximum if self.runtime.planner.strategies.batching else 1
        for offset in range(0, len(tokens), chunk):
            part = tokens[offset:offset+chunk]
            logits = self.forward(part, "prefill", offset//chunk)
            self.commit(len(part))
        first = int(np.argmax(logits[-1]))
        ttft = (time.perf_counter()-start)*1000
        output = [first]
        latencies = []
        windows = []
        draft = NgramDraft(tokens + output)
        decode_start = time.perf_counter()
        eos = self.config.get("eos_token_id")
        while len(output) < max_tokens and not (stop_eos and output[-1] == eos):
            width = self.runtime.planner.width(min(spec, self.maximum), max_tokens-len(output))
            proposals = draft.propose(tokens + output, width-1)
            inputs = [output[-1]] + proposals
            before = time.perf_counter()
            logits = self.forward(inputs, "decode", len(windows))
            targets = np.argmax(logits, axis=-1).tolist()
            accepted = []
            for i, token in enumerate(targets):
                accepted.append(int(token))
                if stop_eos and token == eos:
                    break
                if i < len(proposals) and token != proposals[i]:
                    break
            self.commit(len(accepted))
            # Rejected KV rows remain outside committed position and are overwritten next call.
            output.extend(accepted)
            draft.observe(tokens + output)
            elapsed = (time.perf_counter()-before)*1000
            latencies.extend([elapsed/len(accepted)]*len(accepted))
            self.runtime.planner.observe_window(width, len(accepted), elapsed)
            event = {"type": "window", "window": len(windows), "width": width,
                     "accepted": len(accepted), "elapsed_ms": elapsed, "output_ids": accepted}
            windows.append(event)
            self.runtime.recorder.write(event)
        decode_ms = (time.perf_counter()-decode_start)*1000
        tail_start = time.perf_counter()
        self.runtime.drain_reads()
        tail_ms = (time.perf_counter()-tail_start)*1000
        report = {"measurement": "live", "output_ids": output,
                  "text": self.tokenizer.decode(output), "prompt_tokens": len(tokens),
                  "output_tokens": len(output), "ttft_ms": ttft, "decode_ms": decode_ms,
                  "prefetch_tail_drain_ms": tail_ms,
                  "decode_tokens_per_second": (len(output)-1)*1000/decode_ms if decode_ms and len(output)>1 else 0,
                  "per_output_token_window_ms_p50": float(np.percentile(latencies, 50)) if latencies else 0,
                  "per_output_token_window_ms_p95": float(np.percentile(latencies, 95)) if latencies else 0,
                  "windows": windows, "strategies": vars(self.runtime.planner.strategies),
                  "dense_bytes": self.dense_bytes, "kv_reserved_bytes": self.kv_bytes,
                  "workspace_reserved_bytes": self.workspace_bytes,
                  "managed_ram_budget_bytes": self.ram_budget,
                  "managed_ram_peak_bound_bytes": self.fixed_ram_bytes + self.runtime.ram.peak,
                  "managed_gpu_budget_bytes": self.gpu_budget,
                  **self.runtime.metrics(), **process_memory()}
        self.runtime.recorder.write({"type": "summary", **report})
        return report

    def close(self):
        self.runtime.close()
        self.weights.clear()
        self.keys = self.values = None
        for reservation in self.reservations:
            reservation.close()
