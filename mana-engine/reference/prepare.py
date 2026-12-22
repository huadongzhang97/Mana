"""Pinned public model download; no downloaded Python code is executed."""
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "FlameF0X/TinyMoE-100m-2x8-retrained"
DEFAULT_REVISION = "0c1d097c964b949bc0092fa8e99c88c325421167"
ALIGNMENT = 4096


def aligned(n):
    return (n + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def fetch(url, path):
    path = Path(path)
    if path.exists():
        return
    temp = path.with_suffix(path.suffix + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mana Engine/0.1"})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=60) as source, temp.open("wb") as out:
        total = int(source.headers.get("Content-Length", 0))
        done = 0
        last = 0
        while True:
            block = source.read(1024 * 1024)
            if not block:
                break
            out.write(block)
            digest.update(block)
            done += len(block)
            if done - last >= 32 * 1024 * 1024:
                print("download %s: %.1f / %.1f MiB" % (path.name, done / 2**20, total / 2**20), flush=True)
                last = done
        if total and total != done:
            raise IOError("incomplete download: %s" % path)
    temp.replace(path)
    path.with_suffix(path.suffix + ".sha256").write_text(digest.hexdigest() + "\n", encoding="ascii")


class TensorFile:
    """Read one safetensors tensor at a time without mapping the whole model."""
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise ValueError("truncated safetensors header")
            n = struct.unpack("<Q", raw)[0]
            if n > 64 * 1024 * 1024:
                raise ValueError("safetensors header too large")
            self.header = json.loads(f.read(n))
            self.start = 8 + n
        self.names = [n for n in self.header if n != "__metadata__"]

    def read(self, name):
        info = self.header[name]
        a, b = info["data_offsets"]
        if a < 0 or b < a or self.start + b > self.path.stat().st_size:
            raise ValueError("invalid tensor offsets: " + name)
        with self.path.open("rb") as f:
            f.seek(self.start + a)
            data = f.read(b - a)
        if len(data) != b - a:
            raise IOError("truncated tensor: " + name)
        dtypes = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}
        if info["dtype"] not in dtypes:
            raise ValueError("unsupported tensor dtype: " + info["dtype"])
        value = np.frombuffer(data, dtype=dtypes[info["dtype"]]).reshape(info["shape"])
        if info["dtype"] == "BF16":
            value = (value.astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] != "F32":
            value = value.astype(np.float32)
        return value


def prepare(destination, repo=DEFAULT_MODEL, revision=DEFAULT_REVISION):
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer.json", "README.md", "model.safetensors"):
        fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, revision, name), root / name)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "mixtral" or cfg.get("hidden_act") != "silu":
        raise ValueError("first backend supports standard Mixtral/SwiGLU only")
    if (root / "experts.json").exists():
        manifest = json.loads((root / "experts.json").read_text(encoding="utf-8"))
        if manifest.get("source_revision") != revision or manifest.get("source_repo") != repo:
            raise ValueError("destination already contains a different model revision")
        return manifest
    tensors = TensorFile(root / "model.safetensors")
    h, f = cfg["hidden_size"], cfg["intermediate_size"]
    logical = 3 * h * f * 4
    physical = aligned(logical)
    entries = {}
    target = root / "experts.bin"
    temp = target.with_suffix(".part")
    with temp.open("wb") as out:
        for layer in range(cfg["num_hidden_layers"]):
            for expert in range(cfg["num_local_experts"]):
                prefix = "model.layers.%d.block_sparse_moe.experts.%d." % (layer, expert)
                gate, up, down = [tensors.read(prefix + n + ".weight") for n in ("w1", "w3", "w2")]
                if gate.shape != (f, h) or up.shape != (f, h) or down.shape != (h, f):
                    raise ValueError("unexpected expert shape")
                payload = b"".join(x.astype("<f4", copy=False).tobytes() for x in (gate, up, down))
                entries["%d:%d" % (layer, expert)] = {
                    "offset": out.tell(), "bytes": logical, "read_bytes": physical,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
                out.write(payload)
                out.write(b"\0" * (physical - logical))
            print("packed expert layer %d/%d" % (layer + 1, cfg["num_hidden_layers"]), flush=True)
    temp.replace(target)
    manifest = {"format": "mana_engine-f32-v1", "alignment": ALIGNMENT,
                "source_repo": repo, "source_revision": revision,
                "hidden": h, "ffn": f, "layers": cfg["num_hidden_layers"],
                "experts": cfg["num_local_experts"], "entries": entries}
    (root / "experts.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
