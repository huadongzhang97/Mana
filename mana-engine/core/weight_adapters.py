"""Legacy layout adapters. These describe weights; they do not add model support."""
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from mana_engine.core.weights import Quantization, TensorLayout, WeightGroup, WeightDescriptor


# On-disk signatures used by pre-existing packed weights.
EXPERT_INDEX_V3 = "# strata native experts v3:"
EXPERT_INDEX_V4 = "# strata native experts v4:"


@dataclass(frozen=True)
class NativeExpertRow:
    layer: int
    gate_type: int
    down_type: int
    offset: int
    blob_bytes: int
    gate_offset: int
    up_offset: int
    down_offset: int
    shard: str


@dataclass(frozen=True)
class NativeExpertIndex:
    experts_per_layer: int
    rows: tuple

    @classmethod
    def read(cls, pack):
        lines = (Path(pack) / "native_experts.txt").read_text(encoding="utf-8").splitlines()
        if not lines or not lines[0].startswith((EXPERT_INDEX_V3, EXPERT_INDEX_V4)):
            raise ValueError("expected native expert index v3 or v4")
        version4 = lines[0].startswith(EXPERT_INDEX_V4)
        match = re.search(r"n_expert (\d+)", lines[0])
        if not match or int(match[1]) <= 0:
            raise ValueError("native index must declare a positive expert count")
        count, rows, offset = int(match[1]), [], 0
        for line in lines[1:]:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) not in (8, 9):
                raise ValueError("invalid native expert row")
            values = list(map(int, fields[:8]))
            row = NativeExpertRow(*values, fields[8] if len(fields) == 9 else "")
            if "," in row.shard and (not version4 or len(row.shard.split(",")) != 3):
                raise ValueError("per-role shards require a v4 index and exactly three fields")
            if min(values) < 0 or row.layer != len(rows) or row.blob_bytes <= 0 or row.offset != offset:
                raise ValueError("invalid native expert layer, size or logical offset")
            rows.append(row)
            offset += count*row.blob_bytes
        if not rows:
            raise ValueError("empty native expert index")
        return cls(count, tuple(rows))

    def descriptor(self, default_shard, quantization="native-opaque", hidden=None, ffn=None, interleaved=False):
        groups = []
        for row in self.rows:
            shapes = ((ffn, hidden), (ffn, hidden), (hidden, ffn)) if hidden and ffn else (None,)*3
            types = (row.gate_type, row.gate_type, row.down_type)
            if types == (42, 42, 42):
                if row.blob_bytes % 3:
                    raise ValueError("invalid Q2_0 expert blob size")
                sizes = (row.blob_bytes // 3,)*3
            else:
                # Ordinary Q4_K_XL mixes Q4_K/Q5_K gate/up with Q5_1/Q8_0 down.
                # Compute each role's stride separately; blob_bytes/3 is wrong.
                formats = {12: (256, 144), 13: (256, 176), 7: (32, 24), 8: (32, 34), 1001: (128, 130)}
                if not hidden or not ffn or any(t not in formats for t in types):
                    raise ValueError("unsupported Qwen expert encoding or missing model geometry")
                sizes = tuple(shape[0] * (shape[1] // formats[t][0]) * formats[t][1]
                              for shape, t in zip(shapes, types))
                if any(shape[1] % formats[t][0] for shape, t in zip(shapes, types)) or sum(sizes) != row.blob_bytes:
                    raise ValueError("Qwen expert blob size does not match tensor geometry")
            shards = row.shard.split(",") if "," in row.shard else [row.shard]*3
            parent = PurePosixPath(default_shard).parent
            files = [(parent / shard).as_posix() if shard else default_shard for shard in shards]
            tensors = tuple(TensorLayout(role, file, offset, size, row.blob_bytes if interleaved else size, shape,
                                         Quantization(quantization, "GGML_TYPE_%d" % dtype))
                            for role, file, offset, size, shape, dtype in zip(("gate", "up", "down"), files,
                                (row.gate_offset, row.up_offset, row.down_offset), sizes, shapes, types))
            groups.append(WeightGroup("layer.%d.experts" % row.layer, "expert", row.layer,
                                      self.experts_per_layer, tensors, row.blob_bytes, row.blob_bytes,
                                      operation="qwen4_exp_expert"))
        return WeightDescriptor("qwen4_exp", tuple(groups))


def describe_f32(root, manifest=None):
    root = Path(root)
    m = manifest or json.loads((root / "experts.json").read_text(encoding="utf-8"))
    if m.get("format") not in ("mana_engine-f32-v1", "mana-f32-v1"):
        raise ValueError("unsupported FP32 expert store")
    h, f = m["hidden"], m["ffn"]
    groups = []
    keys = [tuple(map(int, key.split(":"))) for key in m["entries"]]
    layers = sorted({key[0] for key in keys})
    if layers != list(range(m.get("layers", len(layers)))):
        raise ValueError("invalid FP32 layer indices")
    for layer in layers:
        ids = sorted(key[1] for key in keys if key[0] == layer)
        count = m.get("experts", len(ids))
        if ids != list(range(count)) or not ids:
            raise ValueError("invalid FP32 expert indices")
        entries = [m["entries"]["%d:%d" % (layer, e)] for e in ids]
        first = entries[0]
        stride = first["read_bytes"]
        for e, info in enumerate(entries):
            if (info["offset"] != first["offset"] + e*stride or info["read_bytes"] != stride
                    or info["bytes"] != 3*h*f*4):
                raise ValueError("invalid FP32 expert layout")
        tensors = tuple(TensorLayout(role, "experts.bin", first["offset"] + i*h*f*4, h*f*4,
                                     stride, shape, Quantization("none", "F32"))
                        for i, (role, shape) in enumerate((("gate", (f, h)), ("up", (f, h)), ("down", (h, f)))))
        groups.append(WeightGroup("layer.%d.experts" % layer, "expert", layer, count,
                                  tensors, stride, 3*h*f*4, operation="swiglu"))
    if len(m["entries"]) != sum(g.count for g in groups):
        raise ValueError("unexpected FP32 expert entries")
    return WeightDescriptor("mixtral", tuple(groups), source_repo=m.get("source_repo"),
                            source_revision=m.get("source_revision"))


def describe_qwen(root):
    root = Path(root)
    m = json.loads((root / "qwen.json").read_text(encoding="utf-8"))
    if m.get("format") == "gguf" and "pack" not in m:
        from mana_engine.core.gguf_index import NativeGGUFIndex
        index = NativeGGUFIndex(root)
        if index.architecture != "qwen4exp":
            raise ValueError("expected Qwen GGUF weights")
        return replace(index.descriptor(), source_repo=m.get("source_repo"),
                       source_revision=m.get("source_revision"))
    if m["quantization"] not in ("GSQ-RCO-Q2_0", "UD-Q4_K_XL", "official-FP8"):
        raise ValueError("unsupported native Qwen quantization")
    index = NativeExpertIndex.read(root / m["pack"])
    config = root / "original-config.json"
    hidden = ffn = None
    if config.exists():
        c = json.loads(config.read_text(encoding="utf-8"))
        if c.get("model_type") != "qwen4_exp":
            raise ValueError("native Qwen executor supports qwen4_exp only")
        c = c.get("text_config", c)
        if c["num_hidden_layers"] != len(index.rows) or c["num_experts"] != index.experts_per_layer:
            raise ValueError("native index does not match model configuration")
        hidden, ffn = c["hidden_size"], c["moe_intermediate_size"]
    return replace(index.descriptor(m["gguf"][0]["name"], m["quantization"], hidden, ffn,
                                    interleaved=m.get("expert_storage") == "interleaved"),
                   source_repo=m.get("source_repo"), source_revision=m.get("source_revision"))


def describe_weights(root):
    root = Path(root)
    if (root / "weights.mesh.json").exists():
        result = WeightDescriptor.from_dict(json.loads((root / "weights.mesh.json").read_text(encoding="utf-8")))
    elif (root / "qwen.json").exists():
        result = describe_qwen(root)
    elif (root / "experts.json").exists():
        result = describe_f32(root)
    elif (any(root.glob('*.gguf')) or (root / 'UD-Q4_K_M').is_dir()
          or any((root / q).is_dir() for q in ('UD-IQ1_S','UD-IQ2_XXS'))):
        from mana_engine.adapters.minimax.gguf_weights import MiniMaxIndex, read_header
        from mana_engine.adapters.deepseek41.weights import DeepSeek41Index
        from mana_engine.core.gguf_index import NativeGGUFIndex,FORMATS
        paths = sorted(root.glob('*.gguf')) or sorted(root.glob('*/*.gguf'))
        if not paths:
            raise ValueError('no GGUF shards found')
        meta, _, _ = read_header(paths[0], FORMATS)
        kind=meta.get('general.architecture')
        index = (DeepSeek41Index(root) if kind=='deepseek41' else NativeGGUFIndex(root)
                 if kind=='qwen4exp' else MiniMaxIndex(root))
        result = index.descriptor()
        prefix = index.root.relative_to(root.resolve()).as_posix()
        if prefix != '.':
            result = replace(result, groups=tuple(replace(g, tensors=tuple(
                replace(t, file=prefix+'/'+t.file) for t in g.tensors)) for g in result.groups))
    elif (root / "model.safetensors.index.json").exists():
        config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
        if config.get('model_type') in ('gpt_oss','mimo_v2','glm5_next'):
            from mana_engine.backends.shared.hf_runtime import HFIndex
            result = HFIndex(root).descriptor()
        elif config.get('model_type') == 'deepseek_v4':
            from mana_engine.adapters.deepseek.deepseek_weights import DeepSeekIndex
            result = DeepSeekIndex(root).descriptor()
        else:
            raise ValueError("unsupported sharded safetensors model_type: %r" % config.get("model_type"))
    else:
        raise ValueError("no weight layout adapter found; expected weights.mesh.json, qwen.json, experts.json or a supported sharded safetensors index")
    result.validate_files(root)
    return result
