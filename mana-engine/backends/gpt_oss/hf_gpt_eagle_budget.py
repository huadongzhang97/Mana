"""Conservative GPU reservation before the target expert arena is allocated."""
import json
from pathlib import Path
import struct


def eagle_gpu_reserve(directory, target_config, context, depth):
    if type(context) is not int or context < 1 or type(depth) is not int or not 1 <= depth <= 7:
        raise ValueError("Invalid EAGLE context/depth budget")
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    path = directory / "model.safetensors"
    with path.open("rb") as source:
        length = source.read(8)
        if len(length) != 8:
            raise ValueError("Truncated EAGLE safetensors header")
        size = struct.unpack("<Q", length)[0]
        if size < 2 or size > 16 * 2**20 or size + 8 > path.stat().st_size:
            raise ValueError("Invalid EAGLE safetensors header length")
        metadata = json.loads(source.read(size))
    payload = path.stat().st_size - size - 8
    weights = 0
    for key, info in metadata.items():
        if key == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        if type(begin) is not int or type(end) is not int or not 0 <= begin <= end <= payload:
            raise ValueError("Invalid EAGLE tensor data offsets")
        weights += end - begin
    # Reserve the embedding even when it will share the verified target tensor.
    # This also covers checkpoints whose embedding cannot be shared.
    hidden = target_config["hidden_size"]
    width = depth + 1
    rows = width * (width + 1) // 2
    kv = 2 * context * config["num_key_value_heads"] * config["head_dim"] * 2
    auxiliary = context * 3 * hidden * 2
    rope_and_maps = context * config["head_dim"] * 2 + config["draft_vocab_size"] * 16
    # Private capture pools, cuBLAS workspaces and graph executables are not
    # encoded weights. Keep explicit slack plus width-dependent live buffers.
    graph_scratch = (512 + 64 * width) * 2**20
    graph_scratch += rows * target_config["num_hidden_layers"] * hidden * 2 * 32
    graph_scratch += rows * target_config["vocab_size"] * 2
    result = dict(checkpoint_payload_bytes=weights, draft_kv_bytes=kv,
                  auxiliary_bytes=auxiliary, rope_and_maps_bytes=rope_and_maps,
                  graph_scratch_reserve_bytes=graph_scratch)
    result["total_bytes"] = sum(result.values())
    return result
