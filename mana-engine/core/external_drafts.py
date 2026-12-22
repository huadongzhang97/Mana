"""Validate local draft headers against their target before loading CUDA."""
import json
from pathlib import Path
import struct


def validate_minimax_target(model):
    from mana_engine.adapters.minimax.gguf_weights import MiniMaxIndex
    from mana_engine.adapters.deepseek41.weights import locate_shards
    index = MiniMaxIndex(locate_shards(model)[0])
    # GGUF pads the 200055-token target vocabulary to a multiple of 64.
    if (index.config["block_count"] != 62 or index.config["embedding_length"] != 3072
            or len(index.meta["tokenizer.ggml.tokens"]) not in (200055, 200064)):
        raise ValueError("Incompatible MiniMax DFlash target")
    return True


def eagle_target_matches(target):
    return (target.get("model_type") == "gpt_oss" and target.get("num_hidden_layers") == 36
            and target.get("num_local_experts") == 128 and target.get("hidden_size") == 2880
            and target.get("vocab_size") == 201088)


def validate(model, family, draft):
    folder = Path(draft)
    config = json.loads((folder / "config.json").read_text("utf-8"))
    path = folder / "model.safetensors"
    with path.open("rb") as source:
        length, = struct.unpack("<Q", source.read(8))
        if not 2 <= length <= 16 << 20:
            raise ValueError("Invalid draft header size")
        tensors = json.loads(source.read(length))
    tensors.pop("__metadata__", None)
    bounds = sorted(t["data_offsets"] for t in tensors.values())
    if (not bounds or bounds[0][0] != 0 or bounds[-1][1] != path.stat().st_size-length-8
            or any(a >= b for a,b in bounds)
            or any(left[1] != right[0] for left,right in zip(bounds,bounds[1:]))):
        raise ValueError("Invalid or truncated draft tensors")
    if family == "gpt-oss":
        target = json.loads((Path(model) / "config.json").read_text("utf-8"))
        if (not eagle_target_matches(target)
                or config.get("architectures") != ["LlamaForCausalLMEagle3"]
                or config.get("eagle_config",{}).get("eagle_aux_hidden_state_layer_ids") != [1,17,33]
                or config.get("hidden_size") != 2880 or config.get("vocab_size") != 201088
                or config.get("num_hidden_layers") != 1):
            raise ValueError("Expected a GPT-OSS 120B target and matching EAGLE3 draft")
        expected = {"embed_tokens.weight":(201088,2880), "fc.weight":(2880,8640),
                    "lm_head.weight":(32000,2880), "d2t":(32000,)}
    else:
        from mana_engine.adapters.minimax.minimax_dflash import validate_config, _weight_shapes
        validate_config(config, 2048)
        validate_minimax_target(model)
        expected = _weight_shapes(config)
        if set(tensors) != set(expected):
            raise ValueError("Unexpected DFlash tensors")
    if any(tuple(tensors.get(key,{}).get("shape",())) != shape for key,shape in expected.items()):
        raise ValueError("Draft geometry mismatch")
    return {"path":str(folder), "bytes":path.stat().st_size}
