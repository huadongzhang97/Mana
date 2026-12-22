"""Minimal binary directories for discovery tests. No model or CUDA dependency."""
import json
import math
import struct


def safe_model(root, kind="qwen4_moe", width=8):
    config = dict(model_type=kind, num_hidden_layers=1, num_local_experts=1, num_experts=16,
                  num_experts_per_tok=width, max_position_embeddings=4096)
    specs = {"model.layers.0.mlp.experts.0.down_proj.weight": ("BF16", [1], 2)}
    if kind == "minimax_m2":
        config.update(hidden_act="silu", qk_norm_type="per_layer", use_qk_norm=True,
                      scoring_func="sigmoid", intermediate_size=128, rms_norm_eps=1e-6,
                      rotary_dim=8, head_dim=16, quantization_config=dict(quant_method="fp8",weight_block_size=[128,128]))
    if kind == "gpt_oss":
        specs = {"model.layers.0.mlp.experts."+str(i): ("U8", [1, 2], 1) for i in range(6)}
    if kind == "deepseek_v4":
        config.update(expert_dtype="fp4", scoring_func="sqrtsoftplus", hidden_act="silu",
                      attention_bias=False,norm_topk_prob=True,tie_word_embeddings=False,
                      quantization_config=dict(activation_scheme="dynamic",fmt="e4m3",quant_method="fp8",
                                               scale_fmt="ue8m0",weight_block_size=[128,128]),
                      hc_mult=4,num_key_value_heads=1,n_shared_experts=1,compress_ratios=[0],
                      num_nextn_predict_layers=0,hidden_size=128,moe_intermediate_size=128,n_routed_experts=1)
        specs = {f"layers.0.ffn.experts.0.{role}.{part}": (dtype,[128,n],1)
                 for role in ("w1","w2","w3") for part,dtype,n in [("weight","I8",64),("scale","F8_E8M0",4)]}
    tensors, end = {}, 0
    for name,(dtype,shape,size) in specs.items():
        start, end = end, end+math.prod(shape)*size
        tensors[name] = dict(dtype=dtype,shape=shape,data_offsets=[start,end])
    index = dict(metadata=dict(total_size=end),weight_map={name:"0.safetensors" for name in tensors})
    (root/"config.json").write_text(json.dumps(config))
    (root/"model.safetensors.index.json").write_text(json.dumps(index))
    header = json.dumps(tensors).encode()
    payload = struct.pack("<Q",len(header))+header+bytes(end)
    (root/"0.safetensors").write_bytes(payload)
    return payload


def gguf_model(arch="qwen4exp", width=8, version="", extra=None):
    def text(s):
        raw = s.encode()
        return struct.pack("<Q",len(raw))+raw

    def typed(v):
        if isinstance(v, str):
            return struct.pack("<I",8)+text(v)
        if isinstance(v, list):
            return struct.pack("<IIQ",9,4,len(v))+b"".join(struct.pack("<I",n) for n in v)
        return struct.pack("<II",4,v)
    meta = {"general.architecture":arch, "general.version":version}
    conf = dict(expert_count=16, expert_used_count=width, block_count=1, context_length=8192,
                embedding_length=8,expert_feed_forward_length=8)
    tensors = [(f"blk.0.ffn_{r}_exps.weight",[8,8,16]) for r in ("up","gate","down")]
    if arch == "deepseek41":
        conf.update({"ple.head_vocab_sizes":[2],"ple.head_offsets":[0],"ple.ngram_size":2,
                     "ple.heads_per_ngram":1,"ple.layers":[0],"engram.token_map":[0],
                     "embedding_length_per_layer_input":8})
        meta["tokenizer.ggml.tokens"]=[0]
        tensors.append(("per_layer_token_embd.weight",[8,2]))
    meta.update({arch+"."+k:v for k,v in conf.items()})
    meta.update(extra or {})
    data=b"GGUF"+struct.pack("<IQQ",3,len(tensors),len(meta))
    data+=b"".join(text(k)+typed(v) for k,v in meta.items())
    offset=0
    for name,dims in tensors:
        data+=text(name)+struct.pack("<I"+"Q"*len(dims)+"IQ",len(dims),*dims,0,offset)
        offset+=math.prod(dims)*4
    return data+bytes(-len(data)%32+offset)
