"""Capacity-bounded grouped prefill additions to the pinned native graph."""
from pathlib import Path
import json,re

def apply(source, profile="shared"):
    root=Path(__file__).parent
    for change in json.loads((root/'grouped_engine_patch.json').read_text(encoding='utf8')):
        path=source/change['file'];s=path.read_text(encoding='utf8')
        if s.count(change['old'])!=1:raise RuntimeError('grouped graph patch mismatch: '+change['file'])
        path.write_text(s.replace(change['old'],change['new']),encoding='utf8')
    # A named layer output is not yet a graph cut until its dependencies have
    # been expanded. Lazy graph construction can otherwise insert the NEXT
    # layer's recurrent-state reads before that output. Layer-major traversal
    # would snapshot those reads before the next layer has run its prior chunk.
    for name in ('qwen4exp','deepseek4','deepseek41','glm5-next','minimax-m2','mimo2','openai-moe'):
        path=source/'src/models'/(name+'.cpp');s=path.read_text(encoding='utf8')
        s,count=re.subn(r'(        cb\((\w+), "l_(?:out|last)", il\);)',r'\1\n        ggml_build_forward_expand(gf, \2); // MANA_ENGINE: complete this layer before the next state read',s)
        if count!=1:raise RuntimeError('missing unique layer boundary: '+name)
        path.write_text(s,encoding='utf8')
    # Official FP8 imports retain BF16 dense weights. SSM convolution requires
    # F32 coefficients; this conversion is exact and remains on the device.
    path=source/'src/models/qwen4exp.cpp';s=path.read_text(encoding='utf8')
    old='    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;'
    if s.count(old)!=1:raise RuntimeError('Qwen convolution precision anchor mismatch')
    s=s.replace(old,old+'\n    if (conv_kernel->type != GGML_TYPE_F32) conv_kernel = ggml_cast(ctx0, conv_kernel, GGML_TYPE_F32);')
    old='    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);'
    if s.count(old)!=1:raise RuntimeError('Qwen delta bias precision anchor mismatch')
    s=s.replace(old,'    ggml_tensor * dt = model.layers[il].ssm_dt;\n    if (dt->type != GGML_TYPE_F32) dt = ggml_cast(ctx0, dt, GGML_TYPE_F32);\n    ggml_tensor * alpha_biased = ggml_add(ctx0, alpha, dt);')
    old='    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);'
    if s.count(old)!=1:raise RuntimeError('Qwen GDN norm precision anchor mismatch')
    s=s.replace(old,'    if (weights->type != GGML_TYPE_F32) weights = ggml_cast(ctx0, weights, GGML_TYPE_F32);\n'+old)
    old='    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);'
    if s.count(old)!=1:raise RuntimeError('Qwen PLE global scale anchor mismatch')
    # FP8 format declarations and their PLE scale belong to the same producer.
    s=s.replace(old,old+'''
    const std::string version_suffix = ".fp8_block128.version";
    bool found_fp8_format = false;
    for (const auto & entry : model.gguf_kv) {
        const auto & key = entry.first;
        if (key.size() <= version_suffix.size() ||
            key.compare(key.size() - version_suffix.size(), version_suffix.size(), version_suffix) != 0) continue;
        if (found_fp8_format || entry.second != "1") throw std::runtime_error("ambiguous or unsupported FP8 storage version");
        found_fp8_format = true;
        const auto prefix = key.substr(0, key.size() - version_suffix.size());
        const auto scale = model.gguf_kv.find(prefix + ".ple_scale_bf16");
        if (scale == model.gguf_kv.end()) throw std::runtime_error("missing original PLE scale");
        const auto bits = std::stoul(scale->second);
        if (bits == 0 || bits >= 0x7f80) throw std::runtime_error("invalid original PLE scale");
        uint32_t encoded = uint32_t(bits) << 16;
        float factor;
        std::memcpy(&factor, &encoded, sizeof(factor));
        emb = ggml_scale(ctx0, emb, factor);
    }
''')
    old='ggml_tensor * h_norm = build_norm(ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);'
    if s.count(old)!=1:raise RuntimeError('Qwen MTP hidden normalization anchor mismatch')
    s=s.replace(old,'''ggml_tensor * h_norm;
    if (hparams.n_expert_used(il) == 8) {
        // Qwen4-35B's trained MTP normalizes the flattened residual once.
        auto * gamma = ggml_reshape_1d(ctx0, layer.nextn.hnorm, hc*n_embd);
        auto * flat = ggml_reshape_2d(ctx0, h, hc*n_embd, n_tokens);
        h_norm = ggml_reshape_3d(ctx0, build_norm(flat, gamma, nullptr, LLM_NORM_RMS, il), n_embd, hc, n_tokens);
    } else {
        h_norm = build_norm(ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    }''')
    path.write_text('#include <cstring>\n'+s,encoding='utf8')
    override=root.parent/'qwen/gguf' if profile in ('qwen','qwen8') else root
    for path in (override/'engine').glob('*'):
        (source/'src'/path.name).write_bytes(path.read_bytes())
