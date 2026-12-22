#pragma once
#include <stdint.h>
#ifdef _WIN32
#define GPT_GRAPH_EXPORT __declspec(dllexport)
#else
#define GPT_GRAPH_EXPORT
#endif

// Research ABI 1. CUDA runtime only. All data pointers are CUDA allocations;
// stream is a borrowed cudaStream_t cast to void*. No allocation, host/device
// transfer, or synchronization occurs in any exported launch function.
// The functions return an integer cudaError_t for host geometry/launch errors.
// Device state errors are deferred: CUDA int32 status bit 1=bad token,
// bit 2=bad position. embed_phase resets status on each replay; subsequent
// functions OR their failures. The caller must inspect status before commit.
// state is a stable CUDA int64[2] containing [input_token, absolute_position].
// State and all geometry remain unmodified throughout one captured replay.
// All BF16 tensors are contiguous. No input/output aliasing is allowed except
// that KV is the explicit mutable target of kv_write. Prefix KV is read-only.
// The caller owns correct allocation lengths/alignment and stream ordering.
// Supported head_dim: even integers 2..256; heads 1..65535 divisible by kv_heads.
// context is positive int32. window=0 means full attention; positive means SWA.
enum { GPT_GRAPH_BAD_TOKEN = 1, GPT_GRAPH_BAD_POSITION = 2 };
enum { GPT_GRAPH_ATTENTION_CHUNK = 128 };
enum { GPT_GRAPH_ATTENTION_MAX_SPLITS = 16 };

extern "C" {
GPT_GRAPH_EXPORT int gpt_graph_kernels_abi();
// Required byte length for FP32 [heads, min(ceil(context/128),16), 2+head_dim].
// Each row is [maximum_score, sum_exp(score-maximum), weighted_value_sum...].
// This is a full-context upper bound. Static sliding windows use fewer splits
// and a correspondingly smaller internal stride within that same allocation.
// Invalid/overflowing geometry returns 0. This function is host-only.
GPT_GRAPH_EXPORT uint64_t gpt_graph_attention_workspace_bytes(
    int32_t heads, int32_t head_dim, int32_t context);

// embedding[vocab,hidden], cos/sin[context,head_dim/2] -> x[1,hidden],
// co/si[1,head_dim/2]. Invalid state writes zero to outputs and records status.
GPT_GRAPH_EXPORT int gpt_graph_embed_phase(const void* embedding,
    const void* cos, const void* sin, const int64_t* state,
    void* x, void* co, void* si, int32_t vocab, int32_t hidden,
    int32_t head_dim, int32_t context, int32_t* status, void* stream);

// k/v[1,kv_heads,head_dim] -> kv_layer[2,context,kv_heads,head_dim] at
// state[1] only. Invalid position performs no writes, including prefix rows.
GPT_GRAPH_EXPORT int gpt_graph_kv_write(const void* k, const void* v,
    void* kv_layer, const int64_t* state, int32_t kv_heads,
    int32_t head_dim, int32_t context, int32_t* status, void* stream);

// q[1,heads,head_dim], kv_layer[2,context,kv_heads,head_dim], sinks[heads].
// out is BF16 [1,heads*head_dim]. Optional unsunk and lse outputs are BF16
// [1,heads*head_dim] and FP32 [heads], respectively. workspace must be >=
// workspace_bytes(...) and float-aligned. Future KV rows are never accessed.
// The last stage first rounds unsunk attention to BF16, then applies
// float(unsunk_bf16)*sigmoid(lse-sink) and rounds to BF16 again, matching the
// production ATen attention boundary. The FP32 reductions differ from ATen,
// so this is NOT a bitwise-equivalence claim. No attention scores are omitted.
GPT_GRAPH_EXPORT int gpt_graph_attention(const void* q, const void* kv_layer,
    const void* sinks, const int64_t* state, void* workspace, void* out,
    void* unsunk, void* lse, int32_t heads, int32_t kv_heads,
    int32_t head_dim, int32_t context, int32_t window,
    uint64_t workspace_bytes, int32_t* status, void* stream);
}
