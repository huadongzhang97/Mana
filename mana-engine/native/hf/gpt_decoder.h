#pragma once
#include <cstdint>
#include "gpt_service.h"
#ifdef _WIN32
#define GPT_DECODER_EXPORT __declspec(dllexport)
#else
#define GPT_DECODER_EXPORT
#endif

// ABI 1. All tensor storage is borrowed and must remain alive until destroy.
// Dense and graph tensors are CUDA BF16, except graph indices (int64).
struct GptDecoderConfig {
    int32_t layers, experts, hidden, intermediate, topk;
    int32_t heads, kv_heads, head_dim, vocab, context, device, sliding_window;
    float epsilon;
    int32_t reserved;
};
static_assert(sizeof(GptDecoderConfig) == 56, "decoder config ABI");

// Function pointers in this order: gpt_native_begin, enqueue, end,
// get_routes, abort, last_error; hf_rms_squared, hf_rms_apply, hf_rotary.
// The first six come from gpt_native.dll; the last three may come from that
// same DLL (it includes the exact existing quant.cu kernels).
enum { GPT_DECODER_FUNCTION_COUNT = 9 };

// Dense pointer table: [embedding, finalnorm, lm_head], then 13 per layer:
// inputnorm, postnorm, sinks, router.weight, router.bias,
// q.weight, q.bias, k.weight, k.bias, v.weight, v.bias, o.weight, o.bias.
// Graph pointer table: 14 per layer (zero graph handles disable that segment):
// pre [cudaGraph, x, cos, sin, q, k, v],
// post [cudaGraph, residual, attention, x, normalized, indices, probabilities].
// Native create instantiates its own executables from the borrowed raw graphs.
// Graph tensors belong to Python setup objects; they must not be replayed,
// modified, or destroyed by another caller while this decoder is alive.

struct GptDecoderReport {
    int32_t status, fault_layer, fault_expert, emitted;
    int32_t completed, fault_input, position, reserved;
    uint64_t jobs, cpu_experts, gpu_experts, cpu_ns, elapsed_ns, sampling_ns;
};
static_assert(sizeof(GptDecoderReport) == 80, "decoder report ABI");

// Called by the ordinary native host loop, NEVER by a CUDA callback. Returning
// nonzero requests cancellation after the already delivered token. The callback
// may deliver text but must not mutate/reenter the decoder or borrowed tensors.
using GptDecoderEmit = int (*)(int64_t token, int64_t ordinal,
                              uint64_t elapsed_ns, void* user);

extern "C" {
GPT_DECODER_EXPORT int gpt_decoder_abi();
GPT_DECODER_EXPORT void* gpt_decoder_create(const GptDecoderConfig* config, void* expert_context,
    const uint64_t* functions, const uint64_t* dense, void* kv, void* cos,
    void* sin, const int32_t* sliding_layers, const uint64_t* graphs);
// Optional additive ABI. function_address is gpt_native_fault_status with the
// signature int(void*,int32_t*,int32_t*): a lock-free/no-CUDA status acquire,
// returning GptNativeStatus (negative means API error). Zero disables polling.
// Register only while the decoder/expert context is idle. Keep its supplying
// library alive through decoder destroy. An epoch whose CPU/GPU union covers
// every expert can disable this hook and retain the original hot execution.
GPT_DECODER_EXPORT int gpt_decoder_set_fault_poll(void* context, uint64_t function_address);
// Experimental whole-token graph, disabled by default. All pre/post dense raw
// graphs must be present and remain owned through decoder destruction. Helpers
// come from gpt_graph_kernels.dll in this order: gpt_graph_embed_phase,
// gpt_graph_kv_write, gpt_graph_attention, gpt_graph_attention_workspace_bytes.
// Keep that DLL alive until destroy. Attention preserves BF16 intermediate
// rounding but has a different FP32 reduction order from ATen efficient SDPA;
// callers must explicitly select and report this numerical implementation.
// Mode 0 disables; mode 1 enables graph; research mode 2 uses identical candidate
// attention in the original native layer loop, without capture/replay. Mode 2
// is the bitwise reference for detecting capture bugs independently of SDPA.
// First successful mode-1 forward warms the exact candidate math and captures one
// whole token; subsequent forwards replay it. SSD resume uses the same math.
GPT_DECODER_EXPORT int gpt_decoder_set_token_graph(void* context,
    const uint64_t* helper_functions, int32_t mode);
// Nine uint64s: mode, captured, captures, replays, capture_ns, workspace_bytes,
// warmup_tokens, capture_reserved_delta_bytes, owned_tensor_bytes. Reserved delta
// is an allocator measurement during capture, not a complete process budget.
// Additive ABI: unchanged GptDecoderConfig/Report/function count above.
GPT_DECODER_EXPORT int gpt_decoder_token_graph_stats(void* context, uint64_t* values);
// Forward consumes exactly one input on success. Output logits are written
// only on success. NEED_HOST leaves the committed position unchanged; KV at
// that uncommitted position is disposable. routes has layers*topk entries.
GPT_DECODER_EXPORT int gpt_decoder_forward(void* context, int64_t input, int32_t position,
    void* logits_out, int64_t* routes, void* stream, GptDecoderReport* report);
// NEED_HOST retains the post-attention state of its first faulting layer.
// After the caller has demand-loaded that layer's routed experts and refreshed
// the borrowed expert context's resident tables, resume continues in C++ from
// that layer. Earlier layers are never replayed and require no longer residency.
GPT_DECODER_EXPORT int gpt_decoder_get_fault_routes(void* context, int64_t* routes, int32_t* layer);
GPT_DECODER_EXPORT int gpt_decoder_resume(void* context, void* logits_out, int64_t* routes,
    void* stream, GptDecoderReport* report);
GPT_DECODER_EXPORT int gpt_decoder_discard_fault(void* context);
// Initial logits describe the already committed prefix. Emit initial argmax,
// then consume it and generate subsequent tokens entirely inside C++.
// final_logits copies initial logits when no token was consumed. output_ids,
// elapsed_ns, and routes have max_tokens, max_tokens, and
// max_tokens*layers*topk entries respectively. Routes contain completed inputs
// only. On NEED_HOST, fault_input is the already emitted token awaiting its
// forward; caller may demand-load/recompute it and resume from new logits.
// Status 5 means the committed KV cache reached its configured context limit.
GPT_DECODER_EXPORT int gpt_decoder_generate(void* context, const void* initial_logits,
    int32_t position, int32_t max_tokens, const int64_t* eos, int32_t eos_count,
    void* final_logits, int64_t* output_ids, uint64_t* elapsed_ns,
    int64_t* routes, void* stream, GptDecoderEmit emit, void* user,
    GptDecoderReport* report);
GPT_DECODER_EXPORT int gpt_decoder_sample(void* context, const void* logits, int64_t* token,
    void* stream);
GPT_DECODER_EXPORT int gpt_decoder_cancel(void* context);
GPT_DECODER_EXPORT int gpt_decoder_destroy(void* context);
GPT_DECODER_EXPORT const char* gpt_decoder_last_error();
}
