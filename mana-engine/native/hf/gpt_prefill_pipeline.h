#pragma once
#include <stdint.h>

// Descriptor pointers are borrowed for one asynchronous submission. Encoded
// weight leases and all CUDA buffers must outlive the submitted stream work.
// Positions is a host int32 array of unique row * topk + rank destinations.
struct GptPrefillExpert {
    const void* gate_blocks;
    const void* gate_scales;
    const void* gate_bias;
    const void* down_blocks;
    const void* down_scales;
    const void* down_bias;
    const int32_t* positions;
    int32_t count;
    int32_t reserved;
};

#ifdef _WIN32
#define GPT_PREFILL_API extern "C" __declspec(dllexport)
#else
#define GPT_PREFILL_API extern "C"
#endif

GPT_PREFILL_API int hf_gpt_prefill_abi();
GPT_PREFILL_API int hf_gpt_prefill_create(int device, void** context);
GPT_PREFILL_API int hf_gpt_prefill_destroy(void* context);
GPT_PREFILL_API uint64_t hf_gpt_prefill_workspace_bytes(int rows, int hidden, int intermediate);
GPT_PREFILL_API int hf_gpt_prefill_submit(void* context, const void* hidden, void* ranked_output,
    const GptPrefillExpert* experts, int expert_count, int rows, int topk, int width,
    int intermediate, float limit, void* workspace, uint64_t workspace_bytes, void* stream);

// Projection-only interface for an independent same-GEMM-math eager control.
// rows==1 deliberately preserves quant.cu's original FP32 FMA/shuffle GEMV.
GPT_PREFILL_API int hf_gpt_prefill_project(void* context, const void* blocks,
    const void* scales, const void* bias, const void* input, void* output,
    int rows, int columns, int outputs, void* decoded_workspace,
    uint64_t decoded_workspace_bytes, void* stream);
