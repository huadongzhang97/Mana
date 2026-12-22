// Research-only, capturable single-token GPT-OSS CUDA primitives.
// No ATen, allocation, host callback, host state read, or synchronization.
#include "gpt_graph_kernels.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <limits>

namespace {
using BF = __nv_bfloat16;
constexpr int CHUNK = GPT_GRAPH_ATTENTION_CHUNK;
constexpr int THREADS = 128;
constexpr int WARPS = THREADS / 32;
constexpr int MAX_DIM = 256;

bool dim_ok(int d) { return d >= 2 && d <= MAX_DIM && !(d & 1); }
bool aligned(const void* p, uintptr_t n) {
    return p && (reinterpret_cast<uintptr_t>(p) % n == 0);
}
bool state_ok(const int64_t* state, int32_t* status) {
    return aligned(state, 8) && aligned(status, 4);
}
uint64_t chunks_for(int context) { return (uint64_t(context) + CHUNK - 1) / CHUNK; }
uint64_t splits_for(int context) {
    const uint64_t chunks = chunks_for(context);
    return chunks < GPT_GRAPH_ATTENTION_MAX_SPLITS ? chunks : GPT_GRAPH_ATTENTION_MAX_SPLITS;
}
bool mul_ok(uint64_t a, uint64_t b, uint64_t& result) {
    if (b && a > std::numeric_limits<uint64_t>::max() / b) return false;
    result = a * b;
    return true;
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ int64_t visible_begin(int64_t pos, int window) {
    return window > 0 && pos >= window ? pos - window + 1 : 0;
}

__global__ void gather_phase(const BF* embedding, const BF* cos, const BF* sin,
    const int64_t* state, BF* x, BF* co, BF* si,
    int vocab, int hidden, int d, int context, int32_t* status) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t token = state[0], pos = state[1];
    const bool good_token = token >= 0 && token < vocab;
    const bool good_pos = pos >= 0 && pos < context;
    if (i == 0) *status = (good_token ? 0 : GPT_GRAPH_BAD_TOKEN)
        | (good_pos ? 0 : GPT_GRAPH_BAD_POSITION);
    const bool good = good_token && good_pos;
    if (i < uint64_t(hidden)) x[i] = good ? embedding[token * hidden + i] : __float2bfloat16_rn(0.f);
    if (i < uint64_t(d / 2)) {
        co[i] = good ? cos[pos * (d / 2) + i] : __float2bfloat16_rn(0.f);
        si[i] = good ? sin[pos * (d / 2) + i] : __float2bfloat16_rn(0.f);
    }
}

__global__ void write_kv(const BF* k, const BF* v, BF* kv, const int64_t* state,
    int kv_heads, int d, int context, int32_t* status) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pos = state[1];
    if (pos < 0 || pos >= context) {
        if (i == 0) atomicOr(reinterpret_cast<int*>(status), GPT_GRAPH_BAD_POSITION);
        return;
    }
    const uint64_t width = uint64_t(kv_heads) * d;
    if (i < width) {
        kv[uint64_t(pos) * width + i] = k[i];
        kv[(uint64_t(context) + uint64_t(pos)) * width + i] = v[i];
    }
}

// Each block handles one query head and a stride of 128-position chunks.
// The fixed grid has <=16 blocks/head, even for a 128K capacity and 1-token
// active prefix. Device state determines its actual loop end. Four warps
// accumulate disjoint interleaved rows using stable FP32 online softmax.
// A lane holds dimensions lane+32*j. No repeated KV-head expansion. Merge
// four warp summaries into one fixed-size caller-owned split-K workspace row.
// D=64 specializes the actual model; D=0 handles the documented even 2..256.
template<int D> __global__ void attention_partials(const BF* q, const BF* kv,
    const int64_t* state, float* scratch, int heads, int kv_heads,
    int runtime_d, int context, int window, int32_t* status) {
    constexpr int VECTORS = (D ? D : MAX_DIM) / 32;
    const int d = D ? D : runtime_d;
    const int head = blockIdx.y, split = blockIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int64_t pos = state[1];
    if (pos < 0 || pos >= context) {
        if (head == 0 && split == 0 && threadIdx.x == 0)
            atomicOr(reinterpret_cast<int*>(status), GPT_GRAPH_BAD_POSITION);
        return;
    }
    const int64_t first = visible_begin(pos, window);
    if (first + int64_t(split) * CHUNK > pos) {
        float* dst = scratch + (uint64_t(head) * gridDim.x + split) * (d + 2);
        if (threadIdx.x == 0) { dst[0] = -CUDART_INF_F; dst[1] = 0.f; }
        for (int col = threadIdx.x; col < d; col += THREADS) dst[2 + col] = 0.f;
        return;
    }
    const int kv_head = head / (heads / kv_heads);
    const uint64_t width = uint64_t(kv_heads) * d;
    const uint64_t value_base = uint64_t(context) * width;
    const float scale = 1.f / sqrtf(float(d));
    float query[VECTORS], accum[VECTORS];
    #pragma unroll
    for (int j = 0; j < VECTORS; ++j) {
        const int col = lane + j * 32;
        query[j] = col < d ? __bfloat162float(q[uint64_t(head) * d + col]) : 0.f;
        accum[j] = 0.f;
    }
    float maximum = -CUDART_INF_F, denominator = 0.f;
    for (int64_t begin = first + int64_t(split) * CHUNK;
         begin <= pos; begin += int64_t(gridDim.x) * CHUNK) {
      const int64_t end = pos + 1 < begin + CHUNK ? pos + 1 : begin + CHUNK;
      for (int64_t row = begin + warp; row < end; row += WARPS) {
        const uint64_t base = uint64_t(row) * width + uint64_t(kv_head) * d;
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < VECTORS; ++j) {
            const int col = lane + j * 32;
            if (col < d) dot = fmaf(query[j], __bfloat162float(kv[base + col]), dot);
        }
        const float score = warp_sum(dot) * scale;
        const float next_max = fmaxf(maximum, score);
        const float rescale = expf(maximum - next_max);
        const float probability = expf(score - next_max);
        denominator = denominator * rescale + probability;
        #pragma unroll
        for (int j = 0; j < VECTORS; ++j) {
            const int col = lane + j * 32;
            if (col < d) accum[j] = fmaf(probability,
                __bfloat162float(kv[value_base + base + col]), accum[j] * rescale);
        }
        maximum = next_max;
      }
    }
    __shared__ float warp_m[WARPS], warp_s[WARPS];
    __shared__ float warp_v[WARPS][D ? D : MAX_DIM];
    if (lane == 0) { warp_m[warp] = maximum; warp_s[warp] = denominator; }
    #pragma unroll
    for (int j = 0; j < VECTORS; ++j) {
        const int col = lane + j * 32;
        if (col < d) warp_v[warp][col] = accum[j];
    }
    __syncthreads();
    float merged_max = -CUDART_INF_F;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) merged_max = fmaxf(merged_max, warp_m[w]);
    float weights[WARPS], merged_sum = 0.f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        weights[w] = warp_s[w] > 0.f ? expf(warp_m[w] - merged_max) : 0.f;
        merged_sum += warp_s[w] * weights[w];
    }
    // Inactive splits explicitly publish (-inf,0,zero-vector), preventing
    // stale partials when graph replay moves from long to short prefixes.
    float* dst = scratch + (uint64_t(head) * gridDim.x + split) * (d + 2);
    if (threadIdx.x == 0) { dst[0] = merged_max; dst[1] = merged_sum; }
    for (int col = threadIdx.x; col < d; col += THREADS) {
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) sum = fmaf(warp_v[w][col], weights[w], sum);
        dst[2 + col] = sum;
    }
}

// Reduce the fixed, capped split summaries. Crucially preserve production BF16
// unsunk-attention boundary BEFORE the sink correction. LSE remains FP32:
//   unsunk_bf16 = round_bf16(sum exp(score-m)*V / sum exp(score-m))
//   LSE = m + log(sum exp(score-m))
//   out = round_bf16(float(unsunk_bf16) * sigmoid(LSE - float(sink_bf16)))
// This is algebraically a zero-value sink, but not bitwise identical to
// CUTLASS efficient attention: warp/split reduction and FMA order differ.
template<int D> __global__ void attention_merge(const float* scratch,
    const BF* sinks, const int64_t* state, BF* out, BF* unsunk, float* lse,
    int runtime_d, int context, int window, int32_t* status) {
    const int d = D ? D : runtime_d;
    const int head = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int64_t pos = state[1];
    if (pos < 0 || pos >= context) {
        if (head == 0 && tid == 0) atomicOr(reinterpret_cast<int*>(status), GPT_GRAPH_BAD_POSITION);
        for (int col = tid; col < d; col += THREADS) {
            out[uint64_t(head) * d + col] = __float2bfloat16_rn(0.f);
            if (unsunk) unsunk[uint64_t(head) * d + col] = __float2bfloat16_rn(0.f);
        }
        if (tid == 0 && lse) lse[head] = -CUDART_INF_F;
        return;
    }
    const int capacity = window > 0 && window < context ? window : context;
    const uint64_t chunks = (uint64_t(capacity) + CHUNK - 1) / CHUNK;
    const int splits = int(chunks < GPT_GRAPH_ATTENTION_MAX_SPLITS ? chunks : GPT_GRAPH_ATTENTION_MAX_SPLITS);
    const float* base = scratch + uint64_t(head) * splits * (d + 2);
    __shared__ float reduction[WARPS], maximum, denominator, final_lse;
    float local = -CUDART_INF_F;
    for (int tile = tid; tile < splits; tile += THREADS)
        local = fmaxf(local, base[uint64_t(tile) * (d + 2)]);
    local = warp_max(local);
    if (lane == 0) reduction[warp] = local;
    __syncthreads();
    if (tid == 0) {
        maximum = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) maximum = fmaxf(maximum, reduction[w]);
    }
    __syncthreads();
    local = 0.f;
    for (int tile = tid; tile < splits; tile += THREADS) {
        const float* part = base + uint64_t(tile) * (d + 2);
        local = fmaf(part[1], expf(part[0] - maximum), local);
    }
    local = warp_sum(local);
    if (lane == 0) reduction[warp] = local;
    __syncthreads();
    if (tid == 0) {
        denominator = 0.f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) denominator += reduction[w];
        final_lse = maximum + logf(denominator);
        if (lse) lse[head] = final_lse;
    }
    __syncthreads();
    const float retain = 1.f / (1.f + expf(__bfloat162float(sinks[head]) - final_lse));
    for (int col = tid; col < d; col += THREADS) {
        float sum = 0.f;
        for (int tile = 0; tile < splits; ++tile) {
            const float* part = base + uint64_t(tile) * (d + 2);
            sum = fmaf(part[2 + col], expf(part[0] - maximum), sum);
        }
        const BF ordinary = __float2bfloat16_rn(sum / denominator);
        if (unsunk) unsunk[uint64_t(head) * d + col] = ordinary;
        out[uint64_t(head) * d + col] = __float2bfloat16_rn(__bfloat162float(ordinary) * retain);
    }
}
} // namespace

extern "C" GPT_GRAPH_EXPORT int gpt_graph_kernels_abi() { return 1; }

extern "C" GPT_GRAPH_EXPORT uint64_t gpt_graph_attention_workspace_bytes(
    int32_t heads, int32_t d, int32_t context) {
    if (heads < 1 || heads > 65535 || !dim_ok(d) || context < 1) return 0;
    uint64_t bytes = 0;
    if (!mul_ok(heads, splits_for(context), bytes)
        || !mul_ok(bytes, uint64_t(d) + 2, bytes)
        || !mul_ok(bytes, sizeof(float), bytes)
        || bytes > uint64_t(std::numeric_limits<size_t>::max())) return 0;
    return bytes;
}

extern "C" GPT_GRAPH_EXPORT int gpt_graph_embed_phase(const void* embedding,
    const void* cos, const void* sin, const int64_t* state, void* x,
    void* co, void* si, int32_t vocab, int32_t hidden, int32_t d,
    int32_t context, int32_t* status, void* stream) {
    if (!aligned(embedding, 2) || !aligned(cos, 2) || !aligned(sin, 2)
        || !aligned(x, 2) || !aligned(co, 2) || !aligned(si, 2)
        || !state_ok(state, status) || vocab < 1 || hidden < 1
        || !dim_ok(d) || context < 1) return int(cudaErrorInvalidValue);
    const uint64_t count = hidden > d / 2 ? hidden : d / 2;
    gather_phase<<<unsigned((count + 255) / 256), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const BF*>(embedding), static_cast<const BF*>(cos), static_cast<const BF*>(sin),
        state, static_cast<BF*>(x), static_cast<BF*>(co), static_cast<BF*>(si),
        vocab, hidden, d, context, status);
    return int(cudaGetLastError());
}

extern "C" GPT_GRAPH_EXPORT int gpt_graph_kv_write(const void* k, const void* v,
    void* kv, const int64_t* state, int32_t kv_heads, int32_t d,
    int32_t context, int32_t* status, void* stream) {
    if (!aligned(k, 2) || !aligned(v, 2) || !aligned(kv, 2)
        || !state_ok(state, status) || kv_heads < 1 || kv_heads > 65535
        || !dim_ok(d) || context < 1) return int(cudaErrorInvalidValue);
    const uint64_t count = uint64_t(kv_heads) * d;
    write_kv<<<unsigned((count + 255) / 256), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const BF*>(k), static_cast<const BF*>(v), static_cast<BF*>(kv),
        state, kv_heads, d, context, status);
    return int(cudaGetLastError());
}

extern "C" GPT_GRAPH_EXPORT int gpt_graph_attention(const void* q, const void* kv,
    const void* sinks, const int64_t* state, void* scratch, void* out,
    void* unsunk, void* lse, int32_t heads, int32_t kv_heads,
    int32_t d, int32_t context, int32_t window, uint64_t workspace_bytes,
    int32_t* status, void* stream) {
    const uint64_t required = gpt_graph_attention_workspace_bytes(heads, d, context);
    if (!required || workspace_bytes < required || !aligned(q, 2) || !aligned(kv, 2)
        || !aligned(sinks, 2) || !aligned(scratch, 4) || !aligned(out, 2)
        || (unsunk && !aligned(unsunk, 2)) || (lse && !aligned(lse, 4))
        || !state_ok(state, status) || kv_heads < 1 || kv_heads > heads
        || heads % kv_heads || window < 0) return int(cudaErrorInvalidValue);
    const int capacity = window > 0 && window < context ? window : context;
    const dim3 grid(unsigned(splits_for(capacity)), unsigned(heads));
    const auto s = reinterpret_cast<cudaStream_t>(stream);
    if (d == 64) attention_partials<64><<<grid, THREADS, 0, s>>>(static_cast<const BF*>(q),
        static_cast<const BF*>(kv), state, static_cast<float*>(scratch), heads, kv_heads,
        d, context, window, status);
    else attention_partials<0><<<grid, THREADS, 0, s>>>(static_cast<const BF*>(q),
        static_cast<const BF*>(kv), state, static_cast<float*>(scratch), heads, kv_heads,
        d, context, window, status);
    auto code = cudaGetLastError();
    if (code != cudaSuccess) return int(code);
    if (d == 64) attention_merge<64><<<heads, THREADS, 0, s>>>(static_cast<const float*>(scratch),
        static_cast<const BF*>(sinks), state, static_cast<BF*>(out), static_cast<BF*>(unsunk),
        static_cast<float*>(lse), d, context, window, status);
    else attention_merge<0><<<heads, THREADS, 0, s>>>(static_cast<const float*>(scratch),
        static_cast<const BF*>(sinks), state, static_cast<BF*>(out), static_cast<BF*>(unsunk),
        static_cast<float*>(lse), d, context, window, status);
    return int(cudaGetLastError());
}
