// Bounded original-MXFP4 prefill pipeline. No activation or weight requantization.
#include "gpt_prefill_pipeline.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cmath>
#include <new>

namespace {
using bf16 = __nv_bfloat16;
struct Context { int device; cublasHandle_t handle; };
constexpr int POSITION_TILE = 256;
struct Positions { int32_t values[POSITION_TILE]; };
uint64_t aligned(uint64_t bytes) { return (bytes + 255u) & ~uint64_t(255); }
int cuda_error(cudaError_t status) { return status == cudaSuccess ? 0 : 1000 + int(status); }
int blas_error(cublasStatus_t status) { return status == CUBLAS_STATUS_SUCCESS ? 0 : 2000 + int(status); }
int device_matches(Context* context) {
    if (!context) return -1;
    int device = -1;
    int result = cuda_error(cudaGetDevice(&device));
    return result ? result : (device == context->device ? 0 : -2);
}
bool geometry(int rows, int hidden, int intermediate) {
    return rows > 0 && rows <= 1024 && hidden > 0 && hidden <= 65536 && hidden % 32 == 0
        && intermediate > 0 && intermediate <= 65536 && intermediate % 32 == 0;
}
__device__ __forceinline__ float rounded(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}
// Same original E2M1/E8M0 construction as quant.cu, including exponent 0/255.
__device__ __forceinline__ float weight(const uint8_t* blocks, const uint8_t* scales,
        int row, int column, int columns) {
    unsigned byte = blocks[(int64_t)row * (columns / 2) + column / 2];
    unsigned code = (byte >> ((column & 1) * 4)) & 15;
    unsigned exponent = scales[(int64_t)row * (columns / 32) + column / 32];
    unsigned magnitude = code & 7;
    float value = magnitude < 2 ? float(magnitude) * .5f
        : __uint_as_float(((126 + (magnitude >> 1)) << 23) | ((magnitude & 1) << 22));
    value = __uint_as_float(__float_as_uint(value) | ((code & 8) << 28));
    float scale = __uint_as_float(exponent ? exponent << 23 : 0x00400000u);
    return exponent == 255 ? NAN : value * scale;
}
__global__ void decode(const uint8_t* blocks, const uint8_t* scales, bf16* decoded,
        int outputs, int columns) {
    int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < (int64_t)outputs * columns)
        decoded[index] = __float2bfloat16_rn(weight(blocks, scales,
            int(index / columns), int(index % columns), columns));
}
__global__ void gemv(const uint8_t* blocks, const uint8_t* scales, const bf16* input,
        bf16* output, int outputs, int columns) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= outputs) return;
    float sum = 0.f;
    for (int column = lane; column < columns; column += 32)
        sum = fmaf(weight(blocks, scales, row, column, columns), __bfloat162float(input[column]), sum);
    for (int distance = 16; distance; distance >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, distance);
    if (!lane) output[row] = __float2bfloat16_rn(sum);
}
__global__ void bias_add(bf16* output, const bf16* bias, int count, int width) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) output[index] = __float2bfloat16_rn(
        __fadd_rn(__bfloat162float(output[index]), __bfloat162float(bias[index % width])));
}
__global__ void gather(const bf16* input, bf16* selected, Positions positions,
        int count, int begin, int topk, int width) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count * width) return;
    int local_row = index / width, column = index % width;
    selected[(int64_t)(begin + local_row) * width + column] =
        input[(int64_t)(positions.values[local_row] / topk) * width + column];
}
__global__ void scatter(const bf16* result, bf16* output, Positions positions,
        int count, int begin, int width) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count * width) return;
    int local_row = index / width, column = index % width;
    output[(int64_t)positions.values[local_row] * width + column] =
        result[(int64_t)(begin + local_row) * width + column];
}
__global__ void activation(const bf16* gate_up, bf16* output, int count, float limit) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    // TensorIterator casts clamp's scalar bound to the BF16 operand dtype.
    limit = rounded(limit);
    float gate = __bfloat162float(gate_up[index * 2]);
    float up = __bfloat162float(gate_up[index * 2 + 1]);
    if (gate > limit) gate = limit;
    if (up > limit) up = limit;
    if (up < -limit) up = -limit;
    float scaled = rounded(__fmul_rn(gate, 1.702f));
    float sigmoid = rounded(1.f / (1.f + expf(-scaled)));
    float silu = rounded(__fmul_rn(gate, sigmoid));
    float shifted = rounded(__fadd_rn(up, 1.f));
    output[index] = __float2bfloat16_rn(__fmul_rn(silu, shifted));
}
int project(Context* context, const void* blocks, const void* scales, const void* bias,
        const void* input, void* output, int rows, int columns, int outputs,
        void* decoded, uint64_t bytes, cudaStream_t stream) {
    if (!blocks || !scales || !input || !output || rows < 1 || rows > 1024
            || columns <= 0 || columns > 65536 || columns % 32 || outputs <= 0 || outputs > 131072)
        return -1;
    if (rows == 1) {
        gemv<<<(outputs + 3) / 4, 128, 0, stream>>>((const uint8_t*)blocks,
            (const uint8_t*)scales, (const bf16*)input, (bf16*)output, outputs, columns);
    } else {
        if (!decoded || bytes < uint64_t(outputs) * columns * 2) return -3;
        decode<<<int((uint64_t(outputs) * columns + 255) / 256), 256, 0, stream>>>(
            (const uint8_t*)blocks, (const uint8_t*)scales, (bf16*)decoded, outputs, columns);
        int status = cuda_error(cudaGetLastError());
        if (status) return status;
        float alpha = 1.f, beta = 0.f;
        // Row-major Y = X * W^T is column-major Y^T = W * X^T. FP32
        // accumulation, BF16 output, and a separate BF16 bias boundary.
        status = blas_error(cublasGemmEx(context->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            outputs, rows, columns, &alpha, decoded, CUDA_R_16BF, columns,
            input, CUDA_R_16BF, columns, &beta, output, CUDA_R_16BF, outputs,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (status) return status;
    }
    int status = cuda_error(cudaGetLastError());
    if (status) return status;
    if (bias) bias_add<<<(rows * outputs + 255) / 256, 256, 0, stream>>>(
        (bf16*)output, (const bf16*)bias, rows * outputs, outputs);
    return cuda_error(cudaGetLastError());
}
}

GPT_PREFILL_API int hf_gpt_prefill_abi() { return 1; }
GPT_PREFILL_API uint64_t hf_gpt_prefill_workspace_bytes(int rows, int hidden, int intermediate) {
    if (!geometry(rows, hidden, intermediate)) return 0;
    return aligned(uint64_t(2) * intermediate * hidden * 2)
        + aligned(uint64_t(rows) * hidden * 2) * 2
        + aligned(uint64_t(rows) * intermediate * 2 * 2)
        + aligned(uint64_t(rows) * intermediate * 2);
}
GPT_PREFILL_API int hf_gpt_prefill_create(int device, void** result) {
    if (!result) return -1;
    *result = nullptr;
    int current = -1;
    int status = cuda_error(cudaGetDevice(&current));
    if (status) return status;
    if (current != device) return -2;
    auto context = new(std::nothrow) Context{device, nullptr};
    if (!context) return -4;
    status = blas_error(cublasCreate(&context->handle));
    if (!status) status = blas_error(cublasSetMathMode(context->handle, CUBLAS_DEFAULT_MATH));
    if (status) {
        if (context->handle) cublasDestroy(context->handle);
        delete context;
        return status;
    }
    *result = context;
    return 0;
}
GPT_PREFILL_API int hf_gpt_prefill_destroy(void* pointer) {
    auto context = (Context*)pointer;
    if (!context) return 0;
    int status = device_matches(context);
    if (status) return status;
    status = blas_error(cublasDestroy(context->handle));
    if (!status) delete context;
    return status;
}
GPT_PREFILL_API int hf_gpt_prefill_project(void* pointer, const void* blocks,
        const void* scales, const void* bias, const void* input, void* output,
        int rows, int columns, int outputs, void* decoded, uint64_t bytes, void* stream) {
    auto context = (Context*)pointer;
    int status = device_matches(context);
    if (status) return status;
    status = blas_error(cublasSetStream(context->handle, (cudaStream_t)stream));
    if (status) return status;
    return project(context, blocks, scales, bias, input, output, rows, columns, outputs,
        decoded, bytes, (cudaStream_t)stream);
}
GPT_PREFILL_API int hf_gpt_prefill_submit(void* pointer, const void* hidden, void* output,
        const GptPrefillExpert* experts, int expert_count, int rows, int topk, int width,
        int intermediate, float limit, void* workspace, uint64_t bytes, void* raw_stream) {
    auto context = (Context*)pointer;
    int status = device_matches(context);
    if (status) return status;
    uint64_t required = hf_gpt_prefill_workspace_bytes(rows, width, intermediate);
    if (!hidden || !output || !experts || expert_count < 1 || expert_count > 16
            || !required || topk < 1 || topk > 16 || !std::isfinite(limit) || limit <= 0.f)
        return -1;
    if (!workspace || bytes < required) return -3;
    // Validate the whole batch before enqueuing any work. Python validates
    // uniqueness and exhaustive route coverage across the layer.
    for (int expert = 0; expert < expert_count; ++expert) {
        const auto& item = experts[expert];
        if (!item.gate_blocks || !item.gate_scales || !item.down_blocks || !item.down_scales
                || !item.positions || item.count < 1 || item.count > rows || item.reserved) return -1;
        for (int index = 0; index < item.count; ++index)
            if (item.positions[index] < 0 || item.positions[index] >= rows * topk) return -1;
    }
    auto stream = (cudaStream_t)raw_stream;
    status = blas_error(cublasSetStream(context->handle, stream));
    if (status) return status;
    auto decoded = (bf16*)workspace;
    uint64_t decoded_bytes = aligned(uint64_t(2) * intermediate * width * 2);
    auto selected = (bf16*)((uint8_t*)decoded + decoded_bytes);
    auto projected = (bf16*)((uint8_t*)selected + aligned(uint64_t(rows) * width * 2));
    auto activated = (bf16*)((uint8_t*)projected + aligned(uint64_t(rows) * intermediate * 4));
    auto result = (bf16*)((uint8_t*)activated + aligned(uint64_t(rows) * intermediate * 2));
    for (int expert = 0; expert < expert_count; ++expert) {
        const auto& item = experts[expert];
        for (int begin = 0; begin < item.count; begin += POSITION_TILE) {
            int count = item.count - begin;
            if (count > POSITION_TILE) count = POSITION_TILE;
            Positions positions{};
            for (int index = 0; index < count; ++index) positions.values[index] = item.positions[begin + index];
            gather<<<(count * width + 255) / 256, 256, 0, stream>>>(
                (const bf16*)hidden, selected, positions, count, begin, topk, width);
        }
        status = cuda_error(cudaGetLastError());
        if (status) return status;
        status = project(context, item.gate_blocks, item.gate_scales, item.gate_bias,
            selected, projected, item.count, width, 2 * intermediate, decoded, decoded_bytes, stream);
        if (status) return status;
        activation<<<(item.count * intermediate + 255) / 256, 256, 0, stream>>>(
            projected, activated, item.count * intermediate, limit);
        status = cuda_error(cudaGetLastError());
        if (status) return status;
        status = project(context, item.down_blocks, item.down_scales, item.down_bias,
            activated, result, item.count, intermediate, width, decoded, decoded_bytes, stream);
        if (status) return status;
        for (int begin = 0; begin < item.count; begin += POSITION_TILE) {
            int count = item.count - begin;
            if (count > POSITION_TILE) count = POSITION_TILE;
            Positions positions{};
            for (int index = 0; index < count; ++index) positions.values[index] = item.positions[begin + index];
            scatter<<<(count * width + 255) / 256, 256, 0, stream>>>(
                result, (bf16*)output, positions, count, begin, width);
        }
        status = cuda_error(cudaGetLastError());
        if (status) return status;
    }
    return 0;
}
