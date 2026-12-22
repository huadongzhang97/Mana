// Graph-capturable GPT-OSS expert dispatch. The original MXFP4/BF16 math is
// shared with quant.cu; this bridge changes only addressing and scheduling.
// This is a separate DLL and does not replace the existing HF quant operators.
#include "quant.cu"
#include "gpt_service.h"
#include "gpt_service.cpp"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>
#include <cuda.h>
#include <cuda/atomic>

namespace hf_gpt_native {

using SystemFlag = cuda::atomic<uint32_t, cuda::thread_scope_system>;
struct alignas(64) PollSignals {
    SystemFlag ready{0};
    uint8_t ready_padding[60]{};
    SystemFlag done{0};
    uint8_t done_padding[60]{};
};
static_assert(sizeof(SystemFlag) == 4, "doorbell flags must be aligned 32-bit stores");
using StreamValue32 = CUresult (CUDAAPI*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);

// Device descriptors are [layer, expert, gate/up/down, weight/scale/bias].
// Missing GPU experts have an all-zero descriptor. Top-k rank, not expert ID,
// selects output rows, retaining the adapter's original BF16 bmm ordering.
__device__ __forceinline__ const uint64_t* descriptor(
        const uint64_t* table, const int64_t* ids, int rank, int layer, int experts) {
    const int64_t expert = ids[rank];
    if (expert < 0 || expert >= experts) return nullptr;
    const uint64_t* entry = table + ((int64_t)layer * experts + expert) * 9;
    return entry[0] ? entry : nullptr;
}

__global__ void publish(const uint16_t* input, const int64_t* ids,
        uint16_t* mapped_input, int64_t* mapped_ids, int hidden, int topk) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < hidden) mapped_input[index] = input[index];
    if (index < topk) mapped_ids[index] = ids[index];
    // The following recorded event/host node orders all publisher blocks.
    // This fence also makes the intended host-memory visibility explicit.
    __threadfence_system();
}

__global__ void gated(const uint64_t* table, const int64_t* ids,
        const __nv_bfloat16* input, __nv_bfloat16* activated,
        int layer, int experts, int hidden, int intermediate, float limit) {
    const int rank = blockIdx.y;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= intermediate) return;
    const uint64_t* entry = descriptor(table, ids, rank, layer, experts);
    if (!entry) return;
    const auto gate_w = reinterpret_cast<const uint8_t*>(entry[0]);
    const auto gate_s = reinterpret_cast<const void*>(entry[1]);
    const auto gate_b = reinterpret_cast<const __nv_bfloat16*>(entry[2]);
    const auto up_w = reinterpret_cast<const uint8_t*>(entry[3]);
    const auto up_s = reinterpret_cast<const void*>(entry[4]);
    const auto up_b = reinterpret_cast<const __nv_bfloat16*>(entry[5]);
    const int gate_row = 2 * row, up_row = 2 * row + 1;
    float gate_sum = 0.f, up_sum = 0.f;
    for (int c = lane; c < hidden; c += 32) {
        const float value = __bfloat162float(input[c]);
        gate_sum = fmaf(decode<4>(gate_w, gate_s, gate_row, c, hidden), value, gate_sum);
        up_sum = fmaf(decode<4>(up_w, up_s, up_row, c, hidden), value, up_sum);
    }
    for (int distance = 16; distance; distance >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffff, gate_sum, distance);
        up_sum += __shfl_down_sync(0xffffffff, up_sum, distance);
    }
    if (lane == 0) {
        float g = bf16_round(gate_sum), u = bf16_round(up_sum);
        if (gate_b) g = bf16_round(__fadd_rn(g, __bfloat162float(gate_b[gate_row])));
        if (up_b) u = bf16_round(__fadd_rn(u, __bfloat162float(up_b[up_row])));
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
        const float scaled = bf16_round(__fmul_rn(g, 1.702f));
        const float sigmoid = bf16_round(1.f / (1.f + expf(-scaled)));
        const float value = bf16_round(__fmul_rn(g, sigmoid));
        const float shifted = bf16_round(__fadd_rn(u, 1.f));
        activated[(int64_t)rank * intermediate + row] =
            __float2bfloat16_rn(__fmul_rn(value, shifted));
    }
}

__global__ void down(const uint64_t* table, const int64_t* ids,
        const __nv_bfloat16* activated, __nv_bfloat16* output,
        int layer, int experts, int hidden, int intermediate) {
    const int rank = blockIdx.y;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= hidden) return;
    const uint64_t* entry = descriptor(table, ids, rank, layer, experts);
    if (!entry) return;
    const auto weight = reinterpret_cast<const uint8_t*>(entry[6]);
    const auto scale = reinterpret_cast<const void*>(entry[7]);
    const auto bias = reinterpret_cast<const __nv_bfloat16*>(entry[8]);
    const auto input = activated + (int64_t)rank * intermediate;
    float sum = 0.f;
    for (int c = lane; c < intermediate; c += 32)
        sum = fmaf(decode<4>(weight, scale, row, c, intermediate), __bfloat162float(input[c]), sum);
    for (int distance = 16; distance; distance >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, distance);
    if (lane == 0) {
        __nv_bfloat16 rounded = __float2bfloat16_rn(sum);
        if (bias) rounded = __float2bfloat16_rn(
            __fadd_rn(__bfloat162float(rounded), __bfloat162float(bias[row])));
        output[(int64_t)rank * hidden + row] = rounded;
    }
}

__global__ void merge(const uint64_t* table, const int64_t* ids,
        const uint16_t* gpu_output, const volatile uint16_t* mapped_cpu_output,
        uint16_t* output, int layer, int experts, int hidden, int topk,
        PollSignals* signals) {
    // The stream wait removes scheduling stalls without occupying an SM. This
    // single acquire per CTA supplies an explicit CUDA C++ happens-before edge
    // from the CPU's release-store to the mapped result loads below. The block
    // barrier shares that visibility with all result-copy threads.
    if (signals) {
        // The preceding driver wait already observed 1. Confirm the value
        // through the C++ acquire operation itself, so its release/acquire
        // edge cannot be inferred from an ignored potentially older load.
        // Normally this passes immediately; long waits use stream memops.
        if (threadIdx.x == 0)
            while (signals->done.load(cuda::memory_order_acquire) != 1) {}
        __syncthreads();
    }
    const int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (int64_t)topk * hidden) return;
    const int rank = int(index / hidden);
    // Select the original bits instead of adding GPU and zero-filled CPU rows:
    // an addition could change negative zero or NaN payloads.
    output[index] = descriptor(table, ids, rank, layer, experts)
        ? gpu_output[index] : mapped_cpu_output[index];
}

struct Context;
struct LayerBuffers {
    Context* owner = nullptr;
    int layer = 0;
    uint16_t* host_input = nullptr;
    uint16_t* device_input = nullptr;
    int64_t* host_ids = nullptr;
    int64_t* device_ids = nullptr;
    uint16_t* host_output = nullptr;
    uint16_t* device_output = nullptr;
    PollSignals* host_signals = nullptr;
    PollSignals* device_signals = nullptr;
    bool signals_constructed = false;
    cudaEvent_t published = nullptr;
    cudaEvent_t done = nullptr;
};

struct Context {
    int device = -1;
    int layers = 0, experts = 0, hidden = 0, intermediate = 0, topk = 0;
    float limit = 7.f;
    GptService* service = nullptr;
    cudaStream_t branch = nullptr;
    uint64_t* device_table = nullptr;
    size_t table_bytes = 0;
    std::vector<LayerBuffers> buffers;
    std::atomic<int> callback_error{0};
    int cpu_handoff = 0;  // 0: persistent worker; 1: direct host-node execution
    std::atomic<uint64_t> worker_callbacks{0}, direct_callbacks{0};
    std::atomic<uint64_t> poll_jobs{0};
    StreamValue32 write_value = nullptr, wait_value = nullptr;
    bool topology_locked = false;
    bool active = false;
    bool tables_ready = false;
    bool enqueue_failed = false;
    bool supply_optimized = []{const char* s=std::getenv("MANA_ENGINE_HF_SUPPLY");return !s||std::strcmp(s,"0")!=0;}();
};

thread_local char error_text[512] = {};

static int fail(const char* operation, const char* detail, int code = -1) noexcept {
    std::snprintf(error_text, sizeof(error_text), "%s: %s", operation, detail);
    return code ? code : -1;
}

static int cuda_failure(const char* operation, cudaError_t code) noexcept {
    return fail(operation, cudaGetErrorString(code), int(code));
}

static int service_failure(const char* operation, int code) noexcept {
    char detail[80];
    std::snprintf(detail, sizeof(detail), "CPU service API error %d", code);
    return fail(operation, detail, 10000 + code);
}

static int enqueue_failure(Context* context, const char* operation, cudaError_t code) noexcept {
    context->enqueue_failed = true;
    return cuda_failure(operation, code);
}

struct DeviceScope {
    int previous = -1;
    bool changed = false;
    cudaError_t status;
    explicit DeviceScope(int target) : status(cudaGetDevice(&previous)) {
        if (status == cudaSuccess && previous != target) {
            status = cudaSetDevice(target);
            changed = status == cudaSuccess;
        }
    }
    ~DeviceScope() { if (changed) (void)cudaSetDevice(previous); }
};

static cudaError_t allocate_mapped(size_t bytes, void** host, void** device) {
    cudaError_t result = cudaHostAlloc(host, bytes, cudaHostAllocMapped);
    if (result != cudaSuccess) return result;
    std::memset(*host, 0, bytes);
    return cudaHostGetDevicePointer(device, *host, 0);
}

// Called only after device work has drained (or before any work was enqueued).
// Capture/graph owners must destroy their graphs before releasing this context:
// captured host nodes keep raw LayerBuffers pointers, not ownership references.
static cudaError_t release(Context* context, bool* deleted = nullptr) noexcept {
    if (deleted) *deleted = false;
    if (!context) {
        if (deleted) *deleted = true;
        return cudaSuccess;
    }
    if (context->service) {
        // A failed CPU drain retains its poll_owner pointer. It is unsafe to
        // free Context or mapped buffers until service deletion is confirmed.
        if (gpt_service_destroy(context->service) != 0) return cudaErrorUnknown;
        context->service = nullptr;
    }
    cudaError_t first = cudaSuccess;
    const auto check = [&first](cudaError_t value) {
        if (first == cudaSuccess && value != cudaSuccess) first = value;
    };
    for (auto& layer : context->buffers) {
        if (layer.published) check(cudaEventDestroy(layer.published));
        if (layer.done) check(cudaEventDestroy(layer.done));
        if (layer.host_input) check(cudaFreeHost(layer.host_input));
        if (layer.host_ids) check(cudaFreeHost(layer.host_ids));
        if (layer.host_output) check(cudaFreeHost(layer.host_output));
        if (layer.host_signals) {
            if (layer.signals_constructed) layer.host_signals->~PollSignals();
            check(cudaFreeHost(layer.host_signals));
        }
    }
    if (context->branch) check(cudaStreamDestroy(context->branch));
    if (context->device_table) check(cudaFree(context->device_table));
    delete context;
    if (deleted) *deleted = true;
    return first;
}

static void CUDART_CB run_cpu(void* opaque) noexcept {
    auto* layer = static_cast<LayerBuffers*>(opaque);
    Context* context = layer->owner;
    int code = 0;
    try {
        if (context->cpu_handoff == 1) {
            context->direct_callbacks.fetch_add(1, std::memory_order_relaxed);
            code = gpt_service_submit_direct(context->service, layer->layer,
                layer->host_ids, layer->host_input, layer->host_output);
        } else {
            context->worker_callbacks.fetch_add(1, std::memory_order_relaxed);
            code = gpt_service_submit(context->service, layer->layer,
                layer->host_ids, layer->host_input, layer->host_output);
        }
    } catch (...) {
        code = 3;
    }
    if (code) {
        std::memset(layer->host_output, 0,
            (size_t)context->topk * context->hidden * sizeof(uint16_t));
        int expected = 0;
        (void)context->callback_error.compare_exchange_strong(expected, code);
    }
    // Host-node completion, the branch event, and main's join order the mapped
    // result before merge. There is no GPU spin loop and no CUDA call here.
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

static int poll_job(void* opaque, GptServicePollJob* job) noexcept {
    auto* context = static_cast<Context*>(opaque);
    if(context->supply_optimized){
        // The private branch serializes publication and completion. Its single
        // mailbox names the layer, including arbitrary SSD continuation layers.
        auto next=context->buffers[0].host_signals->ready.load(cuda::memory_order_acquire);
        if(next<1||next>unsigned(context->layers))return 0;
        auto& layer=context->buffers[next-1];
        if(layer.host_signals->done.load(cuda::memory_order_relaxed)!=0)return 0;
        *job={layer.layer,layer.host_ids,layer.host_input,layer.host_output};return 1;
    }
    // No assumption that layer 0 is submitted: SSD continuation can start at
    // any layer. Each layer is used once per drained begin/end token.
    for (auto& layer : context->buffers) {
        if (layer.host_signals->ready.load(cuda::memory_order_acquire) == 1
                && layer.host_signals->done.load(cuda::memory_order_relaxed) == 0) {
            *job = {layer.layer, layer.host_ids, layer.host_input, layer.host_output};
            return 1;
        }
    }
    return 0;
}

static void poll_done(void* opaque, int layer) noexcept {
    auto* context = static_cast<Context*>(opaque);
    context->poll_jobs.fetch_add(1, std::memory_order_relaxed);
    // Clear before releasing the branch; clearing after done can lose the next
    // layer's publication. The service is the only consumer.
    if(context->supply_optimized)context->buffers[0].host_signals->ready.store(0,cuda::memory_order_release);
    context->buffers[layer].host_signals->done.store(1, cuda::memory_order_release);
}

static void poll_fatal(void* opaque) noexcept {
    auto* context = static_cast<Context*>(opaque);
    // A service-internal failure must release even not-yet-published captured
    // suffix nodes. Outputs are invalidated and the native token reports error;
    // owners remain retained until the usual GPU drain completes.
    for (auto& layer : context->buffers) {
        // A published result may already be read by merge on another stream.
        // Never rewrite that output merely because a later service job failed.
        if (layer.host_signals->done.load(cuda::memory_order_acquire) == 1)
            continue;
        std::memset(layer.host_output, 0,
            (size_t)context->topk * context->hidden * sizeof(uint16_t));
        layer.host_signals->done.store(1, cuda::memory_order_release);
    }
    int expected = 0;
    (void)context->callback_error.compare_exchange_strong(expected, 3);
}

static int not_capturing(cudaStream_t stream, const char* operation) {
    cudaStreamCaptureStatus capture;
    const cudaError_t code = cudaStreamIsCapturing(stream, &capture);
    if (code != cudaSuccess) return cuda_failure(operation, code);
    if (capture != cudaStreamCaptureStatusNone)
        return fail(operation, "operation must run outside CUDA graph capture");
    return 0;
}

// Also drains an unfinished fork if enqueue failed before the join was added.
// The caller must first end/abort any CUDA stream capture; synchronizing a
// captured stream would invalidate that capture rather than drain it.
static int drain(Context* context, cudaStream_t stream, bool cancel) {
    int first = not_capturing(stream, "native drain");
    if (first) return first;
    first = not_capturing(context->branch, "native branch drain");
    if (first) return first;
    if (cancel) (void)gpt_service_cancel(context->service);
    const cudaError_t main_code = cudaStreamSynchronize(stream);
    const cudaError_t branch_code = cudaStreamSynchronize(context->branch);
    if (main_code != cudaSuccess) first = cuda_failure("native main drain", main_code);
    if (branch_code != cudaSuccess && !first)
        first = cuda_failure("native branch drain", branch_code);
    if (context->active) {
        GptNativeReport ignored = {};
        const int code = gpt_service_end(context->service, &ignored);
        if (code && !first) first = service_failure("native service drain", code);
        if (!code) context->active = false;
    }
    return first;
}

}  // namespace hf_gpt_native

API int gpt_native_abi() { return 1; }

API const char* gpt_native_last_error() { return hf_gpt_native::error_text; }

// Additive API: graphs retain the same host-node function, which reads mode at
// execution time. Only switch after native_end/abort has drained all callbacks.
// Mode 1 removes the second host thread handoff. Mode 2 replaces host nodes by
// v2 stream memory operations and polls on the existing CPU worker. A topology
// change involving mode 2 is allowed only before the first enqueue/capture.
API int gpt_native_set_cpu_handoff(void* opaque, int mode) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context || context->active || context->enqueue_failed || mode < 0 || mode > 2)
        return fail("gpt_native_set_cpu_handoff", "requires a drained context and mode 0, 1, or 2");
    if (mode != context->cpu_handoff && (mode == 2 || context->cpu_handoff == 2)
            && context->topology_locked)
        return fail("gpt_native_set_cpu_handoff", "persistent topology requires a fresh context");
    if (mode == 2 && !context->write_value) {
        DeviceScope scope(context->device);
        if (scope.status != cudaSuccess)
            return cuda_failure("gpt_native_set_cpu_handoff device", scope.status);
        cudaDriverEntryPointQueryResult query;
        cudaError_t code = cudaGetDriverEntryPointByVersion("cuStreamWriteValue32",
            reinterpret_cast<void**>(&context->write_value), 12000, cudaEnableDefault, &query);
        if (code != cudaSuccess || query != cudaDriverEntryPointSuccess || !context->write_value) {
            context->write_value = nullptr;
            return fail("gpt_native_set_cpu_handoff", "v2 stream write32 unavailable");
        }
        code = cudaGetDriverEntryPointByVersion("cuStreamWaitValue32",
            reinterpret_cast<void**>(&context->wait_value), 12000, cudaEnableDefault, &query);
        if (code != cudaSuccess || query != cudaDriverEntryPointSuccess || !context->wait_value) {
            context->write_value = nullptr;
            return fail("gpt_native_set_cpu_handoff", "v2 stream wait32 unavailable");
        }
    }
    const int rc = gpt_service_set_poll(context->service, mode == 2 ? context : nullptr,
        mode == 2 ? poll_job : nullptr, mode == 2 ? poll_done : nullptr,
        mode == 2 ? poll_fatal : nullptr);
    if (rc) return service_failure("gpt_native_set_cpu_handoff poll", rc);
    context->cpu_handoff = mode;
    return 0;
}

// Additional diagnostics without changing the original three-value API.
API int gpt_native_persistent_stats(void* opaque, uint64_t* values) {
    using namespace hf_gpt_native;
    auto* context = static_cast<Context*>(opaque);
    if (!context || !values || context->active)
        return fail("gpt_native_persistent_stats", "requires a drained context and output");
    values[0] = context->poll_jobs.load(std::memory_order_relaxed);
    values[1] = context->topology_locked ? 1 : 0;
    return 0;
}

// Cumulative diagnostic counters prove which callback path actually ran,
// including graph replay. Output [mode, worker_callbacks, direct_callbacks].
API int gpt_native_cpu_handoff_stats(void* opaque, uint64_t* values) {
    using namespace hf_gpt_native;
    auto* context = static_cast<Context*>(opaque);
    if (!context || !values || context->active)
        return fail("gpt_native_cpu_handoff_stats", "requires a drained context and output");
    values[0] = static_cast<uint64_t>(context->cpu_handoff);
    values[1] = context->worker_callbacks.load(std::memory_order_relaxed);
    values[2] = context->direct_callbacks.load(std::memory_order_relaxed);
    return 0;
}

API void* gpt_native_create(void* cpu_ffn, int layers, int experts, int hidden,
        int intermediate, int topk, int threads, float limit, int device) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    if (!cpu_ffn || layers <= 0 || experts <= 0 || hidden <= 0 || intermediate <= 0
            || hidden % 32 || intermediate % 32 || topk <= 0 || topk > 16 || topk > experts
            || threads <= 0 || threads > 256 || !std::isfinite(limit) || limit <= 0 || device < 0
            || (uint64_t)layers * experts > std::numeric_limits<size_t>::max() / (9 * sizeof(uint64_t))
            || (uint64_t)hidden * topk > std::numeric_limits<size_t>::max() / sizeof(uint16_t)) {
        fail("gpt_native_create", "invalid geometry, CPU function, or device");
        return nullptr;
    }
    DeviceScope scope(device);
    if (scope.status != cudaSuccess) {
        cuda_failure("gpt_native_create device", scope.status);
        return nullptr;
    }
    Context* context = nullptr;
    try {
        context = new Context;
        context->device = device;
        context->layers = layers;
        context->experts = experts;
        context->hidden = hidden;
        context->intermediate = intermediate;
        context->topk = topk;
        context->limit = limit;
        context->table_bytes = (size_t)layers * experts * 9 * sizeof(uint64_t);
        context->buffers.resize(layers);
        context->service = gpt_service_create(cpu_ffn, layers, experts, hidden,
            intermediate, topk, threads, limit);
        if (!context->service) {
            fail("gpt_native_create", "CPU service initialization failed");
            release(context);
            return nullptr;
        }
        cudaError_t code = cudaStreamCreateWithFlags(&context->branch, cudaStreamNonBlocking);
        if (code == cudaSuccess)
            code = cudaMalloc((void**)&context->device_table, context->table_bytes);
        for (int index = 0; index < layers && code == cudaSuccess; ++index) {
            auto& layer = context->buffers[index];
            layer.owner = context;
            layer.layer = index;
            code = allocate_mapped((size_t)hidden * sizeof(uint16_t),
                (void**)&layer.host_input, (void**)&layer.device_input);
            if (code == cudaSuccess)
                code = allocate_mapped((size_t)topk * sizeof(int64_t),
                    (void**)&layer.host_ids, (void**)&layer.device_ids);
            if (code == cudaSuccess)
                code = allocate_mapped((size_t)topk * hidden * sizeof(uint16_t),
                    (void**)&layer.host_output, (void**)&layer.device_output);
            if (code == cudaSuccess)
                code = allocate_mapped(sizeof(PollSignals),
                    (void**)&layer.host_signals, (void**)&layer.device_signals);
            if (code == cudaSuccess) {
                new (layer.host_signals) PollSignals;
                layer.signals_constructed = true;
            }
            if (code == cudaSuccess)
                code = cudaEventCreateWithFlags(&layer.published, cudaEventDisableTiming);
            if (code == cudaSuccess)
                code = cudaEventCreateWithFlags(&layer.done, cudaEventDisableTiming);
        }
        if (code != cudaSuccess) {
            cuda_failure("gpt_native_create allocation", code);
            release(context);
            return nullptr;
        }
        return context;
    } catch (const std::bad_alloc&) {
        fail("gpt_native_create", "host allocation failed");
    } catch (...) {
        fail("gpt_native_create", "unexpected native exception");
    }
    release(context);
    return nullptr;
}

API int gpt_native_set_tables(void* opaque, const uint64_t* cpu_host,
        const uint64_t* gpu_host, void* stream) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context || !cpu_host || !gpu_host || context->active)
        return fail("gpt_native_set_tables", "context must be idle and tables non-null");
    for (const uint64_t* table : {cpu_host, gpu_host})
        for (size_t index = 0; index < (size_t)context->layers * context->experts; ++index) {
            const uint64_t* entry = table + index * 9;
            if (entry[0]) {
                if (!entry[1] || !entry[3] || !entry[4] || !entry[6] || !entry[7])
                    return fail("gpt_native_set_tables", "resident descriptor lacks weight or scale pointers");
            } else {
                for (int field = 1; field < 9; ++field)
                    if (entry[field])
                        return fail("gpt_native_set_tables", "absent descriptor must have nine zero fields");
            }
        }
    DeviceScope scope(context->device);
    if (scope.status != cudaSuccess) return cuda_failure("gpt_native_set_tables device", scope.status);
    const auto main = (cudaStream_t)stream;
    int code = not_capturing(main, "gpt_native_set_tables");
    if (code) return code;
    try {
        context->tables_ready = false;
        code = gpt_service_set_tables(context->service, cpu_host, gpu_host);
        if (code) return service_failure("gpt_native_set_tables", code);
        cudaError_t status = cudaMemcpyAsync(context->device_table, gpu_host,
            context->table_bytes, cudaMemcpyHostToDevice, main);
        if (status == cudaSuccess) status = cudaStreamSynchronize(main);
        if (status != cudaSuccess) return cuda_failure("gpt_native_set_tables copy", status);
        context->tables_ready = true;
        return 0;
    } catch (...) {
        return fail("gpt_native_set_tables", "unexpected native exception");
    }
}

API int gpt_native_begin(void* opaque) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context || context->active || !context->tables_ready)
        return fail("gpt_native_begin", "context must be idle with a published table");
    try {
        // These stores happen only after the previous native_end/abort GPU
        // drain, before arming the worker and before publishing this token.
        for (auto& layer : context->buffers) {
            layer.host_signals->ready.store(0, cuda::memory_order_relaxed);
            layer.host_signals->done.store(0, cuda::memory_order_relaxed);
        }
        // Publish the reset before either the CPU poll worker or the next GPU
        // submission can reuse the 0/1 flags. Do not rely on incidental driver
        // calls or the service mutex to flush these host stores.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const int code = gpt_service_begin(context->service);
        if (code) return service_failure("gpt_native_begin", code);
        context->callback_error.store(0);
        context->enqueue_failed = false;
        for (auto& layer : context->buffers)
            for (int rank = 0; rank < context->topk; ++rank) layer.host_ids[rank] = -1;
        context->active = true;
        return 0;
    } catch (...) {
        return fail("gpt_native_begin", "unexpected native exception");
    }
}

// Host-only patch: CPU descriptors are owned by GptService, never read by a
// device kernel. A drained NEED_HOST continuation may add rows without copying
// or changing the complete GPU table and without discarding its checkpoint.
API int gpt_native_patch_cpu(void* opaque, const int32_t* slots,
        const uint64_t* descriptors, int count) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context || context->active || !context->tables_ready || context->enqueue_failed)
        return fail("gpt_native_patch_cpu", "requires a drained context with published tables");
    const int code = gpt_service_patch_cpu(context->service, slots, descriptors, count);
    return code ? service_failure("gpt_native_patch_cpu", code) : 0;
}

// Invalidate before the caller overwrites any evicted expert's encoded slot.
// A failed migration leaves begin disabled until a complete reset/rebuild.
API int gpt_native_invalidate_gpu(void* opaque) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context || context->active || !context->tables_ready || context->enqueue_failed)
        return fail("gpt_native_invalidate_gpu", "requires a drained published context");
    const int code = gpt_service_patch_gpu(context->service, nullptr, 0, nullptr, nullptr, 0, 0);
    if (code) return service_failure("gpt_native_invalidate_gpu", code);
    context->tables_ready = false;
    return 0;
}

// Preserve device_table's address for whole-token graph reuse. Only changed
// GPU rows are copied; the complete CPU descriptor table remains untouched.
API int gpt_native_patch_gpu(void* opaque, const int32_t* clear_slots,
        int clear_count, const int32_t* set_slots, const uint64_t* descriptors,
        int set_count, void* stream) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context || context->active || context->tables_ready || context->enqueue_failed
            || clear_count < 0 || set_count < 1)
        return fail("gpt_native_patch_gpu", "requires an invalidated drained context and new rows");
    int code = gpt_service_patch_gpu(context->service, clear_slots, clear_count,
                                   set_slots, descriptors, set_count, 0);
    if (code) return service_failure("gpt_native_patch_gpu validate", code);
    DeviceScope scope(context->device);
    if (scope.status != cudaSuccess) return cuda_failure("gpt_native_patch_gpu device", scope.status);
    const auto main = (cudaStream_t)stream;
    code = not_capturing(main, "gpt_native_patch_gpu");
    if (code) return code;
    cudaError_t status = cudaSuccess;
    for (int i = 0; i < clear_count && status == cudaSuccess; ++i)
        status = cudaMemsetAsync(context->device_table+static_cast<size_t>(clear_slots[i])*9,
                                0, 9*sizeof(uint64_t), main);
    for (int i = 0; i < set_count && status == cudaSuccess; ++i)
        status = cudaMemcpyAsync(context->device_table+static_cast<size_t>(set_slots[i])*9,
            descriptors+i*9, 9*sizeof(uint64_t), cudaMemcpyHostToDevice, main);
    // Attempt the fence even after an earlier enqueue error; ownership remains
    // retained on any failure, and tables_ready never becomes true on failure.
    const cudaError_t fence = cudaStreamSynchronize(main);
    if (status != cudaSuccess) return cuda_failure("gpt_native_patch_gpu copy", status);
    if (fence != cudaSuccess) return cuda_failure("gpt_native_patch_gpu fence", fence);
    code = gpt_service_patch_gpu(context->service, clear_slots, clear_count,
                               set_slots, descriptors, set_count, 1);
    if (code) return service_failure("gpt_native_patch_gpu commit", code);
    context->tables_ready = true;
    return 0;
}

// No CUDA API and no mutex: the native decoder may stop submitting a suffix
// once the CPU service has already reported a failure on an earlier layer.
API int gpt_native_fault_status(void* opaque, int32_t* layer, int32_t* expert) {
    using namespace hf_gpt_native;
    auto* context = static_cast<Context*>(opaque);
    return context ? gpt_service_fault_status(context->service, layer, expert) : -1;
}

API int gpt_native_enqueue(void* opaque, int layer_index, const void* input,
        const void* ids, void* activated, void* gpu_output, void* output, void* stream) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context || !context->active || layer_index < 0 || layer_index >= context->layers
            || !input || !ids || !activated || !gpu_output || !output)
        return fail("gpt_native_enqueue", "invalid active context, layer, or buffers");
    DeviceScope scope(context->device);
    if (scope.status != cudaSuccess) return cuda_failure("gpt_native_enqueue device", scope.status);
    auto& layer = context->buffers[layer_index];
    context->topology_locked = true;
    const auto main = (cudaStream_t)stream;
    if (main == context->branch)
        return fail("gpt_native_enqueue", "main stream must differ from the private CPU branch");
    publish<<<(context->hidden + 255) / 256, 256, 0, main>>>(
        (const uint16_t*)input, (const int64_t*)ids,
        layer.device_input, layer.device_ids, context->hidden, context->topk);
    cudaError_t code = cudaGetLastError();
    if (code == cudaSuccess) code = cudaEventRecord(layer.published, main);
    if (code == cudaSuccess) code = cudaStreamWaitEvent(context->branch, layer.published, 0);
    if (code == cudaSuccess && context->cpu_handoff == 2) {
        // Default write32 includes a stream-scoped system fence. Retain the
        // ordinary fork/join events so scheduler dependencies remain visible.
        const CUresult wrote = context->write_value((CUstream)context->branch,
            (CUdeviceptr)&(context->supply_optimized?context->buffers[0]:layer).device_signals->ready,
            context->supply_optimized?unsigned(layer_index+1):1, CU_STREAM_WRITE_VALUE_DEFAULT);
        if (wrote != CUDA_SUCCESS) {
            context->enqueue_failed = true;
            return fail("gpt_native_enqueue publish ready", "v2 driver write32 failed", 20000+int(wrote));
        }
        const CUresult waited = context->wait_value((CUstream)context->branch,
            (CUdeviceptr)&layer.device_signals->done, 1, CU_STREAM_WAIT_VALUE_EQ);
        if (waited != CUDA_SUCCESS) {
            context->enqueue_failed = true;
            return fail("gpt_native_enqueue await CPU", "v2 driver wait32 failed", 20000+int(waited));
        }
    } else if (code == cudaSuccess) {
        code = cudaLaunchHostFunc(context->branch, run_cpu, &layer);
    }
    if (code != cudaSuccess) return enqueue_failure(context, "gpt_native_enqueue publish/fork", code);

    gated<<<dim3((context->intermediate + 3) / 4, context->topk), 128, 0, main>>>(
        context->device_table, (const int64_t*)ids, (const __nv_bfloat16*)input,
        (__nv_bfloat16*)activated, layer_index, context->experts,
        context->hidden, context->intermediate, context->limit);
    code = cudaGetLastError();
    if (code == cudaSuccess) {
        down<<<dim3((context->hidden + 3) / 4, context->topk), 128, 0, main>>>(
            context->device_table, (const int64_t*)ids, (const __nv_bfloat16*)activated,
            (__nv_bfloat16*)gpu_output, layer_index, context->experts,
            context->hidden, context->intermediate);
        code = cudaGetLastError();
    }
    if (code != cudaSuccess) return enqueue_failure(context, "gpt_native_enqueue GPU experts", code);
    code = cudaEventRecord(layer.done, context->branch);
    if (code == cudaSuccess) code = cudaStreamWaitEvent(main, layer.done, 0);
    if (code != cudaSuccess) return enqueue_failure(context, "gpt_native_enqueue join", code);
    const int64_t values = (int64_t)context->topk * context->hidden;
    merge<<<(unsigned)((values + 255) / 256), 256, 0, main>>>(
        context->device_table, (const int64_t*)ids, (const uint16_t*)gpu_output,
        layer.device_output, (uint16_t*)output, layer_index,
        context->experts, context->hidden, context->topk,
        context->cpu_handoff == 2 ? layer.device_signals : nullptr);
    code = cudaGetLastError();
    return code == cudaSuccess ? 0 : enqueue_failure(context, "gpt_native_enqueue merge", code);
}

API int gpt_native_end(void* opaque, void* stream, GptNativeReport* report) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context || !context->active || !report)
        return fail("gpt_native_end", "requires an active context and report");
    DeviceScope scope(context->device);
    if (scope.status != cudaSuccess) return cuda_failure("gpt_native_end device", scope.status);
    const auto main = (cudaStream_t)stream;
    int code = not_capturing(main, "gpt_native_end");
    if (code) return code;
    if (context->enqueue_failed) {
        code = drain(context, main, true);
        return code ? code : fail("gpt_native_end", "an earlier enqueue failed; token was aborted");
    }
    const cudaError_t status = cudaStreamSynchronize(main);
    if (status != cudaSuccess) {
        (void)drain(context, main, true);
        return cuda_failure("gpt_native_end synchronize", status);
    }
    try {
        code = gpt_service_end(context->service, report);
        if (code) return service_failure("gpt_native_end", code);
        context->active = false;
        code = context->callback_error.load();
        if (code) return service_failure("gpt_native_end callback", code);
        return 0;
    } catch (...) {
        return fail("gpt_native_end", "unexpected native exception");
    }
}

API int gpt_native_abort(void* opaque, void* stream) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context) return fail("gpt_native_abort", "null context");
    DeviceScope scope(context->device);
    if (scope.status != cudaSuccess) return cuda_failure("gpt_native_abort device", scope.status);
    try {
        return drain(context, (cudaStream_t)stream, true);
    } catch (...) {
        return fail("gpt_native_abort", "unexpected native exception");
    }
}

API int gpt_native_get_routes(void* opaque, int64_t* output) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context || !output || context->active)
        return fail("gpt_native_get_routes", "requires an idle context and host output");
    for (int index = 0; index < context->layers; ++index)
        std::memcpy(output + (size_t)index * context->topk, context->buffers[index].host_ids,
            (size_t)context->topk * sizeof(int64_t));
    return 0;
}

API int gpt_native_bytes(void* opaque, uint64_t* host, uint64_t* device) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context || !host || !device)
        return fail("gpt_native_bytes", "null context or output");
    *host = (uint64_t)context->layers * ((uint64_t)context->hidden * 2
        + (uint64_t)context->topk * 8 + (uint64_t)context->topk * context->hidden * 2);
    *host += gpt_service_bytes(context->service);
    *host += (uint64_t)context->layers * sizeof(PollSignals);
    // Reserve x/activated float workspace plus vector-growth headroom for the
    // original CPU DLL's one service-thread call. Its opaque ABI cannot expose
    // actual thread_local vector capacity; this is an estimate, not a reading.
    // CUDA/OS allocation metadata and worker stacks remain library overhead.
    *host += 4 * ((uint64_t)context->hidden
        + 2 * (uint64_t)context->topk * context->intermediate);
    *device = context->table_bytes;
    return 0;
}

API int gpt_native_destroy(void* opaque) {
    using namespace hf_gpt_native;
    error_text[0] = 0;
    auto* context = static_cast<Context*>(opaque);
    if (!context) return 0;
    DeviceScope scope(context->device);
    if (scope.status != cudaSuccess) return cuda_failure("gpt_native_destroy device", scope.status);
    const int capturing = not_capturing(context->branch, "gpt_native_destroy");
    if (capturing) return capturing;
    try {
        // Graph replay can execute on a stream different from its capture
        // stream. A device-wide drain at teardown covers both, including raw
        // callback pointers retained in already-enqueued graph executions.
        (void)gpt_service_cancel(context->service);
        const cudaError_t status = cudaDeviceSynchronize();
        if (status != cudaSuccess)
            return cuda_failure("gpt_native_destroy drain; context retained", status);
        bool deleted = false;
        const cudaError_t freed = release(context, &deleted);
        if (!deleted)
            return fail("gpt_native_destroy release; context retained",
                        "CPU service deletion was not confirmed");
        // release has deleted Context even if a CUDA resource destructor
        // reported an error. Distinguish this from a failed drain above: the
        // Python owner must clear this handle and must never retry it.
        return freed == cudaSuccess ? 0 : fail("gpt_native_destroy release; context deleted",
                                               cudaGetErrorString(freed), -2);
    } catch (...) {
        return fail("gpt_native_destroy", "unexpected native exception; context retained");
    }
}
