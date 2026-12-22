#pragma once

#include <cstdint>

// Native CPU service shared by the CUDA bridge and its host callbacks. The
// service never calls CUDA or Python. Owners must retain all registered weight
// storage, the CPU FFN library, and job buffers until end/destroy has drained.
struct GptService;

struct GptServicePollJob {
    int layer;
    const int64_t* ids;
    const uint16_t* input;
    uint16_t* output;
};
// Nonblocking, noexcept hooks supplied by the CUDA bridge. The CPU service
// calls no CUDA API: poll only loads mapped atomic flags and returns pointers;
// done only release-stores a flag. fatal must unblock every possible GPU wait.
using GptServicePoll = int (*)(void*, GptServicePollJob*) noexcept;
using GptServiceDone = void (*)(void*, int) noexcept;
using GptServiceFatal = void (*)(void*) noexcept;

enum GptNativeStatus : int32_t {
    GPT_NATIVE_OK = 0,
    GPT_NATIVE_NEED_HOST = 1,
    GPT_NATIVE_BAD_ROUTE = 2,
    GPT_NATIVE_CPU_ERROR = 3,
    GPT_NATIVE_CANCELLED = 4,
};

struct GptNativeReport {
    int32_t status;
    int32_t fault_layer;
    int32_t fault_expert;
    int32_t reserved;
    uint64_t jobs;
    uint64_t cpu_experts;
    uint64_t gpu_experts;
    uint64_t cpu_ns;
};
static_assert(sizeof(GptNativeReport) == 48, "GptNativeReport ABI must be 48 bytes");

// Except create/destroy, return 0 for a completed API operation; inference
// failures are in GptNativeReport. API errors: 1 invalid argument/state,
// 2 another submit/begin/table mutation is in progress, 3 internal failure.
// submit is synchronous: its pointers may be reused only after it returns.
// begin/end delimit a single token. set_tables is allowed only between tokens.
extern "C" {
GptService* gpt_service_create(void* cpu_ffn, int layers, int experts,
    int hidden, int intermediate, int topk, int threads, float limit);
// 0 confirms deletion; nonzero retains the service and every external owner.
int gpt_service_destroy(GptService* service);
int gpt_service_set_tables(GptService* service, const uint64_t* cpu,
    const uint64_t* gpu);  // copied arrays of [layers, experts, 9]
// Add previously absent CPU rows only, between drained tokens/continuations.
// Validation is transactional: an error never changes any descriptor.
int gpt_service_patch_cpu(GptService* service, const int32_t* slots,
    const uint64_t* descriptors, int count);
// GPU-only replacement. apply=0 validates a drained transaction; apply=1
// revalidates and commits. CPU descriptors and vector addresses never change.
int gpt_service_patch_gpu(GptService* service, const int32_t* clear_slots,
    int clear_count, const int32_t* set_slots, const uint64_t* descriptors,
    int set_count, int apply);
// Nonblocking atomic observation of the first fault. 0 means none, 1..4 are
// GptNativeStatus; -1 means invalid arguments. Persists until next begin.
int gpt_service_fault_status(const GptService* service, int32_t* layer, int32_t* expert);
int gpt_service_begin(GptService* service);
int gpt_service_submit(GptService* service, int layer, const int64_t* ids,
    const uint16_t* input, uint16_t* output);  // output [topk, hidden]
// Equivalent transaction and arithmetic, executed on the caller's thread.
// Intended for a CUDA host node: neither this entry nor cpu_ffn may call CUDA.
// Removes the host-node -> service-worker -> host-node condition-variable trip.
int gpt_service_submit_direct(GptService* service, int layer, const int64_t* ids,
    const uint16_t* input, uint16_t* output);
// Idle-only registration. All three hooks non-null enables persistent polling;
// all null disables it. begin arms once, end stops after the owner drains GPU.
int gpt_service_set_poll(GptService* service, void* owner, GptServicePoll poll,
    GptServiceDone done, GptServiceFatal fatal);
int gpt_service_end(GptService* service, GptNativeReport* report);
int gpt_service_cancel(GptService* service);
// Owned vector capacities only; excludes thread/allocator metadata and the
// opaque CPU FFN implementation's own thread-local scratch allocations.
uint64_t gpt_service_bytes(const GptService* service);
}
