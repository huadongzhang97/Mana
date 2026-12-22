#include "gpt_service.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#endif

namespace gpt_service_detail {
using CpuFfn = int (*)(const uint64_t*, const uint16_t*, uint16_t*,
    int, int, int, int, int, float, int);

struct Job {
    int layer = -1;
    const int64_t* ids = nullptr;
    const uint16_t* input = nullptr;
    uint16_t* output = nullptr;
};

struct JobResult {
    int32_t status = GPT_NATIVE_OK;
    int32_t fault_expert = -1;
    uint64_t cpu_experts = 0;
    uint64_t gpu_experts = 0;
    uint64_t cpu_ns = 0;
};

GptNativeReport empty_report() noexcept {
    return {GPT_NATIVE_OK, -1, -1, 0, 0, 0, 0, 0};
}
}  // namespace gpt_service_detail

struct GptService {
    gpt_service_detail::CpuFfn cpu_ffn;
    int layers, experts, hidden, intermediate, topk, threads;
    float limit;
    std::vector<uint64_t> cpu_table, gpu_table;
    std::vector<uint16_t> cpu_output;
    std::mutex mutex;
    std::condition_variable changed;
    std::thread worker;
    std::atomic<bool> cancelled{false};
    std::atomic<int32_t> published_fault{GPT_NATIVE_OK};
    std::atomic<int32_t> published_layer{-1}, published_expert{-1};
    bool tables_ready = false;
    bool active = false;
    bool ending = false;
    bool stopping = false;
    bool submitting = false;
    bool pending = false;
    bool running = false;
    bool completed = false;
    bool worker_failed = false;
    std::atomic<bool> poll_active{false};
    bool poll_running = false;
    void* poll_owner = nullptr;
    GptServicePoll poll = nullptr;
    GptServiceDone poll_done = nullptr;
    GptServiceFatal poll_fatal = nullptr;
    gpt_service_detail::Job job;
    GptNativeReport report = gpt_service_detail::empty_report();

    GptService(void* fn, int l, int e, int h, int i, int k, int t, float lim)
        : cpu_ffn(reinterpret_cast<gpt_service_detail::CpuFfn>(fn)),
          layers(l), experts(e), hidden(h), intermediate(i), topk(k), threads(t),
          limit(lim), cpu_table(static_cast<size_t>(l) * e * 9, 0),
          gpu_table(cpu_table.size(), 0), cpu_output(static_cast<size_t>(k) * h) {}

    void fault_locked(int32_t status, int layer, int expert) noexcept {
        if (report.status == GPT_NATIVE_OK) {
            report.status = status;
            report.fault_layer = layer;
            report.fault_expert = expert;
            published_layer.store(layer, std::memory_order_relaxed);
            published_expert.store(expert, std::memory_order_relaxed);
            published_fault.store(status, std::memory_order_release);
        }
    }

    gpt_service_detail::JobResult compute(const gpt_service_detail::Job& current,
                                         bool skip) noexcept {
        using namespace gpt_service_detail;
        JobResult result;
        std::fill_n(current.output, static_cast<size_t>(topk) * hidden, uint16_t{0});
        if (skip || cancelled.load(std::memory_order_acquire)) return result;
        if (current.layer < 0 || current.layer >= layers) {
            result.status = GPT_NATIVE_BAD_ROUTE;
            return result;
        }
        std::array<int, 16> routes{};
        for (int rank = 0; rank < topk; ++rank) {
            const int64_t id = current.ids[rank];
            if (id < 0 || id >= experts) {
                result.status = GPT_NATIVE_BAD_ROUTE;
                result.fault_expert = (id >= INT32_MIN && id <= INT32_MAX)
                    ? static_cast<int32_t>(id) : -1;
                return result;
            }
            routes[rank] = static_cast<int>(id);
            for (int previous = 0; previous < rank; ++previous) {
                if (routes[previous] == id) {
                    result.status = GPT_NATIVE_BAD_ROUTE;
                    result.fault_expert = static_cast<int32_t>(id);
                    return result;
                }
            }
        }

        std::array<uint64_t, 16 * 9> pointers{};
        std::array<int, 16> cpu_ranks{};
        int cpu_count = 0;
        for (int rank = 0; rank < topk; ++rank) {
            const size_t offset = (static_cast<size_t>(current.layer) * experts
                                   + routes[rank]) * 9;
            if (gpu_table[offset] != 0) {
                ++result.gpu_experts;
            } else if (cpu_table[offset] == 0) {
                if (result.status == GPT_NATIVE_OK) {
                    result.status = GPT_NATIVE_NEED_HOST;
                    result.fault_expert = routes[rank];
                }
            } else {
                std::copy_n(cpu_table.data() + offset, 9, pointers.data() + cpu_count * 9);
                cpu_ranks[cpu_count++] = rank;
            }
        }
        // Resolve every route before computing any CPU row: a host miss leaves
        // one unambiguous failure checkpoint and no partially valid CPU output.
        if (result.status != GPT_NATIVE_OK || cpu_count == 0
                || cancelled.load(std::memory_order_acquire)) return result;
        const auto started = std::chrono::steady_clock::now();
        int rc = 3;
        try {
            rc = cpu_ffn(pointers.data(), current.input, cpu_output.data(),
                         cpu_count, hidden, intermediate, 4, 0, limit, threads);
        } catch (...) {
            rc = 3;
        }
        result.cpu_ns = static_cast<uint64_t>(std::chrono::duration_cast<
            std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
        if (rc != 0) {
            result.status = GPT_NATIVE_CPU_ERROR;
            result.fault_expert = routes[cpu_ranks[0]];
            return result;
        }
        result.cpu_experts = static_cast<uint64_t>(cpu_count);
        if (cancelled.load(std::memory_order_acquire)) return result;
        for (int row = 0; row < cpu_count; ++row) {
            std::copy_n(cpu_output.data() + static_cast<size_t>(row) * hidden,
                        hidden, current.output + static_cast<size_t>(cpu_ranks[row]) * hidden);
        }
        return result;
    }

    // Both execution modes commit through this one path while holding mutex.
    // In particular, a cancelled or faulted suffix must return zero rows and
    // still complete its CUDA host node so that the branch join can drain.
    void complete_locked(const gpt_service_detail::Job& current,
                         const gpt_service_detail::JobResult& result) noexcept {
        ++report.jobs;
        report.cpu_experts += result.cpu_experts;
        report.gpu_experts += result.gpu_experts;
        report.cpu_ns += result.cpu_ns;
        if (result.status != GPT_NATIVE_OK)
            fault_locked(result.status, current.layer, result.fault_expert);
        if (cancelled.load(std::memory_order_acquire))
            fault_locked(GPT_NATIVE_CANCELLED, current.layer, -1);
        if (report.status != GPT_NATIVE_OK)
            std::fill_n(current.output, static_cast<size_t>(topk) * hidden, uint16_t{0});
        running = false;
        completed = true;
        changed.notify_all();
    }

    void worker_loop() noexcept {
        try {
            std::unique_lock<std::mutex> lock(mutex);
            for (;;) {
                changed.wait(lock, [this] { return stopping || pending
                    || poll_active.load(std::memory_order_acquire); });
                if (stopping && !pending) break;
                if (poll_active.load(std::memory_order_acquire)) {
                    poll_running = true;
                    lock.unlock();
                    while (poll_active.load(std::memory_order_acquire)) {
                        GptServicePollJob next{};
                        if (!poll(poll_owner, &next)) {
#if defined(_M_X64) || defined(__x86_64__)
                            _mm_pause();
#else
                            std::this_thread::yield();
#endif
                            continue;
                        }
                        const gpt_service_detail::Job current{
                            next.layer, next.ids, next.input, next.output};
                        lock.lock();
                        job = current;
                        running = true;
                        const bool skip = report.status != GPT_NATIVE_OK;
                        lock.unlock();
                        const auto result = compute(current, skip);
                        lock.lock();
                        complete_locked(current, result);
                        lock.unlock();
                        // Must run even for skip/fault/cancel, or a captured
                        // suffix could remain blocked in a GPU memory wait.
                        poll_done(poll_owner, current.layer);
                    }
                    lock.lock();
                    poll_running = false;
                    changed.notify_all();
                    continue;
                }
                const auto current = job;
                const bool skip = report.status != GPT_NATIVE_OK;
                pending = false;
                running = true;
                lock.unlock();
                const auto result = compute(current, skip);
                lock.lock();
                complete_locked(current, result);
            }
        } catch (...) {
            // The ordinary FFN failure path is handled above. Preserve a host
            // callback's ability to return if the service itself fails.
            if (poll_fatal) poll_fatal(poll_owner);
            try {
                std::lock_guard<std::mutex> lock(mutex);
                fault_locked(GPT_NATIVE_CPU_ERROR, job.layer, -1);
                worker_failed = true;
                pending = running = false;
                poll_running = false;
                poll_active.store(false, std::memory_order_release);
                completed = true;
                changed.notify_all();
            } catch (...) {}
        }
    }
};

extern "C" GptService* gpt_service_create(void* fn, int layers, int experts,
    int hidden, int intermediate, int topk, int threads, float limit) {
    if (!fn || layers <= 0 || experts <= 0 || hidden <= 0 || intermediate <= 0
            || hidden % 32 || intermediate % 32 || topk < 1 || topk > 16
            || topk > experts || threads < 1 || threads > 256
            || !std::isfinite(limit) || limit <= 0
            || intermediate > INT32_MAX / 2
            || static_cast<int64_t>(topk) * std::max(hidden, intermediate) > INT32_MAX
            || static_cast<size_t>(layers) > std::numeric_limits<size_t>::max()
                / static_cast<size_t>(experts) / 9 / sizeof(uint64_t)) return nullptr;
    try {
        std::unique_ptr<GptService> service(new GptService(fn, layers, experts,
            hidden, intermediate, topk, threads, limit));
        GptService* ptr = service.get();
        ptr->worker = std::thread([ptr] { ptr->worker_loop(); });
        return service.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" int gpt_service_set_tables(GptService* service, const uint64_t* cpu,
                                      const uint64_t* gpu) {
    if (!service || !cpu || !gpu) return 1;
    try {
        std::lock_guard<std::mutex> lock(service->mutex);
        if (service->active || service->stopping || service->worker_failed) return 1;
        if (service->submitting || service->pending || service->running || service->ending) return 2;
        const size_t bytes = service->cpu_table.size() * sizeof(uint64_t);
        std::memcpy(service->cpu_table.data(), cpu, bytes);
        std::memcpy(service->gpu_table.data(), gpu, bytes);
        service->tables_ready = true;
        return 0;
    } catch (...) { return 3; }
}

extern "C" int gpt_service_begin(GptService* service) {
    if (!service) return 1;
    try {
        std::lock_guard<std::mutex> lock(service->mutex);
        if (service->active || service->stopping || service->worker_failed
                || !service->tables_ready) return 1;
        if (service->submitting || service->pending || service->running || service->ending) return 2;
        service->report = gpt_service_detail::empty_report();
        service->published_layer.store(-1, std::memory_order_relaxed);
        service->published_expert.store(-1, std::memory_order_relaxed);
        service->published_fault.store(GPT_NATIVE_OK, std::memory_order_release);
        service->cancelled.store(false, std::memory_order_release);
        service->active = true;
        if (service->poll) {
            service->poll_active.store(true, std::memory_order_release);
            service->changed.notify_all();
        }
        return 0;
    } catch (...) { return 3; }
}

extern "C" int gpt_service_patch_cpu(GptService* service, const int32_t* slots,
                                      const uint64_t* descriptors, int count) {
    if (!service || !slots || !descriptors || count < 1 || count > 16) return 1;
    try {
        std::lock_guard<std::mutex> lock(service->mutex);
        if (!service->tables_ready || service->active || service->stopping || service->worker_failed) return 1;
        if (service->submitting || service->pending || service->running || service->ending) return 2;
        const size_t total = service->cpu_table.size()/9;
        // Complete validation precedes the first store. No allocation, CUDA
        // operation or other throwing callback occurs in the publication loop.
        for (int i = 0; i < count; ++i) {
            if (slots[i] < 0 || static_cast<size_t>(slots[i]) >= total) return 1;
            for (int j = 0; j < i; ++j) if (slots[j] == slots[i]) return 1;
            const uint64_t* row = descriptors+i*9;
            if (!row[0] || !row[1] || !row[3] || !row[4] || !row[6] || !row[7]) return 1;
            const size_t offset = static_cast<size_t>(slots[i])*9;
            for (int field = 0; field < 9; ++field)
                if (service->cpu_table[offset+field] || service->gpu_table[offset+field]) return 1;
        }
        for (int i = 0; i < count; ++i)
            std::memcpy(service->cpu_table.data()+static_cast<size_t>(slots[i])*9,
                        descriptors+i*9, 9*sizeof(uint64_t));
        return 0;
    } catch (...) { return 3; }
}

extern "C" int gpt_service_patch_gpu(GptService* service,
        const int32_t* clear_slots, int clear_count, const int32_t* set_slots,
        const uint64_t* descriptors, int set_count, int apply) {
    if (!service || clear_count < 0 || set_count < 0 || (apply != 0 && apply != 1)
            || (clear_count && !clear_slots) || (set_count && (!set_slots || !descriptors))) return 1;
    try {
        std::lock_guard<std::mutex> lock(service->mutex);
        if (!service->tables_ready || service->active || service->stopping || service->worker_failed) return 1;
        if (service->submitting || service->pending || service->running || service->ending) return 2;
        const size_t total = service->gpu_table.size()/9;
        if (static_cast<size_t>(clear_count) > total || static_cast<size_t>(set_count) > total) return 1;
        for (int i = 0; i < clear_count; ++i) {
            const int32_t slot = clear_slots[i];
            if (slot < 0 || static_cast<size_t>(slot) >= total) return 1;
            for (int j = 0; j < i; ++j) if (clear_slots[j] == slot) return 1;
            const size_t offset = static_cast<size_t>(slot)*9;
            // A displaced GPU row must retain a CPU fallback in this epoch.
            if (!service->gpu_table[offset] || !service->cpu_table[offset]) return 1;
        }
        for (int i = 0; i < set_count; ++i) {
            const int32_t slot = set_slots[i];
            if (slot < 0 || static_cast<size_t>(slot) >= total) return 1;
            for (int j = 0; j < i; ++j) if (set_slots[j] == slot) return 1;
            for (int j = 0; j < clear_count; ++j) if (clear_slots[j] == slot) return 1;
            const size_t offset = static_cast<size_t>(slot)*9;
            if (!service->cpu_table[offset]) return 1;
            for (int field = 0; field < 9; ++field)
                if (service->gpu_table[offset+field]) return 1;
            const uint64_t* row = descriptors+i*9;
            if (!row[0] || !row[1] || !row[3] || !row[4] || !row[6] || !row[7]) return 1;
        }
        if (apply) {
            for (int i = 0; i < clear_count; ++i)
                std::memset(service->gpu_table.data()+static_cast<size_t>(clear_slots[i])*9, 0, 9*sizeof(uint64_t));
            for (int i = 0; i < set_count; ++i)
                std::memcpy(service->gpu_table.data()+static_cast<size_t>(set_slots[i])*9,
                            descriptors+i*9, 9*sizeof(uint64_t));
        }
        return 0;
    } catch (...) { return 3; }
}

extern "C" int gpt_service_fault_status(const GptService* service,
                                         int32_t* layer, int32_t* expert) {
    if (!service || !layer || !expert) return -1;
    const int32_t status = service->published_fault.load(std::memory_order_acquire);
    *layer = status ? service->published_layer.load(std::memory_order_relaxed) : -1;
    *expert = status ? service->published_expert.load(std::memory_order_relaxed) : -1;
    return status;
}

extern "C" int gpt_service_submit(GptService* service, int layer, const int64_t* ids,
                                   const uint16_t* input, uint16_t* output) {
    if (!service || !ids || !input || !output) return 1;
    try {
        std::unique_lock<std::mutex> lock(service->mutex);
        if (!service->active || service->ending || service->stopping || service->worker_failed
                || service->poll) return 1;
        if (service->submitting || service->pending || service->running) return 2;
        service->job = {layer, ids, input, output};
        service->submitting = true;
        service->completed = false;
        service->pending = true;
        service->changed.notify_all();
        service->changed.wait(lock, [service] { return service->completed || service->worker_failed; });
        service->submitting = false;
        service->changed.notify_all();
        return service->worker_failed ? 3 : 0;
    } catch (...) { return 3; }
}

extern "C" int gpt_service_submit_direct(GptService* service, int layer,
        const int64_t* ids, const uint16_t* input, uint16_t* output) {
    if (!service || !ids || !input || !output) return 1;
    try {
        std::unique_lock<std::mutex> lock(service->mutex);
        if (!service->active || service->ending || service->stopping || service->worker_failed
                || service->poll)
            return 1;
        if (service->submitting || service->pending || service->running) return 2;
        const gpt_service_detail::Job current{layer, ids, input, output};
        service->job = current;
        service->submitting = true;
        service->running = true;
        service->completed = false;
        const bool skip = service->report.status != GPT_NATIVE_OK;
        lock.unlock();
        // compute is noexcept and is exactly the worker's implementation.
        // The submitting/running ownership prevents end/table mutation/destroy
        // from observing a drained service while these pointers are in use.
        const auto result = service->compute(current, skip);
        lock.lock();
        service->complete_locked(current, result);
        service->submitting = false;
        service->changed.notify_all();
        return 0;
    } catch (...) { return 3; }
}

extern "C" int gpt_service_set_poll(GptService* service, void* owner,
        GptServicePoll poll, GptServiceDone done, GptServiceFatal fatal) {
    if (!service || ((!poll || !done || !fatal) && (poll || done || fatal))) return 1;
    try {
        std::lock_guard<std::mutex> lock(service->mutex);
        if (service->active || service->ending || service->stopping || service->worker_failed)
            return 1;
        if (service->submitting || service->pending || service->running || service->poll_running)
            return 2;
        service->poll_owner = owner;
        service->poll = poll;
        service->poll_done = done;
        service->poll_fatal = fatal;
        return 0;
    } catch (...) { return 3; }
}

extern "C" int gpt_service_end(GptService* service, GptNativeReport* report) {
    if (!service || !report) return 1;
    try {
        std::unique_lock<std::mutex> lock(service->mutex);
        if (!service->active || service->stopping) return 1;
        if (service->ending) return 2;
        service->ending = true;
        service->poll_active.store(false, std::memory_order_release);
        service->changed.notify_all();
        service->changed.wait(lock, [service] {
            return !service->submitting && !service->pending && !service->running
                && !service->poll_running;
        });
        *report = service->report;
        service->active = false;
        service->ending = false;
        service->changed.notify_all();
        return 0;
    } catch (...) { return 3; }
}

extern "C" int gpt_service_cancel(GptService* service) {
    if (!service) return 1;
    try {
        std::lock_guard<std::mutex> lock(service->mutex);
        service->cancelled.store(true, std::memory_order_release);
        if (service->active) service->fault_locked(GPT_NATIVE_CANCELLED, -1, -1);
        service->changed.notify_all();
        return 0;
    } catch (...) { return 3; }
}

extern "C" uint64_t gpt_service_bytes(const GptService* service) {
    if (!service) return 0;
    // Capacities never change after create. set_tables only replaces contents.
    return static_cast<uint64_t>(service->cpu_table.capacity()) * sizeof(uint64_t)
         + static_cast<uint64_t>(service->gpu_table.capacity()) * sizeof(uint64_t)
         + static_cast<uint64_t>(service->cpu_output.capacity()) * sizeof(uint16_t);
}

extern "C" int gpt_service_destroy(GptService* service) {
    if (!service) return 0;
    try {
        {
            std::unique_lock<std::mutex> lock(service->mutex);
            service->stopping = true;
            service->poll_active.store(false, std::memory_order_release);
            service->cancelled.store(true, std::memory_order_release);
            if (service->active) service->fault_locked(GPT_NATIVE_CANCELLED, -1, -1);
            service->changed.notify_all();
            service->changed.wait(lock, [service] {
                return !service->submitting && !service->pending && !service->running
                    && !service->poll_running;
            });
        }
        if (service->worker.joinable()) service->worker.join();
        delete service;
        return 0;
    } catch (...) {
        // Do not free buffers or destroy a joinable std::thread after a failed
        // drain. The owner must retain the DLL and weight storage in this case.
        return 3;
    }
}
