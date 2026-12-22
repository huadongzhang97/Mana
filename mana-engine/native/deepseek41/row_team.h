#pragma once
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#endif

namespace mana_engine41 {
// Sleep between FFNs; keep the team active across dependent FFN phases.
// Every worker reaches every barrier, including after a phase throws.
class row_team {
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable ready, done;
    std::function<void(int, int, int)> work;
    uint64_t epoch = 0;
    int phases = 0, pending = 0;
    bool stopping = false;
    std::exception_ptr failure;
    std::atomic<bool> failed{false};
    alignas(64) std::atomic<unsigned> arrived{0};
    alignas(64) std::atomic<unsigned> generation{0};

    void barrier(unsigned n) {
        const unsigned g = generation.load(std::memory_order_relaxed);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            arrived.store(0, std::memory_order_relaxed);
            generation.fetch_add(1, std::memory_order_release);
        } else {
            unsigned spins = 0;
            while (generation.load(std::memory_order_acquire) == g) {
#if defined(_M_X64) || defined(__x86_64__)
                _mm_pause();
#endif
                if (++spins % 4096 == 0) std::this_thread::yield();
            }
        }
    }

public:
    explicit row_team(int n) {
        for (int i = 0; i < n; ++i) workers.emplace_back([this, i, n] {
            uint64_t seen = 0;
            for (;;) {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock, [&] { return stopping || epoch != seen; });
                if (stopping) return;
                seen = epoch;
                lock.unlock();
                for (int phase = 0; phase < phases; ++phase) {
                    if (!failed.load(std::memory_order_relaxed)) {
                        try { work(i, n, phase); }
                        catch (...) {
                            std::lock_guard<std::mutex> error_lock(mutex);
                            if (!failure) failure = std::current_exception();
                            failed.store(true, std::memory_order_relaxed);
                        }
                    }
                    if (phase + 1 < phases) barrier(n);
                }
                lock.lock();
                if (--pending == 0) done.notify_one();
            }
        });
    }
    void run(std::function<void(int, int, int)> fn, int count) {
        std::unique_lock<std::mutex> lock(mutex);
        work = std::move(fn);
        phases = count;
        failure = nullptr;
        failed.store(false, std::memory_order_relaxed);
        pending = (int) workers.size();
        ++epoch;
        ready.notify_all();
        done.wait(lock, [&] { return pending == 0; });
        if (failure) std::rethrow_exception(failure);
    }
    ~row_team() {
        { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
        ready.notify_all();
        for (auto &worker : workers) worker.join();
    }
};
}
