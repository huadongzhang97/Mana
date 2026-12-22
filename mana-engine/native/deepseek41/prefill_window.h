#pragma once
#include <algorithm>
#include <cstddef>

namespace mana_engine_prefill {

// A split graph keeps the loan and warm-slot state on the individual devices.
// The root's counters are only consolidated after the request.
template<class Loan>
bool cold_loan(const Loan &pool) {
    if (!pool.enabled || pool.streaming || pool.suspended || pool.hot) return false;
    if (!pool.distributed) return pool.leased_bytes != 0;
    bool borrowed = false;
    for (const auto &entry : pool.lanes) {
        const auto &lane = *entry.second;
        if (lane.hot || lane.suspended || !lane.enabled) return false;
        borrowed |= lane.leased_bytes != 0;
    }
    return borrowed;
}

struct Window {
    std::size_t cap;
    double fraction;
};

// Fast checkpoint copies shorten the overlap interval. A late I/O completion
// alone is poor evidence that the next group needs fewer weights. Keep full
// initial coverage only when it fits alongside every protected range.
template<class Loan>
Window next_window(const Loan &pool, std::size_t capacity, std::size_t protected_bytes,
                   std::size_t next_bytes, double feedback, bool full_when_fits) {
    const auto space = capacity > protected_bytes ? capacity - protected_bytes : 0;
    if (full_when_fits && next_bytes && next_bytes <= space &&
        pool.chunks == 4 && pool.width >= 2048 && pool.tokens >= 12288 &&
        pool.tokens * 10 >= pool.width * 37 && cold_loan(pool)) {
        return {next_bytes, 1.0};
    }
    return {std::min(space, std::size_t(feedback * next_bytes)), feedback};
}

} // namespace mana_engine_prefill
