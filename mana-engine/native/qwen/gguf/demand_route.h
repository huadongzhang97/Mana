#pragma once
#include <cstdint>
#include <cstddef>
#include <atomic>

// Written by the routing stream, serviced without CUDA calls, then consumed by
// that same stream. A host node is a graph dependency, not a polling GPU kernel.
// Payload references remain leased until all GPU and CPU consumers finish.
constexpr int MANA_ENGINE41_DEMAND_MAX = 192;
// GPU needs a mapped payload only for a bank fill or a byte audit. CPU experts
// consume the original host block and must not cause an extra staging copy.
constexpr int MANA_ENGINE41_DEMAND_GPU = 1;
constexpr int MANA_ENGINE41_DEMAND_CPU = 2;
struct mana_engine41_demand_request {
    // GPU publishes the generation before activation D2H. CPU owns ready.
    volatile unsigned long long generation=0;
    std::atomic<unsigned long long> cpu_ready{0};
    int count=0, layer=0, global_layer=-1, error=0;
    int ids[MANA_ENGINE41_DEMAND_MAX], need[MANA_ENGINE41_DEMAND_MAX];
    const void * pointers[MANA_ENGINE41_DEMAND_MAX*3];
};
using mana_engine41_demand_service = void (*)(void *, mana_engine41_demand_request *);
