// Standalone arithmetic test; no GPU or weights needed.
#include "../native/deepseek41/layer_devices.h"
#include <cassert>

int main() {
    constexpr size_t GiB = 1ull << 30;
    assert(layer_cache_limit({9 * GiB, 17 * GiB}, {1, 2}, GiB) == 24 * GiB);
    // Card 1's post-context headroom constrains both cards' banks.
    assert(layer_cache_limit({12 * GiB, 7 * GiB}, {1, 2}, GiB) == 9 * GiB);
    assert(layer_cache_limit({GiB, 20 * GiB}, {1, 1}, GiB) == 0);
    assert(layer_cache_limit({5 * GiB + 1}, {1}, GiB) == 4 * GiB);
    bool rejected = false;
    try { layer_cache_limit({GiB, GiB}, {1, 0}, 0); }
    catch (const std::runtime_error &) { rejected = true; }
    assert(rejected);
}

