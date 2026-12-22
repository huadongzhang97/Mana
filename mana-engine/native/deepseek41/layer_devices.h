#pragma once
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// A single aggregate expert-cache budget is divided using the same proportions
// as layer placement. The tightest card therefore bounds the allocation.
inline size_t layer_cache_limit(const std::vector<size_t> & free, const std::vector<float> & weights,
                               size_t reserve) {
    if (free.empty() || weights.size() < free.size()) throw std::runtime_error("invalid layer split");
    double sum = 0;
    for (size_t i = 0; i < free.size(); ++i) {
        if (!(weights[i] > 0)) throw std::runtime_error("invalid GPU weight");
        sum += weights[i];
    }
    double limit = std::numeric_limits<double>::max();
    for (size_t i = 0; i < free.size(); ++i) {
        if (free[i] <= reserve) return 0;
        limit = std::min(limit, double(free[i] - reserve) * sum / weights[i]);
    }
    constexpr size_t quantum = 64ull << 20;
    return size_t(limit / quantum) * quantum;
}

struct layer_devices {
    std::vector<ggml_backend_dev_t> devices; // null terminated for llama_model_params
    std::vector<float> weights;

    std::vector<size_t> free_bytes() const {
        std::vector<size_t> result;
        for (auto dev : devices) {
            if (!dev) break;
            size_t free, total;
            ggml_backend_dev_memory(dev, &free, &total);
            result.push_back(std::min(free, total));
        }
        return result;
    }

    void select(size_t reserve) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                !std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA"))
                devices.push_back(dev);
        }
        if (devices.empty() || devices.size() > llama_max_devices())
            throw std::runtime_error("No supported CUDA device set for layer splitting");
        weights.assign(llama_max_devices(), 0);
        auto available = free_bytes();
        for (size_t i = 0; i < available.size(); ++i) {
            if (available[i] <= reserve) throw std::runtime_error("A selected GPU has insufficient free VRAM");
            weights[i] = float(available[i] - reserve);
        }
        devices.push_back(nullptr);
    }
};
