#pragma once
#include "llama-model.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <memory>
#include <vector>

// Recurrent Qwen graphs consume these immutable vectors in FP32. The
// original BF16 tensors stay owned by the model and the GGUF is untouched.
struct qwen_recurrent_constants {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};

    void release() {
        buffer.reset();
        ctx.reset();
    }

    void initialize(llama_model & model, ggml_backend_dev_t gpu) {
        std::vector<ggml_tensor **> fields;
        for (auto & layer : model.layers) {
            for (ggml_tensor ** field : {&layer.ssm_dt, &layer.ssm_norm}) {
                if (*field && (*field)->type == GGML_TYPE_BF16 && ggml_is_vector(*field) && ggml_is_contiguous(*field))
                    fields.push_back(field);
            }
        }
        if (fields.empty()) return;
        ctx.reset(ggml_init({ggml_tensor_overhead() * fields.size(), nullptr, true}));
        if (!ctx) return;
        std::vector<ggml_tensor *> expanded;
        for (auto field : fields) {
            auto * target = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, ggml_nelements(*field));
            ggml_set_name(target, (*field)->name);
            expanded.push_back(target);
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(gpu)));
        if (!buffer) return;
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (size_t i = 0; i < fields.size(); ++i) {
            auto * source = *fields[i];
            std::vector<ggml_bf16_t> encoded(ggml_nelements(source));
            std::vector<float> values(encoded.size());
            ggml_backend_tensor_get(source, encoded.data(), 0, ggml_nbytes(source));
            ggml_bf16_to_fp32_row(encoded.data(), values.data(), values.size());
            ggml_backend_tensor_set(expanded[i], values.data(), 0, ggml_nbytes(expanded[i]));
        }
        for (size_t i = 0; i < fields.size(); ++i) *fields[i] = expanded[i];
    }
};
