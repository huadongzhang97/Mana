#pragma once
#include "ggml.h"
#include <cstdint>
#include <vector>

// Diagnostic only: hashes execute on the producer stream without adding graph
// consumers, changing fusion selection, or introducing per-node CPU readback.
struct mana_engine41_row_digest { uint64_t sum, mix; };
struct mana_engine41_row_sample {
    int stage,layer;
    int column_dimensions=1;
    ggml_type type=GGML_TYPE_F32;
    int64_t shape[4];
    std::vector<mana_engine41_row_digest> rows;
};
const char* mana_engine41_row_stage(int);
void mana_engine41_row_configure(int layers,int maximum_rows);
void mana_engine41_row_active(bool); // Call only at an already synchronized boundary.
void mana_engine41_row_node(const ggml_tensor*,void* stream);
std::vector<mana_engine41_row_sample> mana_engine41_row_collect();
void mana_engine41_row_shutdown();
