#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <vector>
#include <string>
#include <cstddef>
#include <cstdint>
namespace mana_engine41 {
void hybrid_configure(int quota,int threads);
int hybrid_quota();
void hybrid_storage_hint(int layer,const unsigned*presence,double step_ns,double floor_ns);
int hybrid_selected_quota(int layer,int misses,size_t expert_bytes);
bool hybrid_automatic();
bool hybrid_batch_enabled();
void hybrid_layer(int layer,const std::vector<ggml_tensor*>& weights,float clamp, bool openai=false, ggml_tensor* gate_bias=nullptr, ggml_tensor* up_bias=nullptr);
void hybrid_prepare(int layer,const std::vector<int32_t>& ids,const std::vector<int32_t>& cpu_ids);
void hybrid_release();
void hybrid_bind_device(int layer,const std::vector<const void*>& pointers);
void hybrid_set_device_weight(int layer,int expert,int projection,const void* pointer);
double hybrid_cpu_cost(int layer);
void hybrid_shutdown();
void hybrid_prepare_execution_cache();
void hybrid_clear_execution_cache();
std::string hybrid_statistics();
std::string hybrid_audit(const std::string& output);
}
constexpr int MANA_ENGINE41_BATCH_TOKENS=6;
#ifndef MANA_ENGINE_ROUTED_EXPERTS
#define MANA_ENGINE_ROUTED_EXPERTS 6
#endif
constexpr int MANA_ENGINE41_ROUTED_EXPERTS=MANA_ENGINE_ROUTED_EXPERTS;
constexpr int MANA_ENGINE41_BATCH_POSITIONS=MANA_ENGINE41_BATCH_TOKENS*MANA_ENGINE41_ROUTED_EXPERTS;
struct mana_engine41_cost_bucket {
    double transfer_ns=0, arithmetic_ns=350000, cpu_ns=0, cpu_lag_ns=0, handoff_ns=80000;
    uint32_t samples=0, transfer_samples=0, cpu_samples=0;
};
struct mana_engine41_device_selection {
    const unsigned*storage_presence=nullptr;
    double storage_step_ns=0,storage_floor_ns=0;
    uint64_t storage_evaluations=0,storage_changed=0;
    int count, tokens;
    int ids[MANA_ENGINE41_BATCH_POSITIONS];
    int positions[MANA_ENGINE41_BATCH_POSITIONS];
    double cpu_ns;
    double cpu_elapsed_ns, cpu_weighted_work, cpu_reference_ns;
    int prepared_active;
    float prepared_ratio[512];
    uint64_t generation;
    int gpu_misses, feedback_apply, feedback_used;
    mana_engine41_cost_bucket cost[MANA_ENGINE41_BATCH_TOKENS];
};
// Verify layout across independently compiled CPU, route and feedback objects.
// Internal linkage ensures each translation unit reports its own actual layout.
static constexpr uint64_t mana_engine41_selection_abi_signature(){
    uint64_t h=1469598103934665603ull;
    const size_t fields[]={sizeof(mana_engine41_device_selection),alignof(mana_engine41_device_selection),
        sizeof(mana_engine41_cost_bucket),offsetof(mana_engine41_device_selection,cost),
        offsetof(mana_engine41_device_selection,generation),offsetof(mana_engine41_device_selection,cpu_elapsed_ns),
        offsetof(mana_engine41_device_selection,prepared_ratio),offsetof(mana_engine41_device_selection,storage_presence),MANA_ENGINE41_ROUTED_EXPERTS,MANA_ENGINE41_BATCH_TOKENS};
    for(size_t n:fields)h=(h^n)*1099511628211ull;return h;
}
extern "C" uint64_t mana_engine41_route_selection_abi();
extern "C" uint64_t mana_engine41_feedback_selection_abi();
extern "C" uint64_t mana_engine41_hybrid_selection_abi();
// GPU integration owns fixed pinned mailboxes. CPU callbacks never invoke CUDA.
struct mana_engine41_demand_request;
struct mana_engine41_hybrid_mailbox {
    mana_engine41_demand_request* demand=nullptr;
    float * input;
    float * output;
    int * positions;
    void (*compute)(void *);
    void * owner;
    int hidden;
    int tokens=1;
    bool device_dispatch=false;
    mana_engine41_device_selection* selection=nullptr;
};
extern "C" void mana_engine41_hybrid_register(int layer,mana_engine41_hybrid_mailbox* box);
extern "C" void mana_engine41_hybrid_destroy();

extern "C" void mana_engine41_hybrid_early(ggml_backend_t,int,const ggml_tensor*);

extern "C" double mana_engine41_hybrid_bandwidth();

extern "C" int mana_engine41_hybrid_service_error();

extern "C" mana_engine41_device_selection* mana_engine41_hybrid_device_selection(int layer);

enum mana_engine41_feedback_stage {MANA_ENGINE41_FB_BEGIN,MANA_ENGINE41_FB_GATHER_BEGIN,MANA_ENGINE41_FB_GATHER_END,MANA_ENGINE41_FB_GPU_END,MANA_ENGINE41_FB_CPU_END,MANA_ENGINE41_FB_MERGE_END,MANA_ENGINE41_FB_STAGES};
extern "C" void mana_engine41_feedback_initialize(int,mana_engine41_hybrid_mailbox*);
extern "C" void mana_engine41_feedback_mark(int,int,void*);
extern "C" void mana_engine41_feedback_poll();
extern "C" void mana_engine41_feedback_supply_done(int);
extern "C" void mana_engine41_feedback_overlap_stats(uint64_t*,double*);
extern "C" void mana_engine41_feedback_destroy();
extern "C" void mana_engine41_feedback_critical_stats(double*);
extern "C" void mana_engine41_feedback_stats(uint64_t*,double*);

extern "C" void mana_engine41_feedback_cpu_done(mana_engine41_hybrid_mailbox*);

extern "C" void mana_engine41_hybrid_set_request(int,mana_engine41_demand_request*);
extern "C" void mana_engine41_hybrid_request_active(bool);

extern "C" const char* mana_engine41_hybrid_result_delivery();
