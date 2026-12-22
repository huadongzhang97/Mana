#pragma once
#include <cstdint>
#ifdef _WIN32
#define EAGLE_API extern "C" __declspec(dllexport)
#else
#define EAGLE_API extern "C"
#endif
// All buffers/graphs/weight tables are borrowed; keep owners alive through destroy.
// One caller, one CUDA stream. No Python/model callback on the hot path.
struct EagleConfig {
    int32_t layers, experts, hidden, intermediate, topk, vocab, context, max_rows;
    int32_t aux_layers[3], threads;
    float limit;
};
struct EagleReport {
    int32_t status, position, emitted, rounds;
    uint64_t accepted, proposed, cpu_rows, gpu_rows, cpu_groups;
    uint64_t verify_ns, draft_ns, commit_ns, cpu_ns, elapsed_ns;
    uint64_t window_graphs, window_poll_jobs, window_faults;
};
using EagleEmit = int (*)(int64_t,int64_t,uint64_t,void*);
// Demand callback runs only at an absent-expert fault, on the ordinary native
// host thread after CUDA drain. It republishes BOTH complete descriptor tables.
using EagleDemand = int (*)(int32_t,const int64_t*,int32_t,uint64_t*,uint64_t*,void*);
EAGLE_API int eagle_abi();
// functions: CPU create/run/destroy; GPU expert launch/merge/argmax.
EAGLE_API void* eagle_create(const EagleConfig*,const uint64_t* functions,
                           const void* embedding,void* stream);
// kind 0: region [x,states,residual,normalized,routes,probabilities,status]
// kind 1: combine [residual,probabilities,expert_output,x]
// kind 2: head [x,logits,argmax]
// kind 3/4: draft target/hidden [features,state,hidden,argmax,status]
EAGLE_API int eagle_set_graph(void*,int kind,int rows,int layer,uint64_t raw,
                            const uint64_t* pointers,int count);
EAGLE_API int eagle_prepare_windows(void*);
EAGLE_API int eagle_set_window_graph(void*,int enabled);
EAGLE_API int eagle_set_tables(void*,const uint64_t* cpu,const uint64_t* gpu);
EAGLE_API int eagle_verify(void*,const int64_t* ids,int rows,int position,
                          void* logits,void* aux,EagleReport*,EagleDemand,void*);
// Prefix draft KV has already consumed prompt[1:] paired with aux[:-1].
// initial_aux is the final prompt row's three target features, [1,3*hidden].
EAGLE_API int eagle_generate(void*,const void* initial_logits,const void* initial_aux,
    int position,int max_tokens,int depth,const int64_t* eos,int eos_count,
    int64_t* ids,uint64_t* times,int64_t* committed_routes,int force_reject,
    void* final_logits,void* committed_aux,EagleReport*,EagleEmit,void*,EagleDemand,void*);
EAGLE_API int eagle_cancel(void*);
EAGLE_API int eagle_destroy(void*);
EAGLE_API const char* eagle_last_error();
