#pragma once
#include "ggml-backend.h"
#include <cstdint>
#include <cstddef>
#include "demand_route.h"
struct mana_engine41_device_group;
extern "C" mana_engine41_device_group * mana_engine41_device_create(const void **, int, int, int, void **, const size_t *);
extern "C" void mana_engine41_device_destroy(mana_engine41_device_group *);
extern "C" void mana_engine41_device_enable_demand(mana_engine41_device_group *, mana_engine41_demand_service, void *, bool audit);
extern "C" void * mana_engine41_demand_stage_create(size_t bytes, const void ** mapped);
extern "C" void mana_engine41_demand_stage_destroy(void *);
extern "C" void mana_engine41_device_route(mana_engine41_device_group *, ggml_backend_t, const ggml_tensor *, ggml_tensor *, int, const ggml_tensor * =nullptr, int =-1, double =0, int =0, bool =false);
extern "C" void mana_engine41_device_stats(mana_engine41_device_group *, uint64_t *);
extern "C" bool mana_engine41_device_pointer(const void *, const void **);


extern "C" void mana_engine41_device_export(mana_engine41_device_group *, int32_t *, size_t);

struct mana_engine41_graph_route {
    mana_engine41_device_group* group=nullptr;
    ggml_backend_t backend=nullptr;
    int layer=0,global_layer=-1,quota=0;
    double cpu_ns=0;
    bool automatic=false,audit=false;
};
extern "C" bool mana_engine41_graph_route_node(const ggml_tensor*);
extern "C" void mana_engine41_graph_route_execute(ggml_tensor*);
extern "C" uint64_t mana_engine41_device_epoch();
extern "C" void mana_engine41_device_invalidate();
extern "C" void mana_engine41_graph_route_stats(uint64_t*);
extern "C" void mana_engine41_device_audit_stats(mana_engine41_device_group*,uint64_t*);
// Optional request-boundary diagnostic. No per-layer host readback is added.
extern "C" bool mana_engine41_device_demand_stats(mana_engine41_device_group*,uint64_t*);

extern "C" void mana_engine41_device_import(mana_engine41_device_group*,const int32_t*,size_t);

extern "C" size_t mana_engine41_device_victim(mana_engine41_device_group*,size_t);
extern "C" size_t mana_engine41_device_primary_bytes(mana_engine41_device_group*);
extern "C" void mana_engine41_device_victim_stats(mana_engine41_device_group*,uint64_t*);

extern "C" void mana_engine41_device_host_mask(mana_engine41_device_group*,const unsigned*);

extern "C" void mana_engine41_device_ready_stats(mana_engine41_device_group*,uint64_t*);
