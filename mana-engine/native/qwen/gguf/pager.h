#pragma once
#include "execution_control.h"
#include "ggml-backend.h"
#include <cstdint>
#include <string>
#include <vector>
#include <utility>
struct mana_engine41_graph_route;
namespace mana_engine41 {
void set_layer_split(bool enabled);
void configure(const std::string & manifest, size_t ram_bytes, size_t engram_bytes, int io_threads, bool retained);
bool active();
void cache_phase(bool decode);
bool experts_resident();
void enable_adaptive_ram(size_t ceiling, size_t headroom);
void set_ram_limit(size_t ceiling);
std::string preload_experts(void (*progress)(size_t,size_t)=nullptr);
bool device_route(ggml_backend_t backend,const std::vector<std::vector<ggml_tensor*>>& weights,const std::vector<ggml_tensor*>& banks,int slots,int layer,const ggml_tensor*ids,ggml_tensor*dst,const ggml_tensor*activation);
bool graph_route_enabled();
uint64_t graph_route_epoch();
bool prepare_graph_route(mana_engine41_graph_route&,ggml_backend_t,const std::vector<std::vector<ggml_tensor*>>&,const std::vector<ggml_tensor*>&,int,int);
void device_route_drop(const ggml_tensor*bank);
bool device_route_export(const ggml_tensor*bank,const std::vector<int32_t>&layers,const std::vector<int32_t*>&maps,int experts);
void record_prefill_cache(size_t bytes);
void verify_prefill_cache(ggml_backend_t backend,const ggml_tensor*source,ggml_tensor*bank,int64_t expert,int64_t count,const int32_t*slots);
void fetch_ids(ggml_backend_t backend, const ggml_tensor * source, int32_t * output, size_t count);
void upload_selected(ggml_backend_t backend, const ggml_tensor * source, ggml_tensor * destination,
                     const std::vector<std::pair<int32_t,int32_t>> & selections);
// Optional byte-for-byte bank audit; disabled for normal generation.
void verify_gpu_experts(bool enabled);
void verify_selected(ggml_backend_t backend, const std::vector<ggml_tensor*>& source,
                     const std::vector<ggml_tensor*>& banks, const std::vector<int32_t>& ids, const int32_t* slots);
void shutdown();
void lazy_loading(bool enabled);
bool lazy_expert(const std::string & name);
void release_uploads(bool graph_boundary=false);
void upload(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, size_t offset, size_t size, size_t dst_offset);
void prefetch_experts(const std::vector<ggml_tensor *> & weights, const std::vector<int32_t> & experts);
bool gather_rows(const ggml_tensor * tab, const int32_t * ids, int64_t count, float * out);
std::string statistics();
void enable_pinned_ram(size_t ceiling);
void profiler(bool start);
void record_gpu(size_t hits, size_t misses, size_t bytes);
const void * cpu_acquire(const ggml_tensor * tensor, int64_t expert, void ** handle);
void cpu_release(void * handle);
}

namespace mana_engine41 { void prefill_credit(const ggml_tensor*,const int32_t*,size_t); }

namespace mana_engine41 { bool device_route_import(const ggml_tensor*,const std::vector<int32_t>&,const std::vector<int32_t*>&,int); }

namespace mana_engine41 { std::string prefix_seed_statistics(); void joint_hold_anchors(); void prefix_host_seed(const ggml_tensor*,const int32_t*,const std::vector<int32_t>&); }

namespace mana_engine41 {void cold_prefix_routes(const ggml_tensor*,const int32_t*,size_t);}

namespace mana_engine41 { bool phase_residency_supported(int layers); }

namespace mana_engine41 { void reset_phase_seed(); bool prefill_host_seed_active(); void joint_hold_anchors(); std::string prefix_seed_statistics(); void cold_prefix_routes(const ggml_tensor*,const int32_t*,size_t); void prefix_host_seed(const ggml_tensor*,const int32_t*,const std::vector<int32_t>&); }

namespace mana_engine41 { bool managed_payload(const ggml_tensor*); bool metadata_detach_allowed(); void allow_metadata_detach(bool); void record_metadata_reservation(size_t,size_t); }

namespace mana_engine41 { size_t phase_victim_cache(size_t bytes); }
