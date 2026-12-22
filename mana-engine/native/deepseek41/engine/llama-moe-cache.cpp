#include "prefill_residency.h"
#include "joint_graph.h"
#include "device_route.h"
#include "hybrid.h"
#include "pager.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "llama-moe-cache.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mana_engine41 { void credit_prefill_workset(const ggml_tensor *,int,int,double); }
namespace {

// LRU of the experts of a group of layers, the slot of each expert is kept in the slot map of its layer
#include "gpu_policy.inc"

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
        bool device_active=false; bool device_map_stale=false; bool host_active=false;
        int work_layer=-1;unsigned work_mask=0;std::vector<int> work_experts;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * graph_map = nullptr;
        mana_engine41_graph_route route;
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    uint64_t host_trace=1469598103934665603ull, host_decode_calls=0, joint_supply_calls=0;
    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, int32_t> layer_of; // slot map -> layer

    struct prefix_fill {int mask=0;std::vector<std::pair<int32_t,int32_t>> items;};
    std::unordered_map<int,prefix_fill> prefix_fills;
    bool graph_ready=false;
    int64_t prepared_tokens=0;
    uint64_t prepared_epoch=0;
    std::vector<int32_t> ids;
    std::vector<int32_t> dispatch_slots;
    std::vector<moe_cache_lru::fill> fills;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // one extra slot at the end, CUDA MMQ can read past the last expert
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + (mana_engine41::hybrid_quota()?2:1)), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }


        const char * batch_env=std::getenv("MANA_ENGINE41_CACHE_BATCH");
        const int working_batch=batch_env?std::max(1,std::min(6,std::atoi(batch_env))):1;
        std::vector<size_t> minimum(devices.size(),0);
        if(working_batch>1)for(const group&g:groups){
            int need=std::min<int>(g.layers.size()*g.ref[0]->ne[2],working_batch*n_expert_used);
            minimum[g.id]+=alloc_size(g,need+1);
        }
        // Reserve the verification working set of every quantization group first.
        // This prevents a small mixed-precision group from falling back to streaming.
        // If the budget cannot fit it, preserve the bounded single-token policy.
        
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];

            const size_t device_budget=(size_t)((double)size*d.split/split_sum);
            const int need=std::min<int>(g.layers.size()*n_expert,working_batch*n_expert_used);
            const bool reserve=working_batch>1 && minimum[g.id]<=device_budget;
            const size_t budget=reserve
                ? alloc_size(g,need+1)+(size_t)((double)(device_budget-minimum[g.id])*g.host_bytes/d.host_bytes)
                : (size_t)((double)device_budget*g.host_bytes/d.host_bytes);
        
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + (mana_engine41::hybrid_quota()?2:1)) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size()) + g.layers.size();
            n_tensors_host  += g.layers.size();
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + (mana_engine41::hybrid_quota()?2:1));
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots+(mana_engine41::hybrid_quota()?1:0), bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.graph_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.graph_map,"mana_engine41.route_map.%d",il);
                l.graph_map->extra=&l.route;
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = il;
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        if (model.hparams.no_alloc) {
            // only used to measure the memory use, see llama_context::memory_breakdown
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.buf.reset(ggml_backend_buft_alloc_buffer(d.buft, 0));
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    t->buffer = d.buf.get();
                }
            }
            buf_host.reset(ggml_backend_buft_alloc_buffer(buft_host, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx_host.get()); t != nullptr; t = ggml_get_next_tensor(ctx_host.get(), t)) {
                t->buffer = buf_host.get();
            }
        } else {
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), d.buft));
                if (!d.buf) {
                    throw std::runtime_error("failed to allocate the MoE cache buffers");
                }
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
            buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), buft_host));
            if (!buf_host) {
                throw std::runtime_error("failed to allocate the MoE cache buffers");
            }
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // all slots are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        g.lru.slot_map[il] = (int32_t *) layers[il].slot_map->data;
                    }
                }
            }
        }

        if (!model.hparams.no_alloc && mana_engine41::hybrid_quota()) {
            for (size_t il=0;il<layers.size();++il) if (layers[il].ig>=0 && std::strncmp(layers[il].experts[0]->name,"dspark.",7)!=0)
                mana_engine41::hybrid_layer((int)il,layers[il].experts,model.hparams.swiglu_clamp_exp[il],model.arch==LLM_ARCH_OPENAI_MOE,model.layers[il].ffn_gate_exps_b,model.layers[il].ffn_up_exps_b);
        }
        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]));
                }
            }
        }
    }

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    ~impl() {
        log_stats();
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) {
        // Output gathers can shrink the last MoE to one row even in an 8K
        // batch. Never let that row dispatch to the mutable decode slot map
        // while weights or checkpoints occupy the backing rows.
        if (mana_engine_residency::pool.uses_temporary_banks()) return nullptr;
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        return graph_ready && n_tokens<=prepared_tokens ? l.graph_map : l.slot_map;
    }


    #include "prefill_banks.inc"

    bool prefetch_prefill(ggml_backend_t backend,const ggml_tensor * w,const std::vector<int32_t> & selected) {
        const char *handoff=std::getenv("MANA_ENGINE41_PREFILL_HANDOFF");
        acquire_banks(backend,handoff&&std::atoi(handoff)!=0&&!workset_enabled());
        auto it=bindings.find(w);if(it==bindings.end())return false;
        const auto & b=it->second;auto & g=groups[layers[b.il].ig];
        if(backend!=devices[g.id].backend)return false;
        if(g.device_active && g.device_map_stale) {
            ggml_backend_synchronize(backend);
            if(!mana_engine41::device_route_export(g.banks[0],g.layers,g.lru.slot_map,g.lru.n_expert))return false;
            g.device_map_stale=false;
        }
        const auto * slots=g.lru.slot_map[b.il];
        std::vector<int32_t> missing;missing.reserve(selected.size());
        for(int e:selected) {
            if(e<0 || e>=w->ne[2])throw std::runtime_error("prefill expert out of range");
            if(!slots || slots[e]<0)missing.push_back(e);
            else if(g.work_layer==b.il)mana_engine41::credit_prefill_workset(w,e,1,1.0);
        }
        mana_engine41::record_prefill_filter(selected.size()-missing.size(),w->nb[2]);
        issue_projections(b,w,missing);
        return true;
    }


    bool workset_enabled() const {
        const char* flag=std::getenv("MANA_ENGINE_PREFILL_WORKSET");
        return mana_engine_joint::active()&&flag&&std::atoi(flag)>0;
    }
    void clear_workset(group&g){
        if(g.work_layer>=0)for(int e:g.work_experts)g.lru.slot_map[g.work_layer][e]=-1;
        g.work_layer=-1;g.work_mask=0;g.work_experts.clear();
    }
    void admit_workset(ggml_backend_t backend,const ggml_tensor*src,ggml_tensor*full,const int32_t*counts){
        auto it=bindings.find(src);if(it==bindings.end())return;
        const binding&b=it->second;auto&g=groups[layers[b.il].ig];
        // A learned decode cache is never modified by this cold-prefill policy.
        if(g.device_active||backend!=devices[g.id].backend)return;
        if(g.work_layer!=b.il){
            clear_workset(g);
            // Grouped worksets take precedence over cold handoff; all slots must be unowned.
            for(int il:g.layers)for(int e=0;e<g.lru.n_expert;++e)
                if(g.lru.slot_map[il][e]>=0)return;
            g.work_layer=b.il;
            for(int e=0;e<src->ne[2];++e)if(counts[e]>0)g.work_experts.push_back(e);
            std::sort(g.work_experts.begin(),g.work_experts.end(),[&](int a,int c){
                return counts[a]!=counts[c]?counts[a]>counts[c]:a<c;
            });
            if(g.work_experts.size()>size_t(g.n_slots))g.work_experts.resize(g.n_slots);
        }
        if(g.work_mask&(1u<<b.ip))return;
        ggml_tensor*bank=g.banks[b.ip];
        for(size_t slot=0;slot<g.work_experts.size();++slot){
            const int e=g.work_experts[slot];
            ggml_reset(ctx_views.get());
            auto*from=ggml_view_3d(ctx_views.get(),full,full->ne[0],full->ne[1],1,full->nb[1],full->nb[2],size_t(e)*full->nb[2]);
            auto*to=ggml_view_3d(ctx_views.get(),bank,bank->ne[0],bank->ne[1],1,bank->nb[1],bank->nb[2],slot*bank->nb[2]);
            ggml_backend_view_init(from);ggml_backend_view_init(to);
            ggml_backend_tensor_copy_async(backend,backend,from,to);
        }
        g.work_mask|=1u<<b.ip;
        if(g.work_mask==((1u<<g.banks.size())-1))
            for(size_t slot=0;slot<g.work_experts.size();++slot)
                g.lru.slot_map[b.il][g.work_experts[slot]]=int(slot);
    }

    void prepare_execution(int64_t n_tokens){
        if(n_tokens<=max_batch)for(auto&g:groups)clear_workset(g);
        uint64_t epoch=mana_engine41::graph_route_epoch();
        if(graph_ready && n_tokens==prepared_tokens && prepared_epoch==epoch)return;
        graph_ready=false;
        if(n_tokens<1||n_tokens>(mana_engine41::hybrid_batch_enabled()?6:1)||!mana_engine41::graph_route_enabled())return;
        for(const auto&l:layers)if(l.ig<0||groups[l.ig].n_slots<n_expert_used*n_tokens)return;
        for(auto&g:groups){
            std::vector<std::vector<ggml_tensor*>> weights;
            for(int il:g.layers)weights.push_back(layers[il].experts);
            for(size_t i=0;i<g.layers.size();++i){int il=g.layers[i];
                if(!mana_engine41::prepare_graph_route(layers[il].route,backend(il),weights,g.banks,g.n_slots,(int)i))return;
            }
            if(!g.device_active&&!prefix_fills.empty()){
                ggml_backend_synchronize(backend(g.layers.front()));
                if(!mana_engine41::device_route_import(g.banks[0],g.layers,g.lru.slot_map,g.lru.n_expert))throw std::runtime_error("prefill graph import failed");
            }
            g.device_active=true;g.device_map_stale=true;
        }
        prepared_epoch=mana_engine41::graph_route_epoch();prepared_tokens=n_tokens;graph_ready=true;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }


    // Large prefill works in temporary full-layer banks. Preserve a bounded,
    // balanced selection by device-to-device copy before those banks are reused.
    void admit_prefill(ggml_backend_t backend,const ggml_tensor*src,ggml_tensor*full,const int32_t*counts){
        auto seed_host=[&](){
            if(!mana_engine41::prefill_host_seed_active())return;
            auto found=bindings.find(src);if(found==bindings.end())return;
            const auto&binding=found->second;auto&group=groups[layers[binding.il].ig];
            std::vector<int32_t> gpu_experts;
            if(!group.device_map_stale)for(int e=0;e<group.lru.n_expert;++e)
                if(group.lru.slot_map[binding.il][e]>=0)gpu_experts.push_back(e);
            auto pending=prefix_fills.find(binding.il);
            if(pending!=prefix_fills.end()&&pending->second.mask)
                for(auto item:pending->second.items)if(std::find(gpu_experts.begin(),gpu_experts.end(),item.first)==gpu_experts.end())gpu_experts.push_back(item.first);
            mana_engine41::prefix_host_seed(src,counts,gpu_experts);
        };
        if(mana_engine_residency::pool.blocked(backend)){seed_host();return;}
        if(workset_enabled()){admit_workset(backend,src,full,counts);seed_host();return;}
        const char*enable=std::getenv("MANA_ENGINE41_PREFILL_HANDOFF");
        if(!enable||std::atoi(enable)==0){seed_host();return;}
        auto it=bindings.find(src);if(it==bindings.end())return;
        const binding&b=it->second;auto&g=groups[layers[b.il].ig];
        // Preserve the learned decode cache on later requests. Prefix admission
        // only initializes groups that have not executed device routing yet.
        if(g.device_active||g.host_active){seed_host();return;}
        auto&pending=prefix_fills[b.il];
        if(pending.mask&(1<<b.ip))pending={};
        if(pending.mask==0){
            int local=(int)(std::find(g.layers.begin(),g.layers.end(),b.il)-g.layers.begin());
            int first=g.n_slots*local/(int)g.layers.size(),last=g.n_slots*(local+1)/(int)g.layers.size();
            std::vector<int32_t> ranked;
            for(int32_t e=0;e<src->ne[2];++e)if(counts[e]>0)ranked.push_back(e);
            std::sort(ranked.begin(),ranked.end(),[&](int32_t a,int32_t c){return counts[a]!=counts[c]?counts[a]>counts[c]:a<c;});
            if(ranked.size()>size_t(last-first))ranked.resize(last-first);
            g.lru.erase_seed_range(first,last);
            for(size_t k=0;k<ranked.size();++k)pending.items.emplace_back(ranked[k],first+(int)k);
        }
        ggml_tensor*bank=g.banks[b.ip];
        for(auto choice:pending.items){
            ggml_reset(ctx_views.get());
            auto*from=ggml_view_3d(ctx_views.get(),full,full->ne[0],full->ne[1],1,full->nb[1],full->nb[2],size_t(choice.first)*full->nb[2]);
            auto*to=ggml_view_3d(ctx_views.get(),bank,bank->ne[0],bank->ne[1],1,bank->nb[1],bank->nb[2],size_t(choice.second)*bank->nb[2]);
            ggml_backend_view_init(from);ggml_backend_view_init(to);
            ggml_backend_tensor_copy_async(backend,backend,from,to);
        }

        pending.mask|=1<<b.ip;
        if(pending.mask==((1<<g.banks.size())-1))for(auto choice:pending.items)g.lru.publish_seed(b.il,choice.first,choice.second);
        seed_host();
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const char *handoff=std::getenv("MANA_ENGINE41_PREFILL_HANDOFF");
        acquire_banks(backend,handoff&&std::atoi(handoff)!=0&&!workset_enabled());
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        if (g.device_active && g.device_map_stale) {
            ggml_backend_synchronize(backend);
            if(!mana_engine41::device_route_export(g.banks[0],g.layers,g.lru.slot_map,g.lru.n_expert))return 0;
            g.device_map_stale=false;
        }
        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] < 0) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        mana_engine41::verify_prefill_cache(backend,w,bank,e,n,slots);
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        if(g.work_layer==b.il)mana_engine41::credit_prefill_workset(w,int(e),int(n),1.0);
        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);
        mana_engine41::record_prefill_cache(ggml_nbytes(src_view));

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il = it->second;
        const layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // The last output gather can reduce a full prefill batch to one
        // decode row. Return every payload before its slot lookup can run.
        auto &loan=mana_engine_residency::pool;
        if(loan.streaming && loan.enabled && !loan.suspended)loan.give_back();

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, but only if the split already has inputs
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        std::vector<std::vector<ggml_tensor*>> host_weights;
        for(int lidx:g.layers)host_weights.push_back(layers[lidx].experts);
        int local_layer=(int)(std::find(g.layers.begin(),g.layers.end(),il)-g.layers.begin());
        const ggml_tensor * device_activation=nullptr;
        if(mana_engine41::hybrid_quota())for(int i=0;i<n_nodes;++i){auto*n=ggml_graph_node(graph,i);
            if(n->op==GGML_OP_MUL_MAT_ID && n->src[0]==bindings.at(l.experts[1]).cached){device_activation=n->src[1];break;}}
        if(!g.device_active&&!prefix_fills.empty()){
            mana_engine41_graph_route temporary;
            if(mana_engine41::prepare_graph_route(temporary,backend,host_weights,g.banks,g.n_slots,local_layer)){
                ggml_backend_synchronize(backend);
                if(!mana_engine41::device_route_import(g.banks[0],g.layers,g.lru.slot_map,g.lru.n_expert))throw std::runtime_error("prefill eager import failed");
                g.device_active=true;
            }
        }
        if(mana_engine41::device_route(backend,host_weights,g.banks,g.n_slots,local_layer,sel,dst,device_activation)){
            g.device_active=true;g.device_map_stale=true;return true;
        }
        if(g.device_active){
            ggml_backend_synchronize(backend);
            mana_engine41::device_route_drop(g.banks[0]);
            auto maps=g.lru.slot_map;
            g.lru.init((int)layers.size(),g.lru.n_expert,g.n_slots);
            g.lru.slot_map=maps;
            for(auto*m:maps)if(m)std::fill(m,m+g.lru.n_expert,-1);
            g.device_active=false;
        }
        ids.resize(ggml_nelements(sel));
        mana_engine41::fetch_ids(backend, sel, ids.data(), ids.size());

        mana_engine41::release_uploads();
        std::vector<int32_t> cpu_ids, gpu_ids;
        size_t expert_bytes=0;for(auto*w:l.experts)expert_bytes+=w->nb[2];
        int misses=0;for(int e:ids)misses+=g.lru.slot_map[il][e]<0;
        const bool is_target=std::strncmp(l.experts[0]->name,"dspark.",7)!=0;
        int quota=is_target && ids.size()==(size_t)n_expert_used?mana_engine41::hybrid_selected_quota(il,misses,expert_bytes):0;
        if(mana_engine41::hybrid_automatic()) {
            // Leave higher-ranked misses eligible for GPU admission; their demand
            // tends to repeat. Output/reduction positions remain the original ones.
            for(auto i=ids.rbegin();i!=ids.rend()&&quota>0;++i)if(g.lru.slot_map[il][*i]<0){cpu_ids.push_back(*i);--quota;}
            for(int e:ids)if(std::find(cpu_ids.begin(),cpu_ids.end(),e)==cpu_ids.end())gpu_ids.push_back(e);
        } else for(int e:ids){if(quota>0&&g.lru.slot_map[il][e]<0){cpu_ids.push_back(e);--quota;}else gpu_ids.push_back(e);}
        const char* joint_flag=std::getenv("MANA_ENGINE41_HOST_JOINT_SUPPLY");
        const bool joint_supply=is_target && ids.size()==(size_t)n_expert_used && joint_flag && std::atoi(joint_flag);
        if(is_target && !joint_supply)mana_engine41::hybrid_prepare(il,ids,cpu_ids);
        size_t n_hit = 0;
        g.host_active=true;
        if (!g.lru.plan(il, gpu_ids.data(), gpu_ids.size(), fills, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }

        // Only supply ordering changes: original CPU selection and GPU LRU plan above.
        // The existing bounded I/O pool deduplicates in-flight cache reads. Its leases
        // survive GPU copies; release_uploads drains every future before retirement.
        if(joint_supply){
            std::vector<int32_t> demand=cpu_ids;
            for(const auto&fill:fills)if(std::find(demand.begin(),demand.end(),fill.expert)==demand.end())demand.push_back(fill.expert);
            mana_engine41::prefetch_experts(l.experts,demand);
            mana_engine41::hybrid_prepare(il,ids,cpu_ids);
            ++joint_supply_calls;
        }
        if(is_target && ids.size()==(size_t)n_expert_used){
            auto mix=[&](uint64_t v){host_trace^=v;host_trace*=1099511628211ull;};
            ++host_decode_calls;mix(il);mix(ids.size());for(int e:ids)mix(e);
            mix(cpu_ids.size());for(int e:cpu_ids)mix(e);
            mix(fills.size());for(const auto&fill:fills){mix(fill.expert);mix(fill.slot);}
        }
        if(is_target && mana_engine41::hybrid_quota() && ids.size()==(size_t)n_expert_used) {
            const ggml_tensor * activation=nullptr;
            for(int i=0;i<n_nodes;++i){auto*n=ggml_graph_node(graph,i);
                if(n->op==GGML_OP_MUL_MAT_ID && n->src[0]==bindings.at(l.experts[1]).cached){activation=n->src[1];break;}}
            GGML_ASSERT(activation != nullptr);
            mana_engine41_hybrid_early(backend,il,activation);
        }
        std::vector<int32_t> missing;
        for (const auto & fill : fills) missing.push_back(fill.expert);
        if(!joint_supply)mana_engine41::prefetch_experts(l.experts, missing);

        std::vector<std::pair<int32_t,int32_t>> selected;
        for (const auto & fill : fills) selected.emplace_back(fill.expert,fill.slot);
        size_t bytes=0;
        for (size_t ip=0;ip<l.experts.size();++ip) {
            mana_engine41::upload_selected(backend,l.experts[ip],g.banks[ip],selected);
            bytes+=fills.size()*l.experts[ip]->nb[2];
        }

        mana_engine41::verify_selected(backend,l.experts,g.banks,gpu_ids,g.lru.slot_map[il]);
        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size();
        st.bytes  += bytes;
        mana_engine41::record_gpu(n_hit, fills.size(), bytes);

        // the next copy synchronizes the backend before it changes the slot map again
        dispatch_slots.assign((const int32_t*)src->data,(const int32_t*)src->data+ggml_nelements(src));
        for(int e:cpu_ids)dispatch_slots[e]=g.n_slots;
        ggml_backend_tensor_set_async(backend, dst, dispatch_slots.data(), 0, ggml_nbytes(src));
        // The next layer may wait on another backend's stream.
        if(devices.size()>1)ggml_backend_synchronize(backend);

        return true;
    }

    void log_stats() const {
        std::fprintf(stderr,"HOST_SUPPLY_AUDIT %llu %llu %llu\n",(unsigned long long)host_decode_calls,(unsigned long long)joint_supply_calls,(unsigned long long)host_trace);
        std::fflush(stderr);
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu, hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size) :
    pimpl(new impl(model, backends, bufts, size)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl->get_slot_map(il, n_tokens, n_expert_used);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}

void llama_moe_cache::prepare_execution(int64_t n_tokens){pimpl->prepare_execution(n_tokens);}
uint64_t llama_moe_cache::graph_route_epoch() const{return mana_engine41::graph_route_epoch() | (pimpl->graph_ready ? (1ull<<63):0);}

bool llama_moe_cache::prefetch_prefill(ggml_backend_t b,const ggml_tensor * w,const std::vector<int32_t> & s){return pimpl->prefetch_prefill(b,w,s);}

void llama_moe_cache::admit_prefill(ggml_backend_t b,const ggml_tensor*s,ggml_tensor*d,const int32_t*f){pimpl->admit_prefill(b,s,d,f);}
