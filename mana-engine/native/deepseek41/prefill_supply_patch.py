"""Architecture-neutral prefill supply; no routing or arithmetic changes.

The cache's large-batch path only reads its GPU banks. Export device-owned
maps at that boundary, and queue only the original encoded host misses.
Small batches and failed exports retain the ordinary demand-read fallback.
"""


def change(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('prefill supply patch anchor: ' + old[:100])
    return text.replace(old, new)


def cache_header(text):
    return change(text, '    void prepare_execution(',
                  '    bool prefetch_prefill(ggml_backend_t, const ggml_tensor *, const std::vector<int32_t> &);\n    void prepare_execution(')


METHODS = r'''
    bool prefetch_prefill(ggml_backend_t backend,const ggml_tensor * w,const std::vector<int32_t> & selected) {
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
        }
        mana_engine41::record_prefill_filter(selected.size()-missing.size(),w->nb[2]);
        mana_engine41::prefetch_experts({const_cast<ggml_tensor *>(w)},missing);
        return true;
    }
'''


def cache(text):
    text = change(text, '    void prepare_execution(int64_t n_tokens){',
                  METHODS + '\n    void prepare_execution(int64_t n_tokens){')
    return text + '\nbool llama_moe_cache::prefetch_prefill(ggml_backend_t b,const ggml_tensor * w,const std::vector<int32_t> & s){return pimpl->prefetch_prefill(b,w,s);}\n'


def context(text):
    return change(text, '    // group consecutive experts and copy them together', r'''
    // Known routes only. Leases and read-ahead are bounded by the existing
    // pager, and GPU hits still use copy_experts() on the destination stream.
    const char * pipeline=std::getenv("MANA_ENGINE_PREFILL_PIPELINE");
    if(pipeline && std::atoi(pipeline)>0) {
        std::vector<int32_t> selected;
        for(int32_t e=0;e<n_expert;++e)if(st.used[e])selected.push_back(e);
        const char * filter=std::getenv("MANA_ENGINE_PREFILL_GPU_FILTER");
        if(!lctx->moe_cache || (filter && std::atoi(filter)==0) ||
           !lctx->moe_cache->prefetch_prefill(backend,src,selected))
            mana_engine41::prefetch_experts({const_cast<ggml_tensor *>(src)},selected);
    }
    // group consecutive experts and copy them together''')
