// Included inside llama_moe_cache::impl for every route width. Only the
// n_slots payload rows can be lent. The extra MMQ padding rows stay private.
void acquire_banks(ggml_backend_t backend,bool progressive) {
    auto &root=mana_engine_residency::pool;
    if(!root.enabled||root.suspended||!root.cuda(backend))return;
    auto &p=root.lane(backend);
    if(!p.enabled||!p.refresh)return;
    auto local_group=[&](const group &g){return g.n_slots&&devices[g.id].backend==backend;};
    if(!p.backend){
        void *payload=nullptr;
        ggml_backend_synchronize(backend);
        for(auto &g:groups){
            if(!local_group(g))continue;
            if(g.layers.empty() || g.banks.empty() ||
               !std::is_sorted(g.layers.begin(),g.layers.end())){p.enabled=false;return;}
            if(g.device_active&&g.device_map_stale){
                if(!mana_engine41::device_route_export(g.banks[0],g.layers,g.lru.slot_map,g.lru.n_expert)){
                    p.enabled=false;return;
                }
                g.device_map_stale=false;
            }
            p.hot |= g.device_active;
            for(auto t:g.banks)if(!t||!t->data||!t->nb[2]||ggml_nbytes(t)/t->nb[2]<size_t(g.n_slots)){
                p.enabled=false;return;
            }
            payload=g.banks.front()->data;
            for(int il:g.layers){
                if(!g.lru.slot_map[il]||layers[il].experts.size()!=g.banks.size()){p.enabled=false;return;}
                for(int e=0;e<g.lru.n_expert;e++)p.hot |= g.lru.slot_map[il][e]>=0;
            }
        }
        if(!payload)return;
        p.begin(backend,payload);
        p.sliding=progressive&&!p.hot&&!p.streaming&&!root.distributed&&p.ends.size()>1;
    }
    if(backend!=p.backend)throw std::runtime_error("unexpected device change in prefill");
    ggml_backend_synchronize(backend);
    // The final group's slice is the only part a progressive handoff cannot
    // overwrite before the last snapshot has been consumed.
    auto boundary=[](const group &g,int layer){
        auto n=std::lower_bound(g.layers.begin(),g.layers.end(),layer)-g.layers.begin();
        return int(int64_t(g.n_slots)*n/g.layers.size());
    };
    const bool first=p.state.empty()&&p.leased_bytes==0;
    if(first){
        size_t space=0;
        for(auto &g:groups)if(local_group(g)){
            int base=p.hot?g.n_slots*3/4:0;
            for(auto t:g.banks)space+=(g.n_slots-base)*t->nb[2];
        }
        // Even a completely populated bank needs payload room. Keep at
        // least half of its loan for experts and spill excess live roots.
        p.state_limit=std::min(p.state_limit,space/2);
        // Leave room for later GPUs. A cut that cannot use a local slice
        // falls back to its host checkpoint, never a remote device pointer.
        if(root.distributed)p.state_limit=std::min(p.state_limit,space/3);
    }
    size_t left=p.state_limit;
    p.weights.clear();
    size_t leased=0;
    for(auto &g:groups){
        if(!local_group(g))continue;
        // Preserve the leading three quarters of a warm cache. The decoder's
        // device map stays frozen, and only the host lookup mirror is masked.
        const int base=p.hot?g.n_slots*3/4:0;
        int start=p.sliding?boundary(g,p.end):base;
        int tail=p.sliding?boundary(g,p.ends[p.ends.size()-2]):base;
        if(first&&p.hot){
            for(int il:g.layers)for(int e=0;e<g.lru.n_expert;++e){
                auto &slot=g.lru.slot_map[il][e];
                if(slot<base)continue;
                if(slot>=g.n_slots)throw std::runtime_error("invalid cached expert slot");
                p.evicted.push_back({&slot,slot,size_t(e),g.banks,layers[il].experts});
                slot=-1;
            }
        }
        for(auto t:g.banks){
            auto *ptr=static_cast<uint8_t*>(t->data);
            size_t stride=t->nb[2],last=size_t(g.n_slots)*stride,cut=size_t(tail)*stride;
            size_t take=std::min(left,last-cut);
            if(first&&take)p.state.push_back({ptr+last-take,take});
            left-=take;
            leased+=last-base*stride;
            size_t off=start*stride;
            if(off<last-take)p.weights.push_back({ptr+off,last-take-off});
        }
    }
    if(first){
        p.leased_bytes=leased;
        p.state_limit-=left;
        p.per_chunk=p.state_limit/p.chunks;
        if(root.distributed)root.remaining_state-=p.state_limit;
        // Use as much of the lease as possible for experts on small devices.
        // Partial state always has an exact, budget-checked host fallback.
    }
    p.refresh=false;
}

void issue_projections(const binding &b,const ggml_tensor *w,const std::vector<int32_t> &missing) {
    auto &p=mana_engine_residency::pool;
    if(p.suspended||!p.bundle||b.ip<0||b.ip>=32){
        mana_engine41::prefetch_experts({const_cast<ggml_tensor *>(w)},missing);
        return;
    }
    unsigned bit=1u<<b.ip;
    if(p.last_layer!=b.il || (p.mask&bit) || p.selected!=missing){
        p.last_layer=b.il;p.selected=missing;p.mask=0;
        std::vector<ggml_tensor *> targets{const_cast<ggml_tensor *>(w)};
        for(auto *t:layers[b.il].experts)if(t&&t!=w&&t->ne[2]==w->ne[2])targets.push_back(t);
        if(!missing.empty()){mana_engine41::prefetch_experts(targets,missing);++p.bundles;}
    }
    p.mask|=bit;
}
