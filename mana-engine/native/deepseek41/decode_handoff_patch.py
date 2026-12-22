"""Carry actual prefill GPU weights into the shared captured decode cache.
Uniform per-layer reservations avoid letting a sequential scan occupy every slot.
Only experts selected by the current prompt are admitted, in frequency order.
"""
DECLARATION = r'''
namespace mana_engine41 { bool device_route_import(const ggml_tensor*,const std::vector<int32_t>&,const std::vector<int32_t*>&,int); }
'''
DEVICE_DECLARATION = '\nextern "C" void mana_engine41_device_import(mana_engine41_device_group*,const int32_t*,size_t);\n'
DEVICE = r'''
extern "C" void mana_engine41_device_import(mana_engine41_device_group*g,const int32_t*map,size_t count){
    if(count!=size_t(g->layers)*g->experts)throw std::runtime_error("prefill cache import shape differs");
    std::vector<int32_t> keys(g->slots,-1);
    std::vector<double> reuse(count,0);
    for(size_t key=0;key<count;++key){int slot=map[key];
        if(slot<0)continue;
        if(slot>=g->slots||keys[slot]>=0)throw std::runtime_error("prefill cache has duplicate/out-of-range slot");
        keys[slot]=(int32_t)key;reuse[key]=1;
    }
    RC(cudaMemcpy(g->map,map,count*sizeof(int32_t),cudaMemcpyHostToDevice));
    RC(cudaMemcpy(g->keys,keys.data(),keys.size()*sizeof(int32_t),cudaMemcpyHostToDevice));
    RC(cudaMemcpy(g->reuse,reuse.data(),reuse.size()*sizeof(double),cudaMemcpyHostToDevice));
    RC(cudaMemset(g->age,0,g->slots*sizeof(unsigned long long)));
    RC(cudaStreamSynchronize(nullptr));
}
'''
PAGER = r'''
namespace mana_engine41 {
bool device_route_import(const ggml_tensor*bank,const std::vector<int32_t>&layers,const std::vector<int32_t*>&maps,int experts){
    if(!current)return false;auto found=current->device_groups.find(bank);
    if(found==current->device_groups.end()||!found->second)return false;
    std::vector<int32_t> values(layers.size()*experts);
    for(size_t i=0;i<layers.size();++i){int il=layers[i];
        if(il<0||size_t(il)>=maps.size()||!maps[il])throw std::runtime_error("invalid prefill cache import layer");
        std::copy_n(maps[il],experts,values.data()+i*experts);
    }
    mana_engine41_device_import(found->second->gpu,values.data(),values.size());return true;
}
}
'''
METHOD = r'''
    // Large prefill works in temporary full-layer banks. Preserve a bounded,
    // balanced selection by device-to-device copy before those banks are reused.
    void admit_prefill(ggml_backend_t backend,const ggml_tensor*src,ggml_tensor*full,const int32_t*counts){
        const char*enable=std::getenv("MANA_ENGINE41_PREFILL_HANDOFF");
        if(!enable||std::atoi(enable)==0)return;
        auto it=bindings.find(src);if(it==bindings.end())return;
        const binding&b=it->second;auto&g=groups[layers[b.il].ig];
        // Preserve the learned decode cache on later requests. Prefix admission
        // only initializes groups that have not executed device routing yet.
        if(g.device_active)return;
        auto&pending=prefix_fills[b.il];
        if(pending.mask&(1<<b.ip))pending={};
        if(pending.mask==0){
            int local=(int)(std::find(g.layers.begin(),g.layers.end(),b.il)-g.layers.begin());
            int first=g.n_slots*local/(int)g.layers.size(),last=g.n_slots*(local+1)/(int)g.layers.size();
            std::vector<int32_t> ranked;
            for(int32_t e=0;e<src->ne[2];++e)if(counts[e]>0)ranked.push_back(e);
            std::sort(ranked.begin(),ranked.end(),[&](int32_t a,int32_t c){return counts[a]!=counts[c]?counts[a]>counts[c]:a<c;});
            if(ranked.size()>size_t(last-first))ranked.resize(last-first);
            for(int il:g.layers)for(int e=0;e<g.lru.n_expert;++e){int&slot=g.lru.slot_map[il][e];if(slot>=first&&slot<last)slot=-1;}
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
        if(pending.mask==((1<<g.banks.size())-1))for(auto choice:pending.items)g.lru.slot_map[b.il][choice.first]=choice.second;
    }
'''

def change(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)

def cache(s):
    s=change(s,'    bool graph_ready=false;', '    struct prefix_fill {int mask=0;std::vector<std::pair<int32_t,int32_t>> items;};\n    std::unordered_map<int,prefix_fill> prefix_fills;\n    bool graph_ready=false;')
    s=change(s,'            g.device_active=true;g.device_map_stale=true;\n', '''            if(!g.device_active&&!prefix_fills.empty()){
                ggml_backend_synchronize(backend(g.layers.front()));
                if(!mana_engine41::device_route_import(g.banks[0],g.layers,g.lru.slot_map,g.lru.n_expert))throw std::runtime_error("prefill graph import failed");
            }
            g.device_active=true;g.device_map_stale=true;\n''')
    s=change(s,'        if(mana_engine41::device_route(backend,host_weights,', '''        if(!g.device_active&&!prefix_fills.empty()){
            mana_engine41_graph_route temporary;
            if(mana_engine41::prepare_graph_route(temporary,backend,host_weights,g.banks,g.n_slots,local_layer)){
                ggml_backend_synchronize(backend);
                if(!mana_engine41::device_route_import(g.banks[0],g.layers,g.lru.slot_map,g.lru.n_expert))throw std::runtime_error("prefill eager import failed");
                g.device_active=true;
            }
        }
        if(mana_engine41::device_route(backend,host_weights,''')
    s=change(s,'    int64_t copy_experts(',METHOD+'\n    int64_t copy_experts(')
    s+='\nvoid llama_moe_cache::admit_prefill(ggml_backend_t b,const ggml_tensor*s,ggml_tensor*d,const int32_t*f){pimpl->admit_prefill(b,s,d,f);}\n'
    return s

def cache_header(s):
    return change(s,'    int64_t copy_experts(', '    void admit_prefill(ggml_backend_t,const ggml_tensor*,ggml_tensor*,const int32_t*);\n    int64_t copy_experts(')

def context(s):
    a=s.index('bool llama_context::sched_copy_experts(');b=s.index('llm_graph_cb llama_context::graph_get_cb',a)
    part=s[a:b]
    marker='    // group consecutive experts and copy them together'
    assert part.count(marker)==1
    code='    std::vector<int32_t> prefix_counts;\n    const char*handoff=std::getenv("MANA_ENGINE41_PREFILL_HANDOFF");\n    if(handoff&&std::atoi(handoff)>0){\n        prefix_counts.assign(n_expert,0);\n        const int64_t first=std::max(int64_t(0),ids->ne[1]-64);\n        for(int64_t row=first;row<ids->ne[1];++row)for(int64_t rank=0;rank<ids->ne[0];++rank){\n            int e=st.ids_data[row*ids->nb[1]/sizeof(int32_t)+rank*ids->nb[0]/sizeof(int32_t)];\n            if(e<0||e>=n_expert)throw std::runtime_error("invalid prefix route");\n            ++prefix_counts[e];\n        }\n    }\n'
    part=part.replace(marker,code+marker)
    i=part.rindex('    return true;');part=part[:i]+'    if(lctx->moe_cache&&!prefix_counts.empty())lctx->moe_cache->admit_prefill(backend,src,dst,prefix_counts.data());\n'+part[i:]
    return s[:a]+part+s[b:]


