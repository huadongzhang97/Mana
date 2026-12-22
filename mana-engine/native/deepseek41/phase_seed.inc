// Shared single-call phase protection and bounded route-derived bootstrap.
static bool prefix_bootstrap=false;
static size_t prefix_projection_count=0;
bool prefill_host_seed_active(){return prefix_bootstrap&&current&&current->residency_active;}
static std::unordered_map<const ggml_tensor*,std::vector<int32_t>> cold_prefix_counts;
void cold_prefix_routes(const ggml_tensor*source,const int32_t*counts,size_t n){
    if(prefill_host_seed_active()&&current->experts.use_demand_history())cold_prefix_counts[source]=std::vector<int32_t>(counts,counts+n);
}
static std::unordered_set<const ggml_tensor*> prefix_seeded_tensors;
void prefix_host_seed(const ggml_tensor*source,const int32_t*counts,const std::vector<int32_t>&gpu_experts){
    if(!prefill_host_seed_active()||joint_weights.empty()||!prefix_projection_count)return;
    auto*t=find(source);if(!t)return;
    auto&c=current->experts;std::lock_guard<std::mutex> lock(c.mutex);
    if(!prefix_seeded_tensors.insert(source).second)return;
    const uint64_t reserve=*std::max_element(joint_weights.begin(),joint_weights.end());
    if(reserve>=c.capacity)return;
    const uint64_t share=(c.capacity-reserve)/prefix_projection_count;
    auto cold=cold_prefix_counts.find(source);
    const bool use_cold=cold!=cold_prefix_counts.end();
    if(use_cold)counts=cold->second.data();
    const double maximum=std::max(1,*std::max_element(counts,counts+source->ne[2]));
    std::vector<int32_t> ranked;
    for(int32_t e=0;e<source->ne[2];++e)if(counts[e]>0&&std::find(gpu_experts.begin(),gpu_experts.end(),e)==gpu_experts.end())ranked.push_back(e);
    std::sort(ranked.begin(),ranked.end(),[&](int32_t a,int32_t b){return counts[a]!=counts[b]?counts[a]>counts[b]:a<b;});
    uint64_t total=0;
    for(auto e:ranked){uint64_t pos=t->offset+e*source->nb[2],begin=pos&~4095ull;size_t bytes=((pos+source->nb[2]+4095)&~4095ull)-begin;
        if(bytes>share-total)continue;key k{t->source.get(),begin,bytes};auto it=c.entries.find(k);if(it==c.entries.end())continue;
        if(c.protect(k)){joint_anchors.push_back(k);joint_anchor_bytes+=bytes;total+=bytes;
            it->second.uses=std::max(it->second.uses,std::min(128.0,2.0+counts[e]));
            if(use_cold&&c.demand_observations==0)c.observe(k).frequency=std::max(c.observe(k).frequency,0.99*counts[e]/maximum);}
    }
    if(joint_anchor_bytes>c.capacity-reserve)throw std::runtime_error("prefix seed exceeded its capacity proof");
}
std::string prefix_seed_statistics(){return json{{"cold_prefix_projections",cold_prefix_counts.size()},{"enabled",prefix_bootstrap},{"projections",prefix_seeded_tensors.size()},{"held_bytes",joint_anchor_bytes},{"held_blocks",joint_anchors.size()}}.dump();}
void joint_hold_anchors(){
    if(!current)throw std::runtime_error("missing managed pager");
    auto&c=current->experts;std::lock_guard<std::mutex> lock(c.mutex);
    c.clear_protection();c.protected_reads.clear();
    const char*flag=std::getenv("MANA_ENGINE_EXPERT_PREFIX_HOST_SEED");if(!flag)flag=std::getenv("MANA_ENGINE_QWEN_PREFIX_HOST_SEED");
    prefix_projection_count=0;
    for(const auto&item:current->tensors){int layer=-1;if(item.first.find("_exps.weight")!=std::string::npos&&std::sscanf(item.first.c_str(),"blk.%d.",&layer)==1&&layer>=0&&size_t(layer)<joint_weights.size())++prefix_projection_count;}
    prefix_bootstrap=flag&&std::atoi(flag)>0&&joint_anchors.empty();prefix_seeded_tensors.clear();cold_prefix_counts.clear();
    for(auto&k:joint_anchors){
        if(!c.entries.count(k))throw std::runtime_error("retained expert disappeared before prefill");
        c.protect(k);++joint_membership_checks;
    }
}
void reset_phase_seed(){prefix_bootstrap=false;prefix_projection_count=0;prefix_seeded_tensors.clear();cold_prefix_counts.clear();}
