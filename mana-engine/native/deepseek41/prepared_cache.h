// Included within namespace mana_engine41 by hybrid.cpp. Bounded CPU layout cache.
// Preparation runs at completed-request boundaries, never in a decode callback.
// Clearing may also run at synchronized graph boundaries under RAM pressure.
// Every retained byte is charged to execution_limit.
void hybrid_clear_execution_cache(){
    execution_deferred=0;if(!execution_bytes)return;
    for(auto&j:jobs)if(j){j->prepared.clear();if(j->box.selection){std::fill_n(j->box.selection->prepared_ratio,512,0.f);j->box.selection->prepared_active=0;}for(auto&v:j->prepared_data)v.fill(nullptr);}execution_bytes=0;
}
void hybrid_prepare_execution_cache(){
    if(!execution_limit)return;
    if(!experts_resident()||!phased_mode()||(!cpu_phase_team&&!cpu_spin_team)){hybrid_clear_execution_cache();return;}
    auto started=std::chrono::steady_clock::now();
    const double budget_ms=execution_prepare_budget_ms;
    execution_deferred=0;
    struct candidate{int layer,expert;size_t bytes;double value;};std::vector<candidate> candidates;
    for(int l=0;l<(int)jobs.size();++l)if(jobs[l]){auto&j=*jobs[l];size_t bytes=0;int projections=0;
        for(auto*w:j.weights)if(w->type==GGML_TYPE_IQ1_S){bytes+=size_t(w->ne[0]/256)*w->ne[1]*mana_engine41_prepared_block_bytes();++projections;}
        if(!bytes||j.device_host_weights.empty())continue;
        for(int e=0;e<(int)j.demand.size();++e){if(j.demand[e]>=2)candidates.push_back({l,e,bytes,j.demand[e]*j.cpu_per_expert_ns.load()*projections/bytes});j.demand[e]*=0.5;}
    }
    std::sort(candidates.begin(),candidates.end(),[](const candidate&a,const candidate&b){if(a.value!=b.value)return a.value>b.value;if(a.layer!=b.layer)return a.layer<b.layer;return a.expert<b.expert;});
    std::unordered_set<int> selected;std::vector<candidate> chosen;size_t allocated=0;
    for(auto&c:candidates)if(c.bytes<=execution_limit-allocated){allocated+=c.bytes;chosen.push_back(c);selected.insert(c.layer*65536+c.expert);}
    if(budget_ms==0)for(int l=0;l<(int)jobs.size();++l)if(jobs[l]){auto&cache=jobs[l]->prepared;for(auto it=cache.begin();it!=cache.end();){
        if(!selected.count(l*65536+it->first)){for(auto&v:it->second.data)execution_bytes-=v.size();it=cache.erase(it);}else ++it;
    }}
    for(auto&c:chosen){auto&j=*jobs[c.layer];if(j.prepared.count(c.expert))continue;
        // Keep useful existing layouts when preparation stops early. Evict only
        // enough unselected layouts to admit the next selected expert.
        if(budget_ms>0){
            if(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count()>=budget_ms)break;
            for(int l=0;l<(int)jobs.size() && c.bytes>execution_limit-execution_bytes;++l)if(jobs[l]){
                auto&cache=jobs[l]->prepared;
                for(auto it=cache.begin();it!=cache.end() && c.bytes>execution_limit-execution_bytes;){
                    if(!selected.count(l*65536+it->first)){for(auto&v:it->second.data)execution_bytes-=v.size();it=cache.erase(it);}
                    else ++it;
                }
            }
            if(c.bytes>execution_limit-execution_bytes)continue;
        }
#ifdef _WIN32
        MEMORYSTATUSEX memory{};memory.dwLength=sizeof(memory);if(GlobalMemoryStatusEx(&memory)&&memory.ullAvailPhys<c.bytes+(size_t(2)<<30))break;
#elif defined(__linux__)
        if(mana_engine_linux::available_ram()<c.bytes+(size_t(2)<<30))break;
#endif
        prepared_entry entry;
        try{for(int p=0;p<3;++p)if(j.weights[p]->type==GGML_TYPE_IQ1_S)entry.data[p].resize(size_t(j.weights[p]->ne[0]/256)*j.weights[p]->ne[1]*mana_engine41_prepared_block_bytes());}
        catch(const std::bad_alloc&){break;}
        run_phase_team([&](int ith,int nth,int){for(int p=0;p<3;++p)if(!entry.data[p].empty()){
            size_t blocks=entry.data[p].size()/mana_engine41_prepared_block_bytes(),begin=blocks*ith/nth,end=blocks*(ith+1)/nth;
            mana_engine41_prepare_iq1(entry.data[p].data()+begin*mana_engine41_prepared_block_bytes(),(const char*)j.device_host_weights[c.expert*3+p]+begin*ggml_type_size(GGML_TYPE_IQ1_S),end-begin);
        }},1);
        int projections=0;for(auto&v:entry.data)projections+=!v.empty();entry.factor=projections==3?.56f:projections==2?.74f:.87f;
        j.prepared.emplace(c.expert,std::move(entry));execution_bytes+=c.bytes;++execution_builds;
    }
    for(auto&c:chosen)execution_deferred+=!jobs[c.layer]->prepared.count(c.expert);
    for(auto&j:jobs)if(j&&j->box.selection){auto&s=*j->box.selection;std::fill_n(s.prepared_ratio,512,0.f);s.prepared_active=j->weights[0]->ne[2]<=512;
        for(auto&e:j->prepared)if(e.first<512)s.prepared_ratio[e.first]=e.second.factor;
    }
    execution_prepare_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
}
