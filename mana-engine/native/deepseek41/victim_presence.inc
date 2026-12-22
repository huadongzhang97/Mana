// Residency is a placement hint, never a payload pointer or a correctness gate.
// The observer is detached under the cache mutex before this mapped table is freed.
void configure_presence(bool enabled){
    auto*s=current.get();s->experts.set_residency_observer({});
    for(auto&x:s->device_groups)mana_engine41_device_host_mask(x.second->gpu,nullptr);
    s->presence_bindings.clear();mana_engine41_demand_stage_destroy(s->presence_storage);
    s->presence_storage=nullptr;s->presence_device=nullptr;
    if(!enabled){install_residency_observer();return;}
    size_t count=0;for(auto&x:s->device_groups)if(x.second->demand)count+=x.second->weights.size()*x.second->weights[0][0]->ne[2];
    if(!count)return;
    try{
        const void*mapped=nullptr;s->presence_storage=mana_engine41_demand_stage_create(count*sizeof(unsigned),&mapped);s->presence_device=(const unsigned*)mapped;
        auto*masks=(std::atomic<unsigned>*)s->presence_storage;
        for(size_t i=0;i<count;++i)new(masks+i)std::atomic<unsigned>{0};
        size_t offset=0;
        for(auto&x:s->device_groups)if(x.second->demand){auto&g=*x.second;int experts=g.weights[0][0]->ne[2];
            mana_engine41_device_host_mask(g.gpu,s->presence_device+offset);
            for(size_t l=0;l<g.weights.size();++l)for(int e=0;e<experts;++e)for(int p=0;p<3;++p){
                auto*w=g.weights[l][p];auto*t=find(w);if(!t)throw std::runtime_error("missing residency descriptor");
                uint64_t pos=t->offset+size_t(e)*w->nb[2],begin=pos&~4095ull;
                size_t bytes=((pos+w->nb[2]+4095)&~4095ull)-begin;
                s->presence_bindings[{t->source.get(),begin,bytes}].push_back({masks+offset+l*experts+e,1u<<p});
            }
            offset+=g.weights.size()*experts;
        }
        install_residency_observer();
    }catch(...){configure_presence(false);throw;}
}
