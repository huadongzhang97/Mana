// Fixed mapped metadata for the entire session: graph replay never observes a
// relocated table. These are advisory bits; ordinary cache leases remain the
// only authority for obtaining payloads. No per-layer route readback is added.
static void install_residency_observer(){
    auto*s=current.get();
    if(s->storage_bindings.empty()&&s->presence_bindings.empty()){s->experts.set_residency_observer({});return;}
    s->experts.set_residency_observer([s](const key&k,bool present) noexcept {
        auto update=[&](auto&table){auto it=table.find(k);if(it==table.end())return;
            for(auto&b:it->second){if(present)b.mask->fetch_or(b.bit,std::memory_order_release);else b.mask->fetch_and(~b.bit,std::memory_order_release);}};
        update(s->storage_bindings);update(s->presence_bindings);
    });
}
static void initialize_storage_presence(){
    auto*s=current.get();if(!storage_control||!storage_control->placement_enabled()||s->storage_presence_host)return;
    constexpr size_t count=128*512;const void*mapped=nullptr;
    s->storage_presence_host=mana_engine41_demand_stage_create(count*sizeof(unsigned),&mapped);
    s->storage_presence_device=(const unsigned*)mapped;
    auto*host=(std::atomic<unsigned>*)s->storage_presence_host;
    for(size_t i=0;i<count;++i)new(host+i)std::atomic<unsigned>{0};
    for(auto&item:s->tensors){auto&t=item.second;if(!t.count)continue;int layer=-1;
        if(std::sscanf(item.first.c_str(),"blk.%d.",&layer)!=1)continue;
        if(layer<0||layer>=128||t.count>512)throw std::runtime_error("storage residency geometry exceeds mapped table");
        int projection=item.first.find("ffn_gate_exps")!=std::string::npos?0:item.first.find("ffn_up_exps")!=std::string::npos?1:item.first.find("ffn_down_exps")!=std::string::npos?2:-1;
        if(projection<0)continue;
        const size_t stride=t.bytes/t.count;
        for(size_t e=0;e<t.count;++e){uint64_t pos=t.offset+e*stride,begin=pos&~4095ull;
            size_t bytes=((pos+stride+4095)&~4095ull)-begin;
            s->storage_bindings[{t.source.get(),begin,bytes}].push_back({host+layer*512+e,1u<<projection});
        }
    }
    install_residency_observer();
}
static void update_storage_layer(int layer,const std::vector<ggml_tensor*>&weights){
    if(!storage_control||!storage_control->placement_enabled()||!current->storage_presence_device||layer<0||layer>=128)return;
    double rate=storage_control->bytes_per_ns();size_t bytes=0;double floor=0;
    for(auto*w:weights){bytes+=w->nb[2];floor=std::max(floor,storage_control->cost_ns(w->nb[2]));}
    // The byte/rate term is common to both execution destinations; individual
    // read latency is a floor, not multiplied once for every concurrent read.
    hybrid_storage_hint(layer,current->storage_presence_device+layer*512,rate>0?bytes/rate:0,floor);
}
