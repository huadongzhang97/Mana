// Optional offline diagnostic. Disabled during performance measurements.
// The mailbox is already host visible; this adds no routing GPU readback.
static std::ofstream * expert_trace_stream() {
    static auto out=[]()->std::unique_ptr<std::ofstream>{
        const char *path=std::getenv("MANA_ENGINE_EXPERT_TRACE");
        if(!path||!*path)return {};
        auto f=std::make_unique<std::ofstream>(path,std::ios::out|std::ios::trunc);
        if(!*f)throw std::runtime_error("cannot open expert trace");
        return f;
    }();
    return out.get();
}
static json expert_trace_key(const key&k){return json::array({(uint64_t)(uintptr_t)k.source,k.offset,k.bytes});}
static void expert_trace_phase(bool decode) {
    auto*f=expert_trace_stream();if(!f||!current)return;
    json z={{"event","phase"},{"decode",decode}};
    {std::lock_guard<std::mutex> lock(current->experts.mutex);
     z["capacity"]=current->experts.capacity;z["used"]=current->experts.used;
     z["resident"]=json::array();
     for(auto&e:current->experts.entries)z["resident"].push_back(expert_trace_key(e.first));
    }
    z["tensors"]=json::array();
    for(auto&v:current->tensors)if(v.second.count)z["tensors"].push_back(
        {{"name",v.first},{"source",(uint64_t)(uintptr_t)v.second.source.get()},
         {"offset",v.second.offset},{"bytes",v.second.bytes},{"count",v.second.count}});
    *f<<z.dump()<<'\n';f->flush();
    if(!*f)throw std::runtime_error("expert trace phase write failed");
}
static void expert_trace_demand(const std::vector<ggml_tensor*>&weights,
                               mana_engine41_demand_request*r,uint64_t before,uint64_t wall_ns) {
    auto*f=expert_trace_stream();if(!f)return;
    json z={{"event","demand"},{"layer",r->global_layer},{"generation",(uint64_t)r->generation},
            {"ids",json::array()},{"need",json::array()},{"keys",json::array()},
            {"read_bytes",current->experts.read_bytes.load()-before},{"wall_ns",wall_ns}};
    for(int i=0;i<r->count;++i){
        z["ids"].push_back(r->ids[i]);z["need"].push_back(r->need[i]);
        json keys=json::array();
        for(auto*w:weights){const auto*t=find(w);uint64_t pos=t->offset+r->ids[i]*w->nb[2],begin=pos&~4095ull;
            keys.push_back(expert_trace_key({t->source.get(),begin,size_t(((pos+w->nb[2]+4095)&~4095ull)-begin)}));}
        z["keys"].push_back(keys);
    }
    *f<<z.dump()<<'\n';
    if(!*f)throw std::runtime_error("expert trace demand write failed");
}
