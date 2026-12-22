#pragma once
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

// Optional deployment/attribution controls. Defaults preserve the ordinary
// per-expert executor; fixed placement deliberately uses GGML's layer graph.
inline int mana_engine_fixed_cpu_layers() {
    static const int value=[] {
        const char * s=std::getenv("MANA_ENGINE_EXPERT_FIXED_CPU_LAYERS");
        if(!s)return -1;
        char * end=nullptr;long n=std::strtol(s,&end,10);
        if(end==s||*end||n<0||n>128)throw std::runtime_error("invalid fixed CPU layer count");
        return int(n);
    }();
    return value;
}
inline bool mana_engine_lazy_expert_layer(const std::string & name) {
    const int count=mana_engine_fixed_cpu_layers();
    if(count<0)return true;
    if(name.rfind("blk.",0)!=0)throw std::runtime_error("fixed placement requires blk.N expert names");
    char * end=nullptr;long layer=std::strtol(name.c_str()+4,&end,10);
    if(end==name.c_str()+4||*end!='.'||layer<0)throw std::runtime_error("invalid expert layer name");
    return layer<count;
}
inline bool mana_engine_prefill_all_experts() {
    static const bool value=[] {
        const char * s=std::getenv("MANA_ENGINE_EXPERT_PREFILL_ALL");
        if(!s)return false;
        if(std::strcmp(s,"0")&&std::strcmp(s,"1"))throw std::runtime_error("prefill-all must be 0 or 1");
        return *s=='1';
    }();
    return value;
}
