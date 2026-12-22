#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
struct mana_engine41_ram_target {
    static size_t remaining(size_t limit,size_t used,size_t reserve){
        return used>=limit||reserve>=limit-used?0:limit-used-reserve;
    }
    // Called after model, KV and graph allocation, before expert admission.
    static size_t admission(size_t ceiling,size_t available,size_t headroom,
                            size_t ws_limit,size_t ws,size_t commit_limit,size_t commit,size_t reserve){
        size_t n=std::min(ceiling,remaining(available,0,headroom));
        if(ws_limit)n=std::min(n,remaining(ws_limit,ws,reserve));
        if(commit_limit)n=std::min(n,remaining(commit_limit,commit,reserve));
        return n;
    }
    static size_t calculate(size_t resident,size_t available,size_t headroom,size_t ceiling) {
        if(available<headroom){size_t shortage=headroom-available;return std::min(ceiling,resident>shortage?resident-shortage:0);}
        size_t extra=available-headroom;
        size_t total=extra>std::numeric_limits<size_t>::max()-resident?std::numeric_limits<size_t>::max():resident+extra;
        return std::min(ceiling,total);
    }
};
