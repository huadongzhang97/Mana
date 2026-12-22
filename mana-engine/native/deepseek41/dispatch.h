#pragma once
#include <algorithm>
#include <cstddef>
#include <cmath>
namespace mana_engine41_dispatch {
// Predict the overlapped critical path, not the sum of CPU and GPU times.
// Fixed GPU arithmetic and handoff terms are conservative priors; CPU work
// and bulk H2D bandwidth are measured by the running native executor.
inline int quota(int misses,int maximum,double cpu_ns,size_t expert_bytes,double bytes_per_ns){
    if(misses<=0||maximum<=0||cpu_ns<=0||bytes_per_ns<=0||!std::isfinite(cpu_ns)||!std::isfinite(bytes_per_ns))return 0;
    double transfer=expert_bytes/bytes_per_ns,arithmetic=350000.0,handoff=80000.0;
    double best=misses*transfer+arithmetic;int chosen=0;
    for(int k=1;k<=std::min(misses,maximum);++k){double predicted=std::max(k*cpu_ns,(misses-k)*transfer+arithmetic)+handoff;
        if(predicted<best*0.98){best=predicted;chosen=k;}}
    return chosen;
}
}
