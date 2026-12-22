#pragma once
#include <algorithm>
#include <cmath>
struct mana_engine41_delivery_observation {
    bool valid=false;
    double common_ns=0, exposed_ns=0;
};
inline mana_engine41_delivery_observation mana_engine41_delivery_cost(
    double begin,double end,double supplied,double uncertainty) {
    if(!std::isfinite(begin)||!std::isfinite(end)||!std::isfinite(supplied)||
       !std::isfinite(uncertainty)||begin<0||end<begin||uncertainty<0||uncertainty>250000)return {};
    // The earlier end of the alignment interval conservatively increases the
    // exposed tail. Common supply and exposed transfer partition the GPU span.
    const double common=std::clamp(supplied-uncertainty,begin,end);
    return {true,common,end-common};
}
