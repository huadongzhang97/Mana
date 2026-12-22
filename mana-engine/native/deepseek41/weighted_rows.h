#pragma once
#include <algorithm>
// Each tile owns 16 consecutive output rows. Cut cumulative estimated work,
// not row count, so prepared and original experts can share a CPU batch.
inline int mana_engine41_weighted_tile_boundary(const double* weights,int groups,int tiles_per_group,int workers,int rank){
    if(rank<=0)return 0;if(rank>=workers)return groups*tiles_per_group;
    double total=0;for(int g=0;g<groups;++g)total+=weights[g]*tiles_per_group;
    double target=total*rank/workers,done=0;
    for(int g=0;g<groups;++g){double next=done+weights[g]*tiles_per_group;
        if(target<next)return g*tiles_per_group+std::clamp(int((target-done)/weights[g]),0,tiles_per_group);
        done=next;}
    return groups*tiles_per_group;
}
