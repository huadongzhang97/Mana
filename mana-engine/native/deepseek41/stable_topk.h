#pragma once
#include <cstdlib>
// Same score threshold and number of selections as radix top-k. Resolve the
// boundary tie by ascending original index, independently of CTA arrival order.
// Each score partition is ordered by original index; outputs need not be score-sorted.
template<int BLOCK_SIZE,class State>
static __global__ void mana_engine41_stable_radix_gather(const float*src,int*dst,const State*states,int ncols,int k){
    constexpr int warps=BLOCK_SIZE/32;
    __shared__ int greater[warps],equal[warps],greater_base,equal_base;
    int row=blockIdx.x,t=threadIdx.x,lane=t%32,warp=t/32;
    const auto state=states[row];
    if(t==0){greater_base=0;equal_base=0;}__syncthreads();
    for(int base=0;base<ncols;base+=BLOCK_SIZE){
        int col=base+t;uint32_t key=col<ncols?top_k_float_to_ordered(src[size_t(row)*ncols+col]):0;
        unsigned gm=__ballot_sync(0xffffffffu,col<ncols&&key>state.prefix);
        unsigned em=__ballot_sync(0xffffffffu,col<ncols&&key==state.prefix);
        int gp=__popc(gm&((1u<<lane)-1)),ep=__popc(em&((1u<<lane)-1));
        if(lane==0){greater[warp]=__popc(gm);equal[warp]=__popc(em);}__syncthreads();
        int g=greater_base,e=equal_base;
        for(int w=0;w<warp;++w){g+=greater[w];e+=equal[w];}
        if(col<ncols&&key>state.prefix)dst[size_t(row)*k+g+gp]=col;
        if(col<ncols&&key==state.prefix&&e+ep<state.rank)dst[size_t(row)*k+k-state.rank+e+ep]=col;
        // Every warp must read the old bases before thread0 advances the tile.
        __syncthreads();
        if(t==0)for(int w=0;w<warps;++w){greater_base+=greater[w];equal_base+=equal[w];}
        __syncthreads();
    }
}
static bool mana_engine41_stable_topk_enabled(){
    static const bool enabled=[](){const char*value=std::getenv("MANA_ENGINE41_STABLE_TOPK");return value&&std::atoi(value)>0;}();return enabled;
}
