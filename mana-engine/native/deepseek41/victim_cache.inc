// Exclusive secondary GPU storage. Selected source slots are protected for the
// entire route; swaps preserve the old primary payload before any SSD overwrite.
__device__ void victim_plan(mana_engine41_device_group g,int i,int key,int old,unsigned long long tick) {
    int s=g.vmap[key];g.vhit[i]=s;
    if(s<0 && old>=0){
        unsigned long long best=~0ull;int best_rank=3;
        for(int j=0;j<g.vslots;++j)if(g.vage[j]!=tick){
            int k=g.vkeys[j];int rank=k<0?0:(g.host_mask&&g.cached_mask[k]!=7?2:1);
            const auto age=k<0?0:g.vage[j];if(rank<best_rank||(rank==best_rank&&age<best)){best_rank=rank;best=age;s=j;}
        }
    }
    // Do not replace the only fast copy of an expert with a RAM duplicate.
    if(g.host_mask && g.vhit[i]<0 && s>=0 && g.vkeys[s]>=0 && g.cached_mask[g.vkeys[s]]!=7 && g.cached_mask[old]==7)s=-1;
    g.vfill[i]=s;
    if(s<0)return;
    if(g.vkeys[s]>=0)g.vmap[g.vkeys[s]]=-1;
    g.vkeys[s]=old;if(old>=0)g.vmap[old]=s;g.vage[s]=tick;
    if(g.vhit[i]>=0){++g.vstats[0];g.vstats[1]+=g.strides[0]+g.strides[1]+g.strides[2];}
    if(old>=0){++g.vstats[2];g.vstats[3]+=g.strides[0]+g.strides[1]+g.strides[2];}
}
__global__ void victim_exchange(mana_engine41_device_group g) {
    int i=blockIdx.y,p=blockIdx.z,s=g.vfill[i],slot=g.fills[i];if(s<0||slot<0)return;
    auto*a=(uint4*)((char*)g.banks[p]+size_t(slot)*g.strides[p]);
    auto*b=(uint4*)((char*)g.vbanks[p]+size_t(s)*g.strides[p]);
    bool hit=g.vhit[i]>=0;size_t n=g.strides[p]/sizeof(uint4);
    for(size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=size_t(gridDim.x)*blockDim.x){
        uint4 old=a[j];if(hit)a[j]=b[j];b[j]=old;
    }
}
extern "C" size_t mana_engine41_device_victim(mana_engine41_device_group*g,size_t bytes) {
    // The caller synchronizes all streams and invalidates captured graph users.
    for(auto&p:g->vbanks){if(p)RC(cudaFree(p));p=nullptr;}
    for(auto p:{g->vmap,g->vkeys,g->vfill,g->vhit})if(p)RC(cudaFree(p));
    if(g->effective_map)RC(cudaFree(g->effective_map));g->effective_map=nullptr;
    if(g->cached_mask)RC(cudaFree(g->cached_mask));g->cached_mask=nullptr;g->host_mask=nullptr;
    if(g->vage)RC(cudaFree(g->vage));if(g->vstats)RC(cudaFree(g->vstats));
    g->vmap=g->vkeys=g->vfill=g->vhit=nullptr;g->vage=g->vstats=nullptr;g->vslots=0;g->vbytes=0;
    if(!bytes || !g->request)return 0;
    size_t stride=g->strides[0]+g->strides[1]+g->strides[2];size_t n=size_t(g->layers)*g->experts;
    const size_t fixed=n*(2*sizeof(int)+sizeof(unsigned))+192*2*sizeof(int)+4*sizeof(uint64_t);
    int slots=bytes>fixed?int(std::min(n,(bytes-fixed)/(stride+sizeof(int)+sizeof(uint64_t)))):0;
    if(slots<1)return 0;
    try {
        RC(cudaMalloc(&g->effective_map,n*sizeof(int)));
        RC(cudaMalloc(&g->cached_mask,n*sizeof(unsigned)));RC(cudaMemset(g->cached_mask,0,n*sizeof(unsigned)));
        RC(cudaMalloc(&g->vmap,n*sizeof(int)));RC(cudaMemset(g->vmap,0xff,n*sizeof(int)));
        RC(cudaMalloc(&g->vkeys,slots*sizeof(int)));RC(cudaMemset(g->vkeys,0xff,slots*sizeof(int)));
        RC(cudaMalloc(&g->vage,slots*sizeof(uint64_t)));RC(cudaMemset(g->vage,0,slots*sizeof(uint64_t)));
        RC(cudaMalloc(&g->vstats,4*sizeof(uint64_t)));RC(cudaMemset(g->vstats,0,4*sizeof(uint64_t)));
        RC(cudaMalloc(&g->vfill,192*sizeof(int)));RC(cudaMalloc(&g->vhit,192*sizeof(int)));
        for(int p=0;p<3;++p)RC(cudaMalloc(&g->vbanks[p],size_t(slots)*g->strides[p]));
        RC(cudaStreamSynchronize(nullptr));g->vslots=slots;g->vbytes=fixed+slots*(stride+sizeof(int)+sizeof(uint64_t));
    }catch(...){mana_engine41_device_victim(g,0);throw;}
    return g->vbytes;
}
extern "C" size_t mana_engine41_device_primary_bytes(mana_engine41_device_group*g){return size_t(g->slots)*(g->strides[0]+g->strides[1]+g->strides[2]);}
extern "C" void mana_engine41_device_victim_stats(mana_engine41_device_group*g,uint64_t*out){
    std::fill(out,out+6,0);out[4]=g->vbytes;out[5]=g->vslots;
    if(g->vstats)RC(cudaMemcpy(out,g->vstats,4*sizeof(uint64_t),cudaMemcpyDeviceToHost));
}

__global__ void refresh_presence(mana_engine41_device_group g){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=g.layers*g.experts)return;
    unsigned value=0;
    if(g.host_mask){const unsigned*p=g.host_mask+i;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");}
    g.cached_mask[i]=value;
    // A dispatch hint only. The bank planner still resolves the real primary
    // slot and performs the secondary-to-primary swap before arithmetic.
    g.effective_map[i]=g.map[i]>=0?g.map[i]:(g.vmap[i]>=0?0:-1);
}
extern "C" void mana_engine41_device_host_mask(mana_engine41_device_group*g,const unsigned*p){g->host_mask=p;}
