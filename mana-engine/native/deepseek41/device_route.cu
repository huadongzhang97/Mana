#include <chrono>

#include <thread>
#include <mutex>
#include <xmmintrin.h>
struct supply_mailbox {volatile unsigned long long issued=0,completed=0;volatile int group=-1;};
#include "device_route.h"
#include "hybrid.h"
#include "batch_dispatch.h"
#include "ggml-cuda/common.cuh"
#include "ggml-backend-impl.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>
static std::atomic<uint64_t> route_epoch{1},graph_enqueues{0},captured_enqueues{0};
#define RC(x) do { auto e=(x); if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while(0)
struct mana_engine41_device_group {
    const uint4 ** pointers=nullptr;
    int * map=nullptr,*keys=nullptr,*fills=nullptr;
    unsigned long long * age=nullptr,*last=nullptr,*stats=nullptr,*audit=nullptr;
    double *reuse=nullptr;
    unsigned long long *demand=nullptr;
    void * banks[3]; size_t strides[3]; int layers,experts,slots;
    mana_engine41_demand_request *request=nullptr,*device_request=nullptr;
    mana_engine41_demand_service service=nullptr;
    void *service_owner=nullptr;
    supply_mailbox*supply=nullptr;int supply_slot=-1;
    bool demand_audit=false;
    bool progressive=false;
    int *vmap=nullptr,*vkeys=nullptr,*vfill=nullptr,*vhit=nullptr;
    unsigned long long *vage=nullptr,*vstats=nullptr;
    void*vbanks[3]={};int vslots=0;size_t vbytes=0;
    const unsigned *host_mask=nullptr;unsigned *cached_mask=nullptr;int*effective_map=nullptr;bool victim_dispatch=false,ready_dispatch=false;
};
 #include "victim_cache.inc"
static void CUDART_CB service_demand(void *opaque) {
    auto *g=static_cast<mana_engine41_device_group*>(opaque);
    try {g->service(g->service_owner,g->request);}
    catch (...) {
        g->request->error=1;const auto error=g->request->generation|(1ull<<63);
        if(g->progressive)for(auto&ready:g->request->gpu_ready)ready.store(error,std::memory_order_release);
        g->request->cpu_ready.store(error,std::memory_order_release);
    }
    if(g->progressive)mana_engine41_feedback_supply_done(g->request->global_layer);
    std::atomic_thread_fence(std::memory_order_release);
}

namespace {
supply_mailbox * supply_host=nullptr,*supply_device=nullptr;
std::thread supply_worker;
std::atomic<bool> supply_stop{false};
std::mutex supply_mutex;
std::vector<mana_engine41_device_group*> supply_groups;
int supply_live=0;
struct supply_shutdown {~supply_shutdown(){supply_stop.store(true,std::memory_order_release);if(supply_worker.joinable())supply_worker.join();}};
supply_shutdown supply_shutdown_guard;
void supply_register(mana_engine41_device_group*g){
    std::lock_guard<std::mutex> lock(supply_mutex);
    if(!supply_host){
        RC(cudaHostAlloc((void**)&supply_host,sizeof(supply_mailbox),cudaHostAllocMapped));
        new(supply_host)supply_mailbox{};
        RC(cudaHostGetDevicePointer((void**)&supply_device,supply_host,0));
        supply_stop=false;
        supply_worker=std::thread([]{
            auto active=std::chrono::steady_clock::now();unsigned idle_spins=0;
            while(!supply_stop.load(std::memory_order_acquire)){
                const auto ticket=supply_host->issued;
                if(ticket==supply_host->completed){_mm_pause();
                    if(++idle_spins%256==0 && std::chrono::steady_clock::now()-active>std::chrono::milliseconds(20))
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    continue;
                }
                active=std::chrono::steady_clock::now();idle_spins=0;
                std::atomic_thread_fence(std::memory_order_acquire);
                mana_engine41_device_group*group=nullptr;
                {std::lock_guard<std::mutex> guard(supply_mutex);int i=supply_host->group;
                 if(i>=0&&size_t(i)<supply_groups.size())group=supply_groups[i];}
                if(!group)std::terminate();
                service_demand(group);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                supply_host->completed=ticket;
                active=std::chrono::steady_clock::now();
            }
        });
    }
    g->supply=supply_device;g->supply_slot=(int)supply_groups.size();
    supply_groups.push_back(g);++supply_live;
}
void supply_unregister(mana_engine41_device_group*g){
    if(!g->supply)return;
    bool last=false;
    {std::lock_guard<std::mutex> lock(supply_mutex);supply_groups.at(g->supply_slot)=nullptr;last=--supply_live==0;}
    if(last){supply_stop.store(true,std::memory_order_release);supply_worker.join();
        RC(cudaFreeHost(supply_host));supply_host=supply_device=nullptr;supply_groups.clear();}
}
__global__ void await_supply(supply_mailbox*mailbox){
    const auto ticket=mailbox->issued;
    while(mailbox->completed!=ticket){__nanosleep(256);}
    __threadfence_system();
}
}

__global__ void request_demand(mana_engine41_device_group g,const int*ids,int count,int layer,int global_layer,const int*out) {
    if(threadIdx.x==0){auto*r=g.device_request;r->count=count;r->layer=layer;r->global_layer=global_layer;r->error=0;++r->generation;}
    for(int i=threadIdx.x;i<count;i+=blockDim.x){
        int e=ids[i];g.device_request->ids[i]=e;
        g.device_request->need[i]=(((g.fills[i]>=0 && (!g.vslots || g.vhit[i]<0)) || (g.demand_audit && out[e]!=g.slots))?MANA_ENGINE41_DEMAND_GPU:0)
            | (out[e]==g.slots?MANA_ENGINE41_DEMAND_CPU:0);
        for(int p=0;p<3;++p)g.device_request->pointers[i*3+p]=nullptr;
    }
    __syncthreads();if(threadIdx.x==0){__threadfence_system();if(g.supply){g.supply->group=g.supply_slot;__threadfence_system();g.supply->issued=g.supply->issued+1;__threadfence_system();}}
}
extern "C" void mana_engine41_device_enable_demand(mana_engine41_device_group*g,mana_engine41_demand_service service,void*owner,bool audit){
    if(!g||!service||g->request)throw std::runtime_error("invalid demand route service");
    RC(cudaHostAlloc((void**)&g->request,sizeof(mana_engine41_demand_request),cudaHostAllocMapped));
    new(g->request) mana_engine41_demand_request{};
    RC(cudaHostGetDevicePointer((void**)&g->device_request,g->request,0));
    g->service=service;g->service_owner=owner;g->demand_audit=audit;
    const char*async=std::getenv("MANA_ENGINE41_SUPPLY_MAILBOX");if(async&&std::atoi(async)>0)supply_register(g);
    const char*progressive=std::getenv("MANA_ENGINE41_PROGRESSIVE_GATHER");
    g->progressive=progressive&&std::atoi(progressive)>0;
    if(g->progressive&&!g->supply)throw std::runtime_error("progressive gather requires persistent supply");
    g->request->progressive=g->progressive;
    const char*dispatch=std::getenv("MANA_ENGINE41_VICTIM_DISPATCH");g->victim_dispatch=dispatch&&std::atoi(dispatch)>0;
    const char*ready=std::getenv("MANA_ENGINE41_RAM_READY_CPU");g->ready_dispatch=ready&&std::atoi(ready)>0;
}
extern "C" void *mana_engine41_demand_stage_create(size_t bytes,const void**mapped){
    void*p=nullptr;RC(cudaHostAlloc(&p,bytes,cudaHostAllocMapped));
    auto status=cudaHostGetDevicePointer((void**)mapped,p,0);
    if(status!=cudaSuccess){cudaFreeHost(p);RC(status);}return p;
}
extern "C" void mana_engine41_demand_stage_destroy(void*p){if(p)RC(cudaFreeHost(p));}
// Protect all selected experts before replacing any slot. All bank consumers
// and replacements run on the same stream, including consumers in other layers.
__global__ void plan(mana_engine41_device_group g,const int*ids,int count,int layer,int*out,
    mana_engine41_device_selection*cpu,double cpu_ns,double bandwidth,int maximum,bool automatic) {
    __shared__ double values[256];
    __shared__ int slots[256],miss,cpu_mask[192];
    __shared__ unsigned long long tick;
    const int t=threadIdx.x;
    if(t==0){
        tick=++g.stats[0];
        for(int i=0;i<count;++i){
            int e=ids[i];if(e<0||e>=g.experts){asm("trap;");return;}
            int slot=g.map[layer*g.experts+e];
            if(slot>=0&&g.age[slot]!=tick){int key=layer*g.experts+e;
                g.reuse[key]=fmin(128.0,g.reuse[key]/(1.0+0.002*(tick-g.last[key]))+1.0);
                g.last[key]=tick;g.age[slot]=tick;
            }
            g.fills[i]=-1;cpu_mask[i]=0;
            if(g.vslots){g.vfill[i]=g.vhit[i]=-1;int vs=g.vmap[layer*g.experts+e];if(vs>=0)g.vage[vs]=tick;}
        }
        if(cpu){
            if(cpu->cpu_ns>0)cpu_ns=cpu->cpu_ns;
            const float*ratios=cpu->prepared_active?cpu->prepared_ratio:nullptr;
            if(ratios&&cpu->cpu_reference_ns>0)cpu_ns=cpu->cpu_reference_ns;
            double transfer=bandwidth>0?(g.strides[0]+g.strides[1]+g.strides[2])/bandwidth:0;
            ++cpu->generation;
            const auto& c=cpu->cost[count/MANA_ENGINE41_ROUTED_EXPERTS-1];
            bool measured=cpu->feedback_apply&&c.samples>=4&&c.transfer_samples>=2;cpu->feedback_used=measured&&automatic;
            if(measured){transfer=c.transfer_ns;if(c.cpu_samples>=2)cpu_ns=c.cpu_ns;}
            mana_engine41_select_batch_cpu(ids,count,(automatic&&g.vslots&&g.victim_dispatch?g.effective_map:g.map)+layer*g.experts,maximum,automatic,cpu_ns,transfer,cpu,cpu_mask,
                measured?c.arithmetic_ns:350000.0,measured?c.handoff_ns:80000.0,measured?c.cpu_lag_ns:0.0,measured,ratios,automatic&&g.ready_dispatch&&g.vslots&&g.host_mask?g.cached_mask+layer*g.experts:nullptr);
            if(g.vslots&&g.host_mask){
                int available=0,selected=0,cold=0;
                const int*placement=(automatic&&g.victim_dispatch?g.effective_map:g.map)+layer*g.experts;
                for(int i=0;i<count;++i){bool first=true;for(int j=0;j<i;++j)if(ids[j]==ids[i])first=false;
                    if(!first||placement[ids[i]]>=0)continue;
                    bool ready=g.cached_mask[layer*g.experts+ids[i]]==7;
                    ++g.stats[ready?4:5];available+=ready;
                    if(cpu_mask[i]){++g.stats[ready?6:7];selected+=ready;cold+=!ready;}
                }
                g.stats[8]+=min(cold,available-selected);++g.stats[9];
            }
        }
        if(g.demand)for(int i=0;i<count;++i){
            bool first=true;for(int j=0;j<i;++j)if(ids[j]==ids[i]){first=false;break;}
            if(first){size_t key=size_t(layer*g.experts+ids[i])*3;
                ++g.demand[key];if(cpu_mask[i])++g.demand[key+1];
                else if(g.map[layer*g.experts+ids[i]]<0)++g.demand[key+2];
            }
        }
    }
    __syncthreads();
    for(int i=0;i<count;++i){
        const int key=layer*g.experts+ids[i];
        if(cpu_mask[i])continue;
        if(t==0){miss=g.map[key]<0;if(!miss)g.stats[1]++;}
        __syncthreads();
        const bool this_miss=miss!=0;
        // All warps must read this iteration's decision before thread 0 may
        // publish the next one on a hit. A hit otherwise skips the tail barrier.
        __syncthreads();
        if(!this_miss)continue;
        double best=1e100;int victim=2147483647;
        for(int slot=t;slot<g.slots;slot+=blockDim.x){
            int old=g.keys[slot];
            if(old>=0&&g.age[slot]==tick)continue;
            double value=old<0?-1.0:g.reuse[old]/(1.0+0.002*(tick-g.last[old]));
            if(value<best||(value==best&&slot<victim)){best=value;victim=slot;}
        }
        values[t]=best;slots[t]=victim;__syncthreads();
        for(int delta=128;delta;delta>>=1){
            if(t<delta){double other=values[t+delta];int os=slots[t+delta];
                if(other<values[t]||(other==values[t]&&os<slots[t])){values[t]=other;slots[t]=os;}}
            __syncthreads();
        }
        if(t==0){
            int slot=slots[0];if(slot==2147483647){asm("trap;");return;}
            if(g.vslots)victim_plan(g,i,key,g.keys[slot],tick);
            if(g.keys[slot]>=0)g.map[g.keys[slot]]=-1;
            g.reuse[key]=fmin(128.0,g.reuse[key]/(1.0+0.002*(tick-g.last[key]))+1.0);g.last[key]=tick;
            g.map[key]=slot;g.keys[slot]=key;g.age[slot]=tick;g.fills[i]=slot;g.stats[2]++;
            g.stats[3]+=g.strides[0]+g.strides[1]+g.strides[2];
        }
        __syncthreads();
    }
    for(int e=t;e<g.experts;e+=blockDim.x)out[e]=g.map[layer*g.experts+e];
    __syncthreads();
    if(t==0&&cpu){for(int i=0;i<count;++i)if(cpu_mask[i])out[ids[i]]=g.slots;__threadfence_system();}
}
__global__ void gather(mana_engine41_device_group g,const int*ids,int layer,int projection) {
    if(g.device_request&&g.device_request->error){asm("trap;");return;}
    int i=blockIdx.y,slot=g.fills[i];if(slot<0||(g.vslots&&g.vhit[i]>=0))return;
    const uint4*src=g.device_request?(const uint4*)g.device_request->pointers[i*3+projection]:g.pointers[(layer*g.experts+ids[i])*3+projection];
    if(!src){asm("trap;");return;}
    uint4*dst=(uint4*)((char*)g.banks[projection]+size_t(slot)*g.strides[projection]);
    size_t count=g.strides[projection]/sizeof(uint4);
    for(size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<count;j+=size_t(gridDim.x)*blockDim.x)dst[j]=src[j];
}
// Each projection becomes consumable independently. Acquire pairs with the
// host's release publication of its pointer and stable leased payload. A final
// supply barrier still precedes model arithmetic and the next mailbox reuse.
__global__ void gather_progressive(mana_engine41_device_group g) {
    const int i=blockIdx.y,p=blockIdx.z,slot=g.fills[i];if(slot<0||(g.vslots&&g.vhit[i]>=0))return;
    __shared__ const uint4*src;
    if(threadIdx.x==0){
        const auto wanted=g.device_request->generation;
        const auto*ready=(const unsigned long long*)&g.device_request->gpu_ready[i*3+p];
        unsigned long long observed;
        do {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(observed) : "l"(ready) : "memory");
            if(observed==(wanted|(1ull<<63))){asm("trap;");return;}
            if(observed!=wanted)__nanosleep(256);
        }while(observed!=wanted);
        const void*const volatile*pointer=g.device_request->pointers+i*3+p;
        src=(const uint4*)*pointer;if(!src){asm("trap;");return;}
    }
    __syncthreads();
    auto*dst=(uint4*)((char*)g.banks[p]+size_t(slot)*g.strides[p]);
    const size_t count=g.strides[p]/sizeof(uint4);
    for(size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<count;j+=size_t(gridDim.x)*blockDim.x)dst[j]=src[j];
}
extern "C" bool mana_engine41_device_pointer(const void*p,const void**d){auto e=cudaHostGetDevicePointer((void**)d,(void*)p,0);if(e!=cudaSuccess){cudaGetLastError();return false;}return true;}
extern "C" mana_engine41_device_group* mana_engine41_device_create(const void**p,int layers,int experts,int slots,void**banks,const size_t*strides){
    auto*g=new mana_engine41_device_group;g->layers=layers;g->experts=experts;g->slots=slots;
    try{for(int i=0;i<3;++i){if(strides[i]%16)throw std::runtime_error("unaligned expert stride");g->banks[i]=banks[i];g->strides[i]=strides[i];}
        size_t n=size_t(layers)*experts;RC(cudaMalloc(&g->pointers,n*3*sizeof(void*)));RC(cudaMemcpy(g->pointers,p,n*3*sizeof(void*),cudaMemcpyHostToDevice));
        RC(cudaMalloc(&g->last,n*sizeof(unsigned long long)));RC(cudaMemset(g->last,0,n*sizeof(unsigned long long)));
        RC(cudaMalloc(&g->reuse,n*sizeof(double)));RC(cudaMemset(g->reuse,0,n*sizeof(double)));
        const char*diagnostic=std::getenv("MANA_ENGINE41_DEMAND_AUDIT");
        if(diagnostic&&std::atoi(diagnostic)>0){RC(cudaMalloc(&g->demand,n*3*sizeof(unsigned long long)));RC(cudaMemset(g->demand,0,n*3*sizeof(unsigned long long)));}
        RC(cudaMalloc(&g->map,n*sizeof(int)));RC(cudaMemset(g->map,0xff,n*sizeof(int)));
        RC(cudaMalloc(&g->keys,slots*sizeof(int)));RC(cudaMemset(g->keys,0xff,slots*sizeof(int)));
        RC(cudaMalloc(&g->age,slots*sizeof(unsigned long long)));RC(cudaMemset(g->age,0,slots*sizeof(unsigned long long)));
        RC(cudaMalloc(&g->fills,192*sizeof(int)));RC(cudaMalloc(&g->stats,10*sizeof(unsigned long long)));RC(cudaMemset(g->stats,0,10*sizeof(unsigned long long)));
        // cudaMemset may return before initialization completes. Routing uses a
        // nonblocking backend stream, which does not wait for the default stream.
        // Finish initialization once, before publishing the group to that stream.
        RC(cudaMalloc(&g->audit,2*sizeof(uint64_t)));RC(cudaMemset(g->audit,0,2*sizeof(uint64_t)));
        RC(cudaStreamSynchronize(nullptr));
    }catch(...){mana_engine41_device_destroy(g);throw;}return g;
}
extern "C" void mana_engine41_device_destroy(mana_engine41_device_group*g){if(!g)return;mana_engine41_device_victim(g,0);supply_unregister(g);cudaFree(g->pointers);cudaFree(g->map);cudaFree(g->last);cudaFree(g->reuse);cudaFree(g->demand);cudaFree(g->keys);cudaFree(g->age);cudaFree(g->fills);cudaFree(g->stats);cudaFree(g->audit);cudaFreeHost(g->request);++route_epoch;delete g;}
extern "C" void mana_engine41_device_route(mana_engine41_device_group*g,ggml_backend_t backend,const ggml_tensor*ids,ggml_tensor*dst,int layer,const ggml_tensor*activation,int global_layer,double cpu_ns,int quota,bool automatic){
    auto*ctx=(ggml_backend_cuda_context*)backend->context;auto s=ctx->stream();int count=(int)ggml_nelements(ids);
    if(count>192||layer<0||layer>=g->layers)throw std::runtime_error("invalid GPU route shape");
    auto*cpu=quota?mana_engine41_hybrid_device_selection(global_layer):nullptr;
    if(quota&&(count>MANA_ENGINE41_BATCH_POSITIONS||count%MANA_ENGINE41_ROUTED_EXPERTS||!cpu||!activation))throw std::runtime_error("missing GPU CPU mailbox");
    if(g->vslots&&(g->host_mask||g->victim_dispatch)){refresh_presence<<<(g->layers*g->experts+255)/256,256,0,s>>>(*g);RC(cudaGetLastError());}
    plan<<<1,256,0,s>>>(*g,(const int*)ids->data,count,layer,(int*)dst->data,cpu,cpu_ns,mana_engine41_hybrid_bandwidth(),quota,automatic);
    if(g->vslots){victim_exchange<<<dim3(16,count,3),256,0,s>>>(*g);RC(cudaGetLastError());}
    const char*early_env=std::getenv("MANA_ENGINE41_EARLY_CPU");
    bool early_cpu=cpu&&g->request&&g->supply&&early_env&&std::atoi(early_env)>0;
    if(cpu)mana_engine41_hybrid_set_request(global_layer,early_cpu?g->request:nullptr);
    if(g->request){
        request_demand<<<1,256,0,s>>>(*g,(const int*)ids->data,count,layer,global_layer,(const int*)dst->data);
        if(early_cpu)mana_engine41_hybrid_early(backend,global_layer,activation);
        if(g->supply){if(!g->progressive){await_supply<<<1,1,0,s>>>(g->supply);RC(cudaGetLastError());}}else{RC(cudaLaunchHostFunc(s,service_demand,g));}
    }
    if(cpu&&!early_cpu&&!g->progressive)mana_engine41_hybrid_early(backend,global_layer,activation);
    const char*grid=std::getenv("MANA_ENGINE41_GATHER_BLOCKS");int blocks=grid?std::max(1,std::min(128,std::atoi(grid))):16;
    if(cpu)mana_engine41_feedback_mark(global_layer,MANA_ENGINE41_FB_GATHER_BEGIN,s);
    if(g->progressive){
        gather_progressive<<<dim3(blocks,count,3),256,0,s>>>(*g);RC(cudaGetLastError());
        await_supply<<<1,1,0,s>>>(g->supply);RC(cudaGetLastError());
        if(cpu&&!early_cpu)mana_engine41_hybrid_early(backend,global_layer,activation);
    }else{for(int p=0;p<3;++p)gather<<<dim3(blocks,count),256,0,s>>>(*g,(const int*)ids->data,layer,p);RC(cudaGetLastError());}
    if(cpu)mana_engine41_feedback_mark(global_layer,MANA_ENGINE41_FB_GATHER_END,s);
}
extern "C" void mana_engine41_device_stats(mana_engine41_device_group*g,uint64_t*out){RC(cudaMemcpy(out,g->stats,4*sizeof(uint64_t),cudaMemcpyDeviceToHost));}

extern "C" void mana_engine41_device_ready_stats(mana_engine41_device_group*g,uint64_t*out){RC(cudaMemcpy(out,g->stats+4,6*sizeof(uint64_t),cudaMemcpyDeviceToHost));}

extern "C" void mana_engine41_device_export(mana_engine41_device_group*g,int32_t*out,size_t count){
    if(count!=size_t(g->layers)*g->experts)throw std::runtime_error("device cache mirror shape differs");
    RC(cudaMemcpy(out,g->map,count*sizeof(int32_t),cudaMemcpyDeviceToHost));
}

__global__ void selected_slots(const int*map,const int*ids,int*out,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)out[i]=map[ids[i]];
}
__global__ void audit_selected(mana_engine41_device_group g,const int*ids,const int*map,int layer,int projection){
    int i=blockIdx.y,e=ids[i],slot=map[e];if(slot==g.slots)return;
    if(slot<0||slot>=g.slots){if(threadIdx.x==0)atomicAdd(g.audit+1,1ull);return;}
    const uint4*src=g.device_request?(const uint4*)g.device_request->pointers[i*3+projection]:g.pointers[(layer*g.experts+e)*3+projection];
    if(!src){if(threadIdx.x==0)atomicAdd(g.audit+1,1ull);return;}
    const uint4*dst=(const uint4*)((const char*)g.banks[projection]+size_t(slot)*g.strides[projection]);
    size_t count=g.strides[projection]/sizeof(uint4);
    for(size_t j=threadIdx.x;j<count;j+=blockDim.x){uint4 a=src[j],b=dst[j];
        if(a.x!=b.x||a.y!=b.y||a.z!=b.z||a.w!=b.w)atomicAdd(g.audit+1,1ull);}
    if(threadIdx.x==0)atomicAdd(g.audit,(unsigned long long)g.strides[projection]);
}
extern "C" bool mana_engine41_graph_route_node(const ggml_tensor*t){
    return t&&t->op==GGML_OP_MAP_CUSTOM3&&t->src[0]&&
        std::strncmp(t->src[0]->name,"mana_engine41.route_map.",sizeof("mana_engine41.route_map.")-1)==0;
}
extern "C" void mana_engine41_graph_route_execute(ggml_tensor*t){
    auto*r=(mana_engine41_graph_route*)t->src[0]->extra;
    if(!r||!r->group||!r->backend)throw std::runtime_error("unprepared graph route");
    auto s=((ggml_backend_cuda_context*)r->backend->context)->stream();
    cudaStreamCaptureStatus capture;RC(cudaStreamIsCapturing(s,&capture));
    ++graph_enqueues;if(capture!=cudaStreamCaptureStatusNone)++captured_enqueues;
    mana_engine41_device_route(r->group,r->backend,t->src[1],t->src[0],r->layer,t->src[2],r->global_layer,r->cpu_ns,r->quota,r->automatic);
    int count=(int)ggml_nelements(t->src[1]);
    selected_slots<<<1,256,0,s>>>((const int*)t->src[0]->data,(const int*)t->src[1]->data,(int*)t->data,count);
    if(r->audit)for(int p=0;p<3;++p)audit_selected<<<dim3(1,count),256,0,s>>>(*r->group,(const int*)t->src[1]->data,(const int*)t->src[0]->data,r->layer,p);
    RC(cudaGetLastError());
}
extern "C" uint64_t mana_engine41_device_epoch(){return route_epoch.load();}
extern "C" void mana_engine41_device_invalidate(){++route_epoch;}
extern "C" void mana_engine41_graph_route_stats(uint64_t*out){out[0]=graph_enqueues;out[1]=captured_enqueues;}
extern "C" void mana_engine41_device_audit_stats(mana_engine41_device_group*g,uint64_t*out){RC(cudaMemcpy(out,g->audit,2*sizeof(uint64_t),cudaMemcpyDeviceToHost));}
extern "C" bool mana_engine41_device_demand_stats(mana_engine41_device_group*g,uint64_t*out){
    std::fill(out,out+8,0);if(!g->demand)return false;
    size_t n=size_t(g->layers)*g->experts;std::vector<uint64_t> requests(n*3);
    RC(cudaMemcpy(requests.data(),g->demand,requests.size()*sizeof(uint64_t),cudaMemcpyDeviceToHost));
    for(size_t k=0;k<n;++k){uint64_t all=requests[k*3],cpu=requests[k*3+1],fills=requests[k*3+2];
        out[0]+=all;out[1]+=cpu;out[2]+=cpu>0;out[3]+=cpu?cpu-1:0;
        out[4]+=cpu>0&&fills==0;out[5]+=fills==0?cpu:0;out[6]+=fills;out[7]+=all>0;
    }
    return true;
}

extern "C" void mana_engine41_device_import(mana_engine41_device_group*g,const int32_t*map,size_t count){
    if(count!=size_t(g->layers)*g->experts)throw std::runtime_error("prefill cache import shape differs");
    std::vector<int32_t> keys(g->slots,-1);
    std::vector<double> reuse(count,0);
    for(size_t key=0;key<count;++key){int slot=map[key];
        if(slot<0)continue;
        if(slot>=g->slots||keys[slot]>=0)throw std::runtime_error("prefill cache has duplicate/out-of-range slot");
        keys[slot]=(int32_t)key;reuse[key]=1;
    }
    RC(cudaMemcpy(g->map,map,count*sizeof(int32_t),cudaMemcpyHostToDevice));
    RC(cudaMemcpy(g->keys,keys.data(),keys.size()*sizeof(int32_t),cudaMemcpyHostToDevice));
    RC(cudaMemcpy(g->reuse,reuse.data(),reuse.size()*sizeof(double),cudaMemcpyHostToDevice));
    RC(cudaMemset(g->age,0,g->slots*sizeof(unsigned long long)));
    RC(cudaStreamSynchronize(nullptr));
}

extern "C" uint64_t mana_engine41_route_selection_abi(){return mana_engine41_selection_abi_signature();}
