#include "hybrid.h"
#include "delivery_cost.h"
#include <cuda_runtime.h>
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace {
struct record {
    mana_engine41_hybrid_mailbox* box=nullptr;
    uint64_t* ticks=nullptr;uint64_t* device_ticks=nullptr;
    uint64_t last_generation=0,cpu_host_end_ns=0,supply_host_end_ns=0,supply_generation=0;
};
std::array<record,128> records;
uint64_t samples=0,errors=0,applied=0,overlap_samples=0;
double exposed_transfer_ms=0,common_supply_ms=0;
double pre_gather_ms=0,cpu_tail_ms=0,gpu_tail_ms=0,critical_span_ms=0;
double poll_ms=0,gather_ms=0,math_ms=0,lag_ms=0,handoff_ms=0;
cudaStream_t clock_stream=nullptr;uint64_t* clock_host=nullptr;uint64_t* clock_device=nullptr;
double clock_offset=0,clock_uncertainty=0,clock_uncertainty_max=0;uint64_t clock_calibrated_at=0;
uint64_t host_ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int mode(){static const int value=[](){const char*s=std::getenv("MANA_ENGINE41_JOINT_FEEDBACK");int n=s?std::atoi(s):0;if(n<0||n>2)throw std::runtime_error("joint feedback must be 0,1,2");return n;}();return value;}
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__global__ void stamp(uint64_t* ticks,int stage){
    // GPU-wide nanosecond clock; both branches use the same device time domain.
    unsigned long long now;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    ticks[stage]=now;__threadfence_system();
}
void calibrate_clocks(){
    double best=1e100;
    for(int i=0;i<7;++i){auto begin=host_ns();stamp<<<1,1,0,clock_stream>>>(clock_device,0);check(cudaGetLastError());check(cudaStreamSynchronize(clock_stream));auto end=host_ns();
        double span=double(end-begin);if(span<best){best=span;clock_offset=double(*clock_host)-(.5*double(begin)+.5*double(end));clock_uncertainty=.5*span;}}
    clock_uncertainty_max=std::max(clock_uncertainty_max,clock_uncertainty);clock_calibrated_at=host_ns();
}

double smooth(double old,double value,uint32_t count){
    if(!count)return value;
    // Restrict one sample's influence without treating the estimate as a bound.
    value=std::clamp(value,std::max(0.0,old*.5),std::max(old*2,1000.0));
    return .8*old+.2*value;
}
}
extern "C" void mana_engine41_feedback_initialize(int layer,mana_engine41_hybrid_mailbox*box){
    if(!mode())return;
    if(layer<0||layer>=int(records.size())||records[layer].box)throw std::runtime_error("invalid feedback layer");
    auto&r=records[layer];r.box=box;
    if(!clock_stream){check(cudaStreamCreateWithFlags(&clock_stream,cudaStreamNonBlocking));check(cudaHostAlloc((void**)&clock_host,sizeof(uint64_t),cudaHostAllocMapped));check(cudaHostGetDevicePointer((void**)&clock_device,clock_host,0));}
    check(cudaHostAlloc((void**)&r.ticks,MANA_ENGINE41_FB_STAGES*sizeof(uint64_t),cudaHostAllocMapped));
    std::fill_n(r.ticks,MANA_ENGINE41_FB_STAGES,0);
    check(cudaHostGetDevicePointer((void**)&r.device_ticks,r.ticks,0));
    box->selection->feedback_apply=mode()==2;
}
extern "C" void mana_engine41_feedback_mark(int layer,int stage,void*stream){
    if(!mode()||stage==MANA_ENGINE41_FB_CPU_END||layer<0||layer>=int(records.size()))return;
    auto&r=records[layer];if(!r.box||!r.box->device_dispatch)return;
    if(stage<0||stage>=MANA_ENGINE41_FB_STAGES)throw std::runtime_error("invalid feedback stage");
    // Timing-enabled external event nodes are expensive on this WDDM stack.
    // Tiny timestamp kernels replay inside the existing graph without event
    // nodes or per-layer host queries/synchronization.
    stamp<<<1,1,0,(cudaStream_t)stream>>>(r.device_ticks,stage);check(cudaGetLastError());
}
extern "C" void mana_engine41_feedback_cpu_done(mana_engine41_hybrid_mailbox*box){
    if(!mode()||!box->device_dispatch)return;
    // Keep GPU work out of the CPU callback stream: it materially changed
    // overlap on this host. Clock-domain conversion happens after target sync.
    for(auto&r:records)if(r.box==box){r.cpu_host_end_ns=host_ns();return;}
}
extern "C" void mana_engine41_feedback_supply_done(int layer){
    if(!mode()||layer<0||layer>=int(records.size()))return;
    auto&r=records[layer];if(r.box&&r.box->device_dispatch){r.supply_host_end_ns=host_ns();r.supply_generation=r.box->selection->generation;}
    // Published before supply completion, and read only after target sync,
    // using the same host/device clock alignment as CPU completion.
}
extern "C" void mana_engine41_feedback_overlap_stats(uint64_t*out,double*time){
    out[0]=overlap_samples;time[0]=exposed_transfer_ms;time[1]=common_supply_ms;
}
extern "C" void mana_engine41_feedback_poll(){
    if(!mode()||!clock_stream)return;
    auto start=std::chrono::steady_clock::now();
    if(!clock_calibrated_at||host_ns()-clock_calibrated_at>2000000000ull)calibrate_clocks();
    for(auto&r:records){
        if(!r.box||!r.box->device_dispatch)continue;auto&selection=*r.box->selection;
        if(!selection.generation||selection.generation==r.last_generation)continue;
        // The caller has already completed target verification. No per-layer wait.
        r.last_generation=selection.generation;
        double t[MANA_ENGINE41_FB_STAGES]{};bool valid=r.ticks[0]!=0;
        for(int i=1;i<MANA_ENGINE41_FB_STAGES;++i){
            if(i==MANA_ENGINE41_FB_CPU_END)continue;
            if(r.ticks[i]<r.ticks[0]){valid=false;break;}t[i]=double(r.ticks[i]-r.ticks[0]);}
        // Midpoint clock alignment has bounded sampling uncertainty; this is an
        // estimate of CPU finish, unlike the same-clock GPU stage intervals.
        t[MANA_ENGINE41_FB_CPU_END]=std::clamp(double(r.cpu_host_end_ns)+clock_offset-double(r.ticks[0]),0.0,t[MANA_ENGINE41_FB_MERGE_END]);
        const int tokens=selection.tokens;
        if(!valid||tokens<1||tokens>MANA_ENGINE41_BATCH_TOKENS||t[2]<t[1]||t[3]<t[2]||t[5]<std::max(t[3],t[4])){++errors;continue;}
        auto&c=selection.cost[tokens-1];
        double gather=t[2]-t[1],arithmetic=t[1]+t[3]-t[2];
        double lag=std::max(0.0,t[4]-selection.cpu_elapsed_ns);
        double handoff=t[5]-std::max(t[3],t[4]);
        double exposed=gather;
        bool delivery_valid=true;
        if(r.supply_host_end_ns&&r.supply_generation==selection.generation){
            const auto delivery=mana_engine41_delivery_cost(t[1],t[2],
                double(r.supply_host_end_ns)+clock_offset-double(r.ticks[0]),clock_uncertainty);
            delivery_valid=delivery.valid;
            if(delivery_valid){
                exposed=delivery.exposed_ns;
                arithmetic=delivery.common_ns+t[3]-t[2];
                ++overlap_samples;exposed_transfer_ms+=exposed/1e6;common_supply_ms+=delivery.common_ns/1e6;
            }
        }
        // Overlapped delivery exposes only the copy tail after supply finishes.
        // Count the common supply span once, not again per missing GPU expert.
        // Defer learning if host/device clock alignment is too uncertain.
        if(delivery_valid&&selection.gpu_misses>0){
            c.transfer_ns=smooth(c.transfer_ns,exposed/selection.gpu_misses,c.transfer_samples++);
        }
        if(selection.count>0&&selection.cpu_elapsed_ns>0){
            c.cpu_ns=smooth(c.cpu_ns,selection.cpu_elapsed_ns/(selection.cpu_weighted_work>0?selection.cpu_weighted_work:selection.count),c.cpu_samples++);
        }
        if(delivery_valid)c.arithmetic_ns=smooth(c.arithmetic_ns,arithmetic,c.samples);
        if(clock_uncertainty<=250000)c.cpu_lag_ns=smooth(c.cpu_lag_ns,lag,c.samples);
        c.handoff_ns=smooth(c.handoff_ns,handoff,c.samples);
        if(selection.feedback_used)++applied;
        pre_gather_ms+=t[1]/1e6;cpu_tail_ms+=std::max(0.0,t[4]-t[3])/1e6;gpu_tail_ms+=std::max(0.0,t[3]-t[4])/1e6;critical_span_ms+=t[5]/1e6;
        ++c.samples;++samples;gather_ms+=gather/1e6;math_ms+=(t[3]-t[2])/1e6;lag_ms+=lag/1e6;handoff_ms+=handoff/1e6;
    }
    poll_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}
extern "C" void mana_engine41_feedback_stats(uint64_t*out,double*time){
    out[0]=samples;out[1]=errors;out[2]=applied;
    time[0]=poll_ms;time[1]=gather_ms;time[2]=math_ms;time[3]=lag_ms;time[4]=handoff_ms;time[5]=clock_uncertainty_max/1e6;
}
extern "C" void mana_engine41_feedback_critical_stats(double*out){out[0]=pre_gather_ms;out[1]=cpu_tail_ms;out[2]=gpu_tail_ms;out[3]=critical_span_ms;}
extern "C" void mana_engine41_feedback_destroy(){
    for(auto&r:records){if(r.ticks)check(cudaFreeHost(r.ticks));r={};}
    if(clock_stream)check(cudaStreamDestroy(clock_stream));if(clock_host)check(cudaFreeHost(clock_host));clock_stream=nullptr;clock_host=clock_device=nullptr;clock_offset=clock_uncertainty=clock_uncertainty_max=0;clock_calibrated_at=0;
    pre_gather_ms=cpu_tail_ms=gpu_tail_ms=critical_span_ms=0;
    samples=errors=applied=overlap_samples=0;exposed_transfer_ms=common_supply_ms=0;poll_ms=gather_ms=math_ms=lag_ms=handoff_ms=0;
}

extern "C" uint64_t mana_engine41_feedback_selection_abi(){return mana_engine41_selection_abi_signature();}
