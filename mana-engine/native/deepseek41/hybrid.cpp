#include "linux_memory.h"
#include "dispatch.h"
#include "row_team.h"
#include "prepared.h"
#include "weighted_rows.h"
#include <unordered_map>
#include <unordered_set>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif
#include "hybrid.h"
#include "pager.h"
#include "ggml-cpu.h"
#include "cpu_math_audit.h"
#include "ggml-impl.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fstream>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include <stdexcept>
namespace mana_engine41 { namespace {
// A persistent row team: no thread creation in a routed FFN.
struct team {
    std::vector<std::thread> workers;
    std::mutex mutex;std::condition_variable ready,done;
    std::function<void(int,int)> work;
    uint64_t epoch=0;int pending=0;bool stop=false;std::exception_ptr failure;
    explicit team(int n){for(int i=0;i<n;++i)workers.emplace_back([this,i,n]{uint64_t seen=0;for(;;){
        std::unique_lock<std::mutex> lock(mutex);ready.wait(lock,[&]{return stop||epoch!=seen;});
        if(stop)return;seen=epoch;auto fn=work;lock.unlock();
        std::exception_ptr error;try{fn(i,n);}catch(...){error=std::current_exception();}
        lock.lock();if(error&&!failure)failure=error;if(--pending==0)done.notify_one();
    }});}
    void run(std::function<void(int,int)> fn){std::unique_lock<std::mutex> lock(mutex);work=std::move(fn);failure=nullptr;pending=(int)workers.size();++epoch;ready.notify_all();done.wait(lock,[&]{return pending==0;});if(failure)std::rethrow_exception(failure);}
    ~team(){{std::lock_guard<std::mutex> lock(mutex);stop=true;}ready.notify_all();for(auto&t:workers)t.join();}
};
std::unique_ptr<team> cpu_team;
class adaptive_spin_team {
 std::vector<std::thread> workers;
 std::mutex sleep_mutex,error_mutex;
 std::condition_variable wake;
 std::function<void(int,int,int)> work;
 std::exception_ptr failure;
 std::atomic<bool> stopping{false},failed{false};
 alignas(64) std::atomic<uint64_t> epoch{0};
 alignas(64) std::atomic<int> pending{0};
 alignas(64) std::atomic<unsigned> arrived{0},generation{0};
 int phases=0;
 void barrier(unsigned n){auto g=generation.load(std::memory_order_relaxed);
  if(arrived.fetch_add(1,std::memory_order_acq_rel)+1==n){arrived.store(0,std::memory_order_relaxed);generation.fetch_add(1,std::memory_order_release);}
  else {unsigned spins=0;while(generation.load(std::memory_order_acquire)==g){_mm_pause();if(++spins%4096==0)std::this_thread::yield();}}
 }
public:
 explicit adaptive_spin_team(int n){for(int i=0;i<n;++i)workers.emplace_back([this,i,n]{
  uint64_t seen=0;auto last=std::chrono::steady_clock::now();unsigned spins=0;
  while(!stopping.load(std::memory_order_acquire)){
   auto now=epoch.load(std::memory_order_acquire);
   if(now==seen){_mm_pause();
    if(++spins%256==0&&std::chrono::steady_clock::now()-last>std::chrono::milliseconds(2)){
     std::unique_lock<std::mutex> lock(sleep_mutex);
     wake.wait(lock,[&]{return stopping.load(std::memory_order_acquire)||epoch.load(std::memory_order_acquire)!=seen;});
    }
    continue;
   }
   seen=now;
   for(int phase=0;phase<phases;++phase){
    if(!failed.load(std::memory_order_relaxed))try{work(i,n,phase);}catch(...){std::lock_guard<std::mutex> lock(error_mutex);if(!failure)failure=std::current_exception();failed.store(true,std::memory_order_relaxed);}
    if(phase+1<phases)barrier(n);
   }
   // Last use of work precedes this release. The caller can then replace it.
   pending.fetch_sub(1,std::memory_order_acq_rel);
   last=std::chrono::steady_clock::now();spins=0;
  }
 });}
 void run(std::function<void(int,int,int)> fn,int count){
  work=std::move(fn);phases=count;failure=nullptr;failed.store(false,std::memory_order_relaxed);pending.store((int)workers.size(),std::memory_order_relaxed);
  {std::lock_guard<std::mutex> lock(sleep_mutex);epoch.fetch_add(1,std::memory_order_release);}
  wake.notify_all();unsigned spins=0;
  while(pending.load(std::memory_order_acquire)){_mm_pause();if(++spins%4096==0)std::this_thread::yield();}
  if(failure)std::rethrow_exception(failure);
 }
 ~adaptive_spin_team(){{std::lock_guard<std::mutex> lock(sleep_mutex);stopping.store(true,std::memory_order_release);}wake.notify_all();for(auto&t:workers)t.join();}
};

std::unique_ptr<row_team> cpu_phase_team;
std::unique_ptr<adaptive_spin_team> cpu_spin_team;
void run_phase_team(std::function<void(int,int,int)> fn,int phases){
 if(cpu_spin_team)cpu_spin_team->run(std::move(fn),phases);else cpu_phase_team->run(std::move(fn),phases);
}

bool phased_mode(){const char*s=std::getenv("MANA_ENGINE41_CPU_PHASED");return s&&std::atoi(s)>0;}
int configured_quota=0,configured_threads=16;bool resident_only=false;
struct prepared_entry {std::array<std::vector<unsigned char>,3> data;float factor=1;};
size_t execution_limit=0,execution_bytes=0;uint64_t execution_hits=0,execution_misses=0,execution_builds=0,execution_verified_values=0;double execution_prepare_ms=0,execution_prepare_budget_ms=0;uint64_t execution_deferred=0;
struct job {
    mana_engine41_hybrid_mailbox box{};
    std::vector<ggml_tensor*> weights;
    std::array<std::array<const char*,3>,MANA_ENGINE41_BATCH_POSITIONS> data{};
    std::vector<void*> leases;
    std::vector<double> demand;
    std::unordered_map<int,prepared_entry> prepared;
    std::array<std::array<const unsigned char*,3>,MANA_ENGINE41_BATCH_POSITIONS> prepared_data{};
    std::vector<const void*> device_host_weights;
    std::vector<float> gate,up,act;
    std::array<std::vector<char>,3> quant;
    std::array<int,MANA_ENGINE41_BATCH_POSITIONS> expert_ids{};
    std::vector<float> gate_bias,up_bias;bool openai=false;
    int count=0,hidden=0,ff=0;float clamp=0;std::atomic<double> cpu_per_expert_ns{1200000.0},cpu_reference_ns{1200000.0};
    void release(){for(void*h:leases)cpu_release(h);leases.clear();}
    ~job(){release();}
};
std::array<std::unique_ptr<job>,128> jobs;
job * active_job=nullptr;
std::atomic<uint64_t> expert_count{0},cpu_ns{0},unique_expert_count{0},batch_calls{0};
void compute_impl(job&j,bool phased){
    const auto * tg=ggml_get_type_traits_cpu(j.weights[0]->type);
    const auto * tu=ggml_get_type_traits_cpu(j.weights[1]->type);
    const auto * td=ggml_get_type_traits_cpu(j.weights[2]->type);
    const size_t qg=ggml_row_size(tg->vec_dot_type,j.hidden),qu=ggml_row_size(tu->vec_dot_type,j.hidden);
    for(int token=0;token<j.box.tokens;++token){
        ggml_get_type_traits_cpu(tg->vec_dot_type)->from_float(j.box.input+token*j.hidden,j.quant[0].data()+token*qg,j.hidden);
        ggml_get_type_traits_cpu(tu->vec_dot_type)->from_float(j.box.input+token*j.hidden,j.quant[1].data()+token*qu,j.hidden);
    }
    // Group weight-row ownership while preserving each occurrence's arithmetic.
    int first[MANA_ENGINE41_BATCH_POSITIONS],members[MANA_ENGINE41_BATCH_POSITIONS][MANA_ENGINE41_BATCH_POSITIONS],sizes[MANA_ENGINE41_BATCH_POSITIONS]={},groups=0;
    for(int e=0;e<j.count;++e){int group=0;while(group<groups&&j.data[first[group]][0]!=j.data[e][0])++group;
        if(group==groups)first[groups++]=e;members[group][sizes[group]++]=e;}
    const ggml_type_traits_cpu* traits[3]={tg,tu,td};
    const size_t prepared_block=mana_engine41_prepared_block_bytes();
    const size_t prepared_stride[3]={size_t(j.hidden/256)*prepared_block,size_t(j.hidden/256)*prepared_block,size_t(j.ff/256)*prepared_block};
    auto dot=[&](int p,int e,int row,int n,float*out,const void*q){
        if(j.prepared_data[e][p])mana_engine41_prepared_dot(n,out,j.prepared_data[e][p]+size_t(row)*prepared_stride[p],q);
        else traits[p]->vec_dot(n,out,0,j.data[e][p]+row*j.weights[p]->nb[1],0,q,0,1);
    };
    auto gate_up=[&](int row){int e=row/j.ff,r=row%j.ff,token=j.box.positions[e]/MANA_ENGINE41_ROUTED_EXPERTS;
        dot(0,e,r,j.hidden,&j.gate[row],j.quant[0].data()+token*qg);
        dot(1,e,r,j.hidden,&j.up[row],j.quant[1].data()+token*qu);
        float g=j.gate[row],u=j.up[row];size_t bi=size_t(j.expert_ids[e])*j.ff+r;
        if(!j.gate_bias.empty())g+=j.gate_bias[bi];if(!j.up_bias.empty())u+=j.up_bias[bi];
        if(j.clamp>0){g=std::min(g,j.clamp);u=std::clamp(u,-j.clamp,j.clamp);}
        j.act[row]=(g/(1.0f+std::exp(-(j.openai?1.702f:1.0f)*g)))*(j.openai?u+1.0f:u);
    };
    size_t qs=ggml_row_size(td->vec_dot_type,j.ff);
    auto quant_down=[&](int e){ggml_get_type_traits_cpu(td->vec_dot_type)->from_float(j.act.data()+e*j.ff,j.quant[2].data()+e*qs,j.ff);};
    auto down=[&](int row){int e=row/j.hidden,r=row%j.hidden;
        dot(2,e,r,j.ff,j.box.output+row,j.quant[2].data()+e*qs);
    };
    if(phased){
        double phase_weights[2][MANA_ENGINE41_BATCH_POSITIONS]{};bool prepared_rows=false;
        for(int g=0;g<groups;++g){int e=first[g];
            phase_weights[0][g]=sizes[g]*.5*((j.prepared_data[e][0]?.56:1.)+(j.prepared_data[e][1]?.56:1.));
            phase_weights[1][g]=sizes[g]*(j.prepared_data[e][2]?.56:1.);
            for(int p=0;p<3;++p)prepared_rows|=j.prepared_data[e][p]!=nullptr;
        }
        const char* weighted_flag=std::getenv("MANA_ENGINE41_PREPARED_WEIGHTED_ROWS");
        if(weighted_flag&&!std::atoi(weighted_flag))prepared_rows=false;
        run_phase_team([&](int ith,int nth,int phase){
            if(phase==1){for(int e=ith;e<j.count;e+=nth)quant_down(e);return;}
            int rows=groups*(phase==0?j.ff:j.hidden);
            // Consecutive cache-line groups avoid interleaved memory streams and
            // false sharing in gate/up/activation and final result buffers.
            int tiles=(rows+15)/16;
            int begin=(tiles*ith/nth)*16,end=std::min(rows,(tiles*(ith+1)/nth)*16);
            int width=phase==0?j.ff:j.hidden;
            if(prepared_rows&&width%16==0){
                const double*cost=phase_weights[phase==0?0:1];
                begin=16*mana_engine41_weighted_tile_boundary(cost,groups,width/16,nth,ith);
                end=16*mana_engine41_weighted_tile_boundary(cost,groups,width/16,nth,ith+1);
            }
            for(int row=begin;row<end;++row){int group=row/width,r=row%width;
                for(int k=0;k<sizes[group];++k){int original=members[group][k]*width+r;
                    if(phase==0)gate_up(original);else down(original);}}

        },3);
    }else{
        cpu_team->run([&](int ith,int nth){for(int row=ith;row<j.count*j.ff;row+=nth)gate_up(row);});
        for(int e=0;e<j.count;++e)quant_down(e);
        cpu_team->run([&](int ith,int nth){for(int row=ith;row<j.count*j.hidden;row+=nth)down(row);});
    }
}
void compute(void * opaque){
    auto&j=*static_cast<job*>(opaque);double weighted_work=0;
    for(auto&v:j.prepared_data)v.fill(nullptr);
    if(j.box.device_dispatch){
        auto&choice=*j.box.selection;j.count=choice.count;j.box.tokens=choice.tokens;
        if(j.count<0||j.count>MANA_ENGINE41_BATCH_POSITIONS||j.box.tokens<1||j.box.tokens>MANA_ENGINE41_BATCH_TOKENS)throw std::runtime_error("invalid GPU CPU batch");
        std::fill(j.box.positions,j.box.positions+MANA_ENGINE41_BATCH_POSITIONS,-1);
        for(int k=0;k<j.count;++k){int e=choice.ids[k];
            if(e<0||size_t(e*3+2)>=j.device_host_weights.size()||choice.positions[k]<0||choice.positions[k]>=j.box.tokens*MANA_ENGINE41_ROUTED_EXPERTS)
                throw std::runtime_error("invalid GPU CPU selection");
            j.box.positions[k]=choice.positions[k];j.expert_ids[k]=e;
            for(int p=0;p<3;++p){j.data[k][p]=(const char*)j.device_host_weights[e*3+p];if(!j.data[k][p])throw std::runtime_error("CPU expert payload not ready");}
            double factor=1;
            if(execution_limit){j.demand[e]+=1.0;auto it=j.prepared.find(e);if(it!=j.prepared.end()){
                ++execution_hits;factor=it->second.factor;for(int p=0;p<3;++p)if(!it->second.data[p].empty())j.prepared_data[k][p]=it->second.data[p].data();
            }else ++execution_misses;}
            weighted_work+=factor;

        }
    }
    if(j.box.device_dispatch){j.box.selection->cpu_elapsed_ns=0;j.box.selection->cpu_weighted_work=weighted_work;}
    if(!j.count)return;
    int unique=0;for(int e=0;e<j.count;++e){bool seen=false;for(int k=0;k<e;++k)seen|=j.data[k][0]==j.data[e][0];unique+=!seen;}
    unique_expert_count+=unique;if(j.box.tokens>1)++batch_calls;
    const char* audit_flag=std::getenv("MANA_ENGINE41_PREPARED_VERIFY");
    bool audit=execution_limit&&audit_flag&&std::atoi(audit_flag)>0;
    std::vector<float> expected;
    if(audit){auto saved=j.prepared_data;for(auto&v:j.prepared_data)v.fill(nullptr);
        compute_impl(j,false);expected.assign(j.box.output,j.box.output+j.count*j.hidden);j.prepared_data=saved;}
    auto start=std::chrono::steady_clock::now();
    compute_impl(j,phased_mode());
    const char* math_flag=std::getenv("MANA_ENGINE41_CPU_MATH_VERIFY");
    static int math_verified=0;
    if(math_flag && math_verified<std::atoi(math_flag)){
        double relative=mana_engine_cpu_graph_audit(j,j.openai,j.gate_bias.empty()?nullptr:j.gate_bias.data(),j.up_bias.empty()?nullptr:j.up_bias.data(),j.expert_ids.data());++math_verified;
        fprintf(stderr,"CPU_MATH_VERIFIED batch=%d experts=%d rel_l2=%.9g\n",math_verified,j.count,relative);
    }
    if(audit){if(std::memcmp(expected.data(),j.box.output,expected.size()*sizeof(float)))throw std::runtime_error("prepared CPU FFN differs from original execution");execution_verified_values+=expected.size();}
    double elapsed=(double)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
    if(weighted_work>0)j.cpu_reference_ns.store(.75*j.cpu_reference_ns.load()+.25*elapsed/weighted_work);
    j.cpu_per_expert_ns.store(0.75*j.cpu_per_expert_ns.load()+0.25*elapsed/j.count);
    if(j.box.device_dispatch){j.box.selection->cpu_ns=j.cpu_per_expert_ns.load();j.box.selection->cpu_elapsed_ns=elapsed;j.box.selection->cpu_reference_ns=j.cpu_reference_ns.load();}expert_count+=j.count;cpu_ns+=(uint64_t)elapsed;
}
}
void hybrid_configure(int quota,int threads){if(quota < -1 || quota>MANA_ENGINE41_ROUTED_EXPERTS || threads<1 || threads>256)throw std::runtime_error("invalid hybrid CPU configuration");
    const auto abi=mana_engine41_selection_abi_signature();
    if(mana_engine41_route_selection_abi()!=abi||mana_engine41_feedback_selection_abi()!=abi||mana_engine41_hybrid_selection_abi()!=abi)
        throw std::runtime_error("mixed native CPU/CUDA/feedback ABI; rebuild the project executor");
    configured_quota=quota<0?2:quota;configured_threads=threads;resident_only=quota<0;
    if(quota<0)if(const char*maximum=std::getenv("MANA_ENGINE41_AUTO_CPU_MAX")){
        configured_quota=std::atoi(maximum);
        if(configured_quota<1||configured_quota>MANA_ENGINE41_ROUTED_EXPERTS)throw std::runtime_error("invalid automatic CPU expert maximum");
    }
    const char* prep_ms=std::getenv("MANA_ENGINE41_PREPARE_MS");
    if(prep_ms){char*end=nullptr;double n=std::strtod(prep_ms,&end);
        if(end==prep_ms||*end||!std::isfinite(n)||n<0||n>60000)throw std::runtime_error("invalid CPU cache preparation budget");
        execution_prepare_budget_ms=n;}
    const char* mb=std::getenv("MANA_ENGINE41_CPU_PREPARED_MIB");
    if(mb&&mana_engine41_prepared_block_bytes()){char*end=nullptr;auto n=std::strtoull(mb,&end,10);if(end==mb||*end||n>262144)throw std::runtime_error("invalid CPU prepared cache MiB");execution_limit=size_t(n)*1024*1024;}

}
void hybrid_storage_hint(int layer,const unsigned*presence,double step,double floor){
 if(layer<0||layer>=int(jobs.size())||!jobs[layer]||!jobs[layer]->box.selection)return;
 auto*s=jobs[layer]->box.selection;s->storage_presence=presence;s->storage_step_ns=step;s->storage_floor_ns=floor;
}
int hybrid_quota(){return configured_quota;}
bool hybrid_automatic(){return resident_only;}
bool hybrid_batch_enabled(){const char*s=std::getenv("MANA_ENGINE41_BATCH_HYBRID");return s&&std::atoi(s)>0;}
int hybrid_selected_quota(int layer,int misses,size_t bytes){
    if(layer<0||layer>=(int)jobs.size())return 0;
    if(!resident_only)return configured_quota;if(!jobs[layer])return 0;
    return mana_engine41_dispatch::quota(misses,configured_quota,jobs[layer]->cpu_per_expert_ns.load(),bytes,mana_engine41_hybrid_bandwidth());
}
void hybrid_layer(int layer,const std::vector<ggml_tensor*>& w,float clamp,bool openai,ggml_tensor* gate_bias,ggml_tensor* up_bias){
    if(!hybrid_quota())return;
    if(layer<0||layer>=128||w.size()!=3)throw std::runtime_error("unsupported hybrid layer");
    // Caller supplies gate, up, down, as llama_moe_cache_layer_experts does.
    auto j=std::make_unique<job>();j->weights=w;j->hidden=(int)w[0]->ne[0];j->ff=(int)w[0]->ne[1];j->clamp=openai?7.0f:clamp;j->openai=openai;
    auto load_bias=[&](ggml_tensor*t,std::vector<float>&v){if(!t)return;
        if(t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||ggml_nelements(t)!=j->ff*w[0]->ne[2])throw std::runtime_error("unsupported CPU expert bias");
        v.resize(ggml_nelements(t));ggml_backend_tensor_get(t,v.data(),0,ggml_nbytes(t));};
    load_bias(gate_bias,j->gate_bias);load_bias(up_bias,j->up_bias);
    j->gate.resize(MANA_ENGINE41_BATCH_POSITIONS*j->ff);j->up.resize(MANA_ENGINE41_BATCH_POSITIONS*j->ff);j->act.resize(MANA_ENGINE41_BATCH_POSITIONS*j->ff);
    for(int i=0;i<3;++i){auto*t=ggml_get_type_traits_cpu(w[i]->type);if(!t->vec_dot)throw std::runtime_error("missing CPU quantized dot kernel");
        j->quant[i].resize((i==2?MANA_ENGINE41_BATCH_POSITIONS:MANA_ENGINE41_BATCH_TOKENS)*ggml_row_size(t->vec_dot_type,w[i]->ne[0]));}
    if(execution_limit)j->demand.resize(w[0]->ne[2]);
    j->box.compute=compute;j->box.owner=j.get();j->box.hidden=j->hidden;
    mana_engine41_hybrid_register(layer,&j->box);jobs[layer]=std::move(j);
    if(!cpu_team)cpu_team=std::make_unique<team>(configured_threads);
    const char*spin=std::getenv("MANA_ENGINE41_SPIN_TEAM");
    if(spin&&std::atoi(spin)>0){if(!cpu_spin_team)cpu_spin_team=std::make_unique<adaptive_spin_team>(configured_threads);}
    else if(!cpu_phase_team)cpu_phase_team=std::make_unique<row_team>(configured_threads);
}
void hybrid_prepare(int layer,const std::vector<int32_t>& ids,const std::vector<int32_t>& chosen){
    if(!hybrid_quota())return;
    if(layer<0||layer>=(int)jobs.size())throw std::runtime_error("unsupported hybrid layer index");
    if(mana_engine41_hybrid_service_error())throw std::runtime_error("CPU expert worker failed");
    if(!jobs[layer])return;auto&j=*jobs[layer];j.box.device_dispatch=false;j.box.tokens=1;j.release();for(auto&v:j.prepared_data)v.fill(nullptr);j.count=0;std::fill(j.box.positions,j.box.positions+MANA_ENGINE41_BATCH_POSITIONS,-1);
    const char* parallel_flag=std::getenv("MANA_ENGINE41_CPU_ACQUIRE_PARALLEL");
    if(parallel_flag&&std::atoi(parallel_flag)&&!chosen.empty()){
        // Control experiment: same chosen IDs, projections, leases and arithmetic.
        // Only preparation concurrency changes; GPU cache policy stays untouched.
        j.count=(int)chosen.size();j.leases.resize(chosen.size()*3,nullptr);
        for(size_t slot=0;slot<chosen.size();++slot){
            auto it=std::find(ids.begin(),ids.end(),chosen[slot]);
            if(it==ids.end())throw std::runtime_error("unrouted CPU expert");
            j.box.positions[slot]=(int)(it-ids.begin());j.expert_ids[slot]=chosen[slot];
        }
        cpu_team->run([&](int ith,int nth){
            for(size_t at=ith;at<chosen.size()*3;at+=nth){
                size_t slot=at/3,ip=at%3;void*h=nullptr;
                const char*p=(const char*)cpu_acquire(j.weights[ip],chosen[slot],&h);
                j.data[slot][ip]=p;j.leases[at]=h;
            }
        });
    }else{
    for(int e:chosen){int slot=j.count++;auto it=std::find(ids.begin(),ids.end(),e);if(it==ids.end())throw std::runtime_error("unrouted CPU expert");
        j.box.positions[slot]=(int)(it-ids.begin());j.expert_ids[slot]=e;for(int ip=0;ip<3;++ip){void*h=nullptr;j.data[slot][ip]=(const char*)cpu_acquire(j.weights[ip],e,&h);j.leases.push_back(h);}}
    }
    active_job=&j;
}
void hybrid_bind_device(int layer,const std::vector<const void*>& pointers){
    if(layer<0||layer>=(int)jobs.size()||!jobs[layer])throw std::runtime_error("missing GPU CPU layer");
    auto&j=*jobs[layer];
    if(!pointers.empty())j.device_host_weights=pointers;
    if(j.device_host_weights.size()!=size_t(j.weights[0]->ne[2])*3)throw std::runtime_error("missing resident CPU pointers");
    j.box.device_dispatch=true;
}
void hybrid_set_device_weight(int layer,int expert,int projection,const void*pointer){
    if(layer<0||layer>=jobs.size()||!jobs[layer]||expert<0||projection<0||projection>=3||!pointer)
        throw std::runtime_error("invalid demand CPU pointer");
    auto&j=*jobs[layer];size_t at=size_t(expert)*3+projection;
    if(at>=j.device_host_weights.size())throw std::runtime_error("unbound demand CPU table");
    j.device_host_weights[at]=pointer;
}
double hybrid_cpu_cost(int layer){return layer>=0&&layer<(int)jobs.size()&&jobs[layer]?jobs[layer]->cpu_per_expert_ns.load():0;}
void hybrid_release(){if(active_job){active_job->release();active_job=nullptr;}}
void hybrid_shutdown(){mana_engine41_hybrid_destroy();hybrid_clear_execution_cache();hybrid_release();for(auto&j:jobs)j.reset();cpu_team.reset();cpu_phase_team.reset();cpu_spin_team.reset();}
#include "prepared_cache.h"
std::string hybrid_audit(const std::string& output){
    std::ofstream dump(output,std::ios::binary);if(!dump)throw std::runtime_error("cannot create CPU audit dump");
    nlohmann::ordered_json records=nlohmann::ordered_json::array();
    size_t values=0;
    for(size_t il=0;il<jobs.size();++il)if(jobs[il]){
        auto&j=*jobs[il];
        for(int count:{1,2,MANA_ENGINE41_ROUTED_EXPERTS}){
            std::vector<int32_t> ids;for(int e=0;e<count;++e)ids.push_back(e);
            hybrid_prepare((int)il,ids,ids);
            for(int i=0;i<j.hidden;++i)j.box.input[i]=0.2f*std::sin(float(i)*0.013f)+0.03f*std::cos(float(i)*0.07f);
            compute_impl(j,false);
            std::vector<float> expected(j.box.output,j.box.output+count*j.hidden);
            compute_impl(j,true);
            for(size_t i=0;i<expected.size();++i)if(!std::isfinite(expected[i])||j.box.output[i]!=expected[i])
                throw std::runtime_error("phased CPU FFN differs from reference at layer "+std::to_string(il));
            values+=expected.size();
            dump.write((const char*)expected.data(),expected.size()*sizeof(float));if(!dump)throw std::runtime_error("CPU audit dump failed");
            double reference_ms=0,phased_ms=0;
            for(int repeat=0;repeat<3;++repeat){
                for(int order=0;order<2;++order){bool candidate=(repeat+order)%2;auto start=std::chrono::steady_clock::now();
                    compute_impl(j,candidate);
                    double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                    (candidate?phased_ms:reference_ms)+=elapsed;
                }
            }
            records.push_back({{"layer",il},{"experts",count},{"gate_type",ggml_type_name(j.weights[0]->type)},
                {"up_type",ggml_type_name(j.weights[1]->type)},{"down_type",ggml_type_name(j.weights[2]->type)},
                {"reference_ms",reference_ms/3},{"phased_ms",phased_ms/3}});
            j.count=0;j.release();
        }
        for(int tokens:{2,6})for(int unique:{1,2,MANA_ENGINE41_ROUTED_EXPERTS}){
            std::vector<int32_t> ids;for(int e=0;e<unique;++e)ids.push_back(e);
            hybrid_prepare((int)il,ids,ids);
            auto pointers=j.data;float*input=j.box.input;
            for(int t=0;t<tokens;++t)for(int i=0;i<j.hidden;++i)input[t*j.hidden+i]=0.2f*std::sin(float(i)*.013f+t*.2f)+.03f*std::cos(float(i)*.07f);
            std::vector<float> expected(tokens*unique*j.hidden);
            for(int t=0;t<tokens;++t){j.box.input=input+t*j.hidden;j.box.tokens=1;j.count=unique;
                compute_impl(j,false);std::copy_n(j.box.output,unique*j.hidden,expected.data()+t*unique*j.hidden);}
            j.box.input=input;j.box.tokens=tokens;j.count=tokens*unique;
            for(int t=0;t<tokens;++t)for(int e=0;e<unique;++e){int i=t*unique+e;j.data[i]=pointers[e];j.box.positions[i]=t*MANA_ENGINE41_ROUTED_EXPERTS+e;j.expert_ids[i]=e;}
            compute_impl(j,true);
            for(size_t i=0;i<expected.size();++i)if(!std::isfinite(expected[i])||j.box.output[i]!=expected[i])throw std::runtime_error("batched CPU FFN differs from independent tokens at layer "+std::to_string(il));
            values+=expected.size();dump.write((const char*)expected.data(),expected.size()*sizeof(float));
            double flat_ms=0,group_ms=0;
            for(int repeat=0;repeat<3;++repeat)for(int order=0;order<2;++order){bool grouped=(repeat+order)%2;auto start=std::chrono::steady_clock::now();compute_impl(j,grouped);
                double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();(grouped?group_ms:flat_ms)+=elapsed;}
            records.push_back({{"layer",il},{"tokens",tokens},{"unique_experts",unique},{"occurrences",j.count},{"reference_ms",flat_ms/3},{"phased_ms",group_ms/3}});
            j.count=0;j.box.tokens=1;j.release();
        }
    }
    active_job=nullptr;
    return nlohmann::ordered_json{{"exact_values",values},{"values_file",output},{"cases",records}}.dump();
}
std::string hybrid_statistics(){uint64_t fc[3]={};double ft[6]={},critical[4]={};mana_engine41_feedback_stats(fc,ft);mana_engine41_feedback_critical_stats(critical);size_t host_bytes=0,gpu_bytes=0,layers=0;
    for(auto&j:jobs)if(j){++layers;host_bytes+=(j->hidden*(MANA_ENGINE41_BATCH_TOKENS+MANA_ENGINE41_BATCH_POSITIONS)+MANA_ENGINE41_BATCH_POSITIONS)*sizeof(float)+(j->gate.size()+j->up.size()+j->act.size())*sizeof(float);for(auto&q:j->quant)host_bytes+=q.size();gpu_bytes+=(j->hidden*MANA_ENGINE41_BATCH_POSITIONS+MANA_ENGINE41_BATCH_POSITIONS)*sizeof(float);}
    uint64_t overlap[1]{};double delivery[2]{};mana_engine41_feedback_overlap_stats(overlap,delivery);
    uint64_t storage_evals=0,storage_changes=0;for(auto&j:jobs)if(j&&j->box.selection){storage_evals+=j->box.selection->storage_evaluations;storage_changes+=j->box.selection->storage_changed;}
    return nlohmann::ordered_json{{"storage_dispatch_evaluations",storage_evals},{"storage_dispatch_changes",storage_changes},{"selection_abi",mana_engine41_selection_abi_signature()},{"feedback_overlap_samples",overlap[0]},{"feedback_exposed_transfer_ms",delivery[0]},{"feedback_common_supply_ms",delivery[1]},{"feedback_pre_gather_ms",critical[0]},{"feedback_cpu_tail_ms",critical[1]},{"feedback_gpu_tail_ms",critical[2]},{"feedback_critical_span_ms",critical[3]},{"feedback_samples",fc[0]},{"feedback_errors",fc[1]},{"feedback_applied_samples",fc[2]},{"feedback_poll_ms",ft[0]},{"feedback_gather_ms",ft[1]},{"feedback_gpu_math_ms",ft[2]},{"feedback_cpu_lag_ms",ft[3]},{"feedback_handoff_ms",ft[4]},{"feedback_clock_uncertainty_ms",ft[5]},{"prepared_capacity_bytes",execution_limit},{"prepared_resident_bytes",execution_bytes},{"prepared_hits",execution_hits},{"prepared_misses",execution_misses},{"prepared_builds",execution_builds},{"prepared_verified_values",execution_verified_values},{"prepared_ms",execution_prepare_ms},{"prepared_budget_ms",execution_prepare_budget_ms},{"prepared_deferred",execution_deferred},{"cpu_experts",expert_count.load()},{"cpu_unique_experts",unique_expert_count.load()},{"cpu_batch_calls",batch_calls.load()},{"batch_hybrid_enabled",hybrid_batch_enabled()},{"cpu_ffn_ms",cpu_ns.load()/1e6},{"quota",hybrid_quota()},{"resident_only",false},{"automatic",resident_only},{"h2d_calibration_bytes_per_ns",mana_engine41_hybrid_bandwidth()},{"cpu_threads",configured_threads},{"cpu_activation_kernel","q8k"},{"cpu_phased",phased_mode()},{"cpu_spin_team",bool(cpu_spin_team)},{"handoff",(std::getenv("MANA_ENGINE41_PERSISTENT_CPU")&&std::atoi(std::getenv("MANA_ENGINE41_PERSISTENT_CPU")))?"persistent-mailbox":"callback"},{"result_delivery",layers?mana_engine41_hybrid_result_delivery():"disabled"},{"host_workspace_bytes",host_bytes},{"gpu_workspace_bytes",gpu_bytes},{"layers",layers}}.dump();}
}
