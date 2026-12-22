#include "storage_pool.h"
#include "batch_dispatch.h"
#include <iostream>
using namespace mana_engine_storage;
static void require(bool ok,const char*why){if(!ok)throw std::runtime_error(why);}
int main(){try{
    depth_policy fast(8);fast.observe(8,8,1024,true);require(fast.limit==4,"start depth trial");
    fast.observe(4,4,1024,true);require(fast.limit==8,"restore depth reference");fast.observe(8,8,1024,true);
    require(fast.limit==8&&fast.rejected==1,"reject bandwidth regression");
    depth_policy slow(8);slow.observe(2,8,1024,true);slow.observe(2,4,1024,true);slow.observe(2,8,1024,true);
    require(slow.limit==4&&slow.accepted==1,"accept equal bandwidth lower latency");
    depth_policy changing(8);changing.observe(2,8,1024,true);changing.observe(2,4,2048,true);changing.observe(2,8,1024,true);
    require(changing.limit==8&&changing.rejected==1,"reject mixed request size comparison");
    controller c(4,7);pool p(4,true);std::atomic<int> live{0},peak{0},completed{0};
    std::vector<std::future<void>> jobs;
    for(int i=0;i<96;++i)jobs.push_back(p.submit([&,i]{
        controller::read_scope read(&c,65536);int n=++live,old=peak;while(n>old&&!peak.compare_exchange_weak(old,n)){}
        std::this_thread::sleep_for(std::chrono::microseconds(100));--live;++completed;
        if(i==23)throw std::runtime_error("injected I/O error");read.success=true;
    },i%2==0));
    int failures=0;for(auto&f:jobs)try{f.get();}catch(...){++failures;}
    auto s=c.snapshot();require(completed==96&&failures==1&&s.failures==1,"exception propagation/drain");
    require(s.active==0&&peak<=4&&s.reads==95,"concurrency leak or bound");c.phase(true);
    // A speculative backlog may not starve a demand task.
    std::promise<void> release;auto gate=release.get_future().share();std::atomic<int> entered{0};pool priority(3,true);
    std::vector<std::future<void>> bg;for(int i=0;i<20;++i)bg.push_back(priority.submit([&]{++entered;gate.wait();},true));
    auto demand=priority.submit([]{});bool ready=demand.wait_for(std::chrono::seconds(2))==std::future_status::ready;bool bounded=entered<=2;
    release.set_value();for(auto&f:bg)f.get();
    require(ready,"demand starved behind prefetch");require(bounded,"background consumed reserved demand worker");
    size_t cap=64*1024*1024,expert=1024*1024;
    require(c.window(cap,expert)<=cap&&c.window(cap,expert)>=expert,"prefetch capacity bound");
    c.prefetch_outcome(1024,true,1000000);c.prefetch_outcome(2048,false,0);
    require(c.snapshot().prefetch_used==1024&&c.snapshot().prefetch_wasted==2048,"prefetch outcomes");
    controller known(4,7);known.prefetch_outcome(64*1024*1024,true,1000000);
    require(known.window(cap,expert)==cap,"useful known-demand prefetch was made serial");
    known.prefetch_outcome(128*1024*1024,false,0);
    require(known.window(cap,expert)<cap&&known.window(cap,expert)>=expert*4,"unused prefetch did not shrink safely");
    controller retention(4,8),placement(4,16),legacy(4,4);
    require(retention.retention_enabled()&&!retention.placement_enabled(),"retention not isolated");
    require(placement.placement_enabled()&&!placement.retention_enabled(),"placement not isolated");
    require(legacy.retention_enabled()&&legacy.placement_enabled(),"legacy mask changed");
    controller disabled(4,0);require(disabled.window(cap,expert)==cap&&disabled.retention_multiplier(expert)==1,"off mode changed policy");
    int ids[MANA_ENGINE41_ROUTED_EXPERTS],map[512],mask[MANA_ENGINE41_BATCH_POSITIONS];unsigned resident[512]{};
    std::fill(map,map+512,-1);for(int i=0;i<MANA_ENGINE41_ROUTED_EXPERTS;++i)ids[i]=i;
    mana_engine41_device_selection choice{};choice.storage_presence=resident;choice.storage_step_ns=2000000;choice.storage_floor_ns=3000000;
    resident[MANA_ENGINE41_ROUTED_EXPERTS-1]=resident[MANA_ENGINE41_ROUTED_EXPERTS-2]=7;
    double ready_gpu_ns=(MANA_ENGINE41_ROUTED_EXPERTS+1)*2000000.0;
    int quota=mana_engine41_select_batch_cpu(ids,MANA_ENGINE41_ROUTED_EXPERTS,map,2,true,200000,400000,&choice,mask,ready_gpu_ns);
    require(quota==2&&choice.count==2&&choice.storage_evaluations==1,"storage dispatch budget");
    for(int i=0;i<choice.count;++i)require(resident[choice.ids[i]]==7,"CPU did not start from RAM-ready experts");
    quota=mana_engine41_select_batch_cpu(ids,MANA_ENGINE41_ROUTED_EXPERTS,map,2,true,200000,400000,&choice,mask,ready_gpu_ns,80000,100000000,true);
    require(quota==0,"storage policy omitted measured CPU readiness lag");
    // GPU timing already includes an approximately 8 ms common supply span.
    // Counting supply twice would incorrectly make two 5.5 ms CPU experts fit.
    int six[6]={0,1,2,3,4,5},frequency[6]={1,1,1,1,1,1},last[6]={0,1,2,3,4,5};
    unsigned six_ready[512]{};six_ready[4]=six_ready[5]=7;choice.storage_presence=six_ready;
    quota=mana_engine41_storage_quota(six,frequency,last,6,2,0,5500000,400000,9000000,80000,0,true,nullptr,&choice);
    require(quota==1,"storage supply was counted twice in the GPU timeline");
    choice={};mana_engine41_select_batch_cpu(ids,MANA_ENGINE41_ROUTED_EXPERTS,map,1,false,200000,400000,&choice,mask);
    require(choice.count==1&&choice.storage_evaluations==0,"fixed placement changed");
    std::cout<<"PASS: depth A-B-A, workload guard, priority, failure drain, capacity, off mode\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
