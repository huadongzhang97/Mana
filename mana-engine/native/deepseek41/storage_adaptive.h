#pragma once
// Online expert-read control. No calibration reads, payload changes or CUDA calls.
// Small embedding gathers have their own batching path and do not train this model.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
namespace mana_engine_storage {
inline thread_local bool prefetch_task=false;
struct task_scope {bool previous;explicit task_scope(bool p):previous(prefetch_task){prefetch_task=p;}~task_scope(){prefetch_task=previous;}};
inline double now_ns(){return std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();}
inline int configured_mode(){
    const char*s=std::getenv("MANA_ENGINE_STORAGE_ADAPTIVE");
    if(!s||std::string(s)=="off"||std::string(s)=="0")return 0;
    if(std::string(s)!="auto"&&std::string(s)!="1")throw std::runtime_error("MANA_ENGINE_STORAGE_ADAPTIVE must be auto/off");
    const char*c=std::getenv("MANA_ENGINE_STORAGE_COMPONENTS");
    if(!c)return 7;
    char*end=nullptr;long n=std::strtol(c,&end,10);
    if(end==c||*end||n<0||n>31)throw std::runtime_error("storage component mask must be 0..31");
    return int(n);
}
// A-B-A probes avoid treating a workload slowdown during B as a depth benefit.
// Accept fewer in-flight reads only when throughput is maintained and latency
// improves. Insufficient saturation or changing request sizes invalidate a probe.
struct depth_policy {
    int maximum=1,limit=1,reference=1,trial=1,stage=0,cooldown=0;
    double rate_a=0,rate_b=0,lat_a=0,lat_b=0,size_a=0,size_b=0;
    uint64_t probes=0,accepted=0,rejected=0;
    explicit depth_policy(int n=1):maximum(n),limit(n),reference(n),trial(n){}
    bool observe(double rate,double latency,double mean_bytes,bool saturated){
        if(!saturated||rate<=0||latency<=0||!std::isfinite(rate+latency+mean_bytes))return false;
        if(cooldown){--cooldown;return false;}
        int old=limit;
        if(stage==0){
            if(limit==1){trial=std::min(maximum,2);}else trial=std::max(1,limit/2);
            if(trial==limit)return false;
            reference=limit;rate_a=rate;lat_a=latency;size_a=mean_bytes;limit=trial;stage=1;++probes;
        }else if(stage==1){rate_b=rate;lat_b=latency;size_b=mean_bytes;limit=reference;stage=2;}
        else{
            double base=.5*(rate_a+rate),lat=.5*(lat_a+latency);
            bool comparable=std::abs(size_b/size_a-1)<.25&&std::abs(mean_bytes/size_a-1)<.25&&std::abs(rate/rate_a-1)<.30;
            bool good=comparable&&rate_b>=base*.98&&lat_b<=lat*1.05;
            if(trial>reference)good=comparable&&rate_b>base*1.08;
            if(good){limit=trial;++accepted;}else{limit=reference;++rejected;}
            stage=0;cooldown=12;
        }
        return old!=limit;
    }
};
struct observation {
    uint64_t reads=0,bytes=0,failures=0,waits=0,changes=0,prefetch_used=0,prefetch_wasted=0;
    double service_ns=0,admission_ns=0,busy_ns=0,rate=0;
    int active=0,peak=0,limit=0,mode=0;
    depth_policy phases[2];
};
class controller {
    mutable std::mutex mutex_;std::condition_variable wake_;
    int mode_,maximum_,active_=0,background_=0,waiting_demand_=0,phase_=0;
    double last_=0,busy_=0,saturated_=0,service_=0;uint64_t bytes_=0,reads_=0;int peak_=0;
    depth_policy policy_[2];observation total_;
    std::array<std::atomic<double>,25> costs_{};
    std::atomic<double> rate_{0},lead_ns_{10000000.0};
    std::atomic<uint64_t> useful_{0},wasted_{0};
    std::atomic<int> published_limit_;
    static int bucket(size_t bytes){int b=0;while(bytes>1&&b<24){bytes>>=1;++b;}return b;}
    void meter(double at){if(last_&&active_){busy_+=at-last_;total_.busy_ns+=at-last_;if(active_>=std::max(1,policy_[phase_].limit-1))saturated_+=at-last_;}last_=at;}
    void clear_window(){busy_=saturated_=service_=0;bytes_=reads_=0;peak_=active_;}
    void train(){
        if(reads_<48||bytes_<16*1024*1024||busy_<20000000)return;
        double rate=bytes_/busy_,lat=service_/reads_,size=double(bytes_)/reads_;
        double old=rate_.load();rate_.store(old?old*.8+rate*.2:rate);
        if((mode_&1)&&policy_[phase_].observe(rate,lat,size,saturated_/busy_>.25)){
            ++total_.changes;published_limit_=policy_[phase_].limit;wake_.notify_all();
        }
        clear_window();
    }
public:
    explicit controller(int workers,int mode):mode_(mode),maximum_(workers),policy_{depth_policy(workers),depth_policy(workers)},published_limit_(workers){
        if(workers<1||workers>32||mode<0||mode>31)throw std::runtime_error("invalid storage controller configuration");
        for(auto&c:costs_)c.store(0);
    }
    // Bit 4 retains its historical combined meaning. Bits 8 and 16 isolate
    // retention and placement so a cache effect cannot masquerade as dispatch.
    bool enabled()const{return mode_!=0;}bool prefetch_enabled()const{return (mode_&2)!=0;}
    bool retention_enabled()const{return (mode_&12)!=0;}
    bool placement_enabled()const{return (mode_&20)!=0;}
    bool cost_enabled()const{return retention_enabled()||placement_enabled();}
    int limit()const{return published_limit_.load();}
    double bytes_per_ns()const{return rate_.load();}
    struct ticket {double start=0;size_t bytes=0;bool background=false;};
    ticket enter(size_t bytes){
        if(!enabled()||bytes<65536)return {};
        bool bg=prefetch_task;double start=now_ns();std::unique_lock<std::mutex> lock(mutex_);
        if(!bg)++waiting_demand_;
        auto allowed=[&]{int n=(mode_&1)?policy_[phase_].limit:maximum_;
            return active_<n&&(!(mode_&2)||!bg||(!waiting_demand_&&background_<std::max(1,n-1)));};
        if(!allowed())++total_.waits;
        wake_.wait(lock,allowed);if(!bg)--waiting_demand_;
        double at=now_ns();meter(at);++active_;background_+=bg;peak_=std::max(peak_,active_);total_.peak=std::max(total_.peak,active_);
        total_.admission_ns+=at-start;return {at,bytes,bg};
    }
    void leave(ticket t,bool success){
        if(!t.start)return;
        double at=now_ns(),elapsed=at-t.start;std::lock_guard<std::mutex> lock(mutex_);meter(at);--active_;background_-=t.background;
        if(success){++total_.reads;total_.bytes+=t.bytes;total_.service_ns+=elapsed;++reads_;bytes_+=t.bytes;service_+=elapsed;
            int b=bucket(t.bytes);double old=costs_[b].load(),value=elapsed/t.bytes;costs_[b].store(old?old*.875+value*.125:value);
            train();
        }else{++total_.failures;clear_window();}
        wake_.notify_all();
    }
    struct read_scope {
        controller*c;ticket t;bool success=false;
        read_scope(controller*p,size_t n):c(p),t(p?p->enter(n):ticket{}){}
        ~read_scope(){if(c)c->leave(t,success);}
    };
    // Call only at synchronized prefill/decode boundaries, never while reads run.
    void phase(bool decode){std::lock_guard<std::mutex> lock(mutex_);
        if(active_)throw std::runtime_error("storage phase changed with live reads");
        phase_=decode?1:0;clear_window();last_=now_ns();published_limit_=policy_[phase_].limit;wake_.notify_all();}
    double cost_ns(size_t bytes)const{
        double cost=costs_[bucket(bytes)].load(),rate=rate_.load();
        return cost>0?cost*bytes:rate>0?bytes/rate:0;
    }
    double retention_multiplier(size_t bytes)const{
        if(!retention_enabled()||!bytes)return 1;
        double cost=cost_ns(bytes),rate=rate_.load();
        return cost>0&&rate>0?std::clamp(cost*rate/(bytes*double(limit())),.25,4.0):1;
    }
    void prefetch_outcome(size_t bytes,bool used,double lead){
        if(used){useful_+=bytes;if(lead>0){lead=std::clamp(lead,1000000.0,100000000.0);double old=lead_ns_.load();lead_ns_.store(old*.9+lead*.1);}}
        else wasted_+=bytes;
    }
    size_t window(size_t ceiling,size_t expert_bytes)const{
        if(!prefetch_enabled()||!ceiling||!expert_bytes)return ceiling;
        double rate=rate_.load(),lead=lead_ns_.load();
        uint64_t used=useful_,waste=wasted_;double usefulness=(used+waste)>=16*1024*1024?double(used)/double(used+waste):1;
        // These callers already know the required experts. A short measured
        // lead is not evidence that read-ahead was unnecessary: reducing that
        // window can turn the remaining known demand into serial direct reads.
        // Keep the qualified window until actual unused eviction demonstrates
        // waste. Retained-but-not-yet-consumed blocks are not wasted reads.
        if(usefulness>=.90)return ceiling;
        // Two waves avoid starving the three projections of a selected expert.
        size_t floor=std::min(ceiling,expert_bytes*size_t(std::max(2,limit())));
        double budget=rate>0?rate*lead:double(floor)*2;
        budget=std::min(budget,double(ceiling)*std::clamp(usefulness,.25,1.0));
        return std::min(ceiling,std::max(floor,size_t(std::min(double(ceiling),budget))));
    }
    observation snapshot()const{std::lock_guard<std::mutex> lock(mutex_);auto out=total_;
        out.active=active_;out.limit=published_limit_;out.mode=mode_;out.rate=rate_;out.prefetch_used=useful_;out.prefetch_wasted=wasted_;
        out.phases[0]=policy_[0];out.phases[1]=policy_[1];return out;}
};
}
