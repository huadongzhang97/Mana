#include "prefill_window.h"

namespace mana_engine41 {
 std::vector<std::future<void>> ahead_futures;
 size_t ahead_queued=0,ahead_window_peak=0,ahead_groups=0;
 double ahead_wait_ms=0;
 std::vector<int> ahead_ends;
 std::vector<double> ahead_ratios,ahead_waits;
 double ahead_fraction=1.0;
 bool ahead_full_when_fits=true;
 size_t ahead_full_overrides=0;
 std::chrono::steady_clock::time_point ahead_issued;
void start_ahead(){
 if(!ahead_futures.empty())throw std::runtime_error("unreleased prefetch");
 ahead_queued=ahead_groups=ahead_window_peak=0;
 ahead_wait_ms=0;ahead_waits.clear();ahead_ratios.clear();
 const char *full=std::getenv("MANA_ENGINE_PREFILL_FULL_WINDOW");
 ahead_full_when_fits=!full||std::atoi(full)>0;
 ahead_full_overrides=0;
 ahead_ends=mana_engine_residency::pool.ends;
}
std::string ahead_stats(){
 return json{{"queued_bytes",ahead_queued},{"protected_peak_bytes",ahead_window_peak},
             {"wait_ms",ahead_wait_ms},{"fractions",ahead_ratios},
             {"full_window_overrides",ahead_full_overrides}}.dump();
}
void finish_ahead(){
 auto t=std::chrono::steady_clock::now();std::exception_ptr fail;
 const bool pending=!ahead_futures.empty();
 for(auto &f:ahead_futures)try{f.get();}catch(...){if(!fail)fail=std::current_exception();}
 ahead_futures.clear();
 double wait=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
 ahead_wait_ms+=wait;
 if(pending){
   ahead_waits.push_back(wait);
   double overlap=std::chrono::duration<double,std::milli>(t-ahead_issued).count();
   double ratio=overlap/std::max(0.01,overlap+wait);
   if(ratio<0.88)ahead_fraction=std::max(0.15,ahead_fraction*(0.5+0.5*ratio));
   else if(ratio>0.98)ahead_fraction=std::min(1.,ahead_fraction+0.06);
 }
 if(fail)std::rethrow_exception(fail);
}
void read_ahead(int layer){
 auto &pool=mana_engine_residency::pool;
 if(!pool.ahead||!mana_engine_storage::expert_prefetch()||!pool.enabled||layer>=ahead_ends.back())return;
 if(!ahead_futures.empty())throw std::runtime_error("outstanding prefetch");
 if(!ahead_groups){
    const double more=pool.tokens>pool.width?double(pool.tokens-pool.width)/pool.width:0.;
    ahead_fraction=std::clamp(more/2.7,0.,1.);
 }
 const auto next=std::upper_bound(ahead_ends.begin(),ahead_ends.end(),layer);
 if(next==ahead_ends.end())return;
 const int hi=*next;
 std::vector<std::pair<std::string,const tensor*>> weights;
 for(auto &item:current->tensors){
  int il=-1;
  if(item.first.find("_exps.weight")==std::string::npos||std::sscanf(item.first.c_str(),"blk.%d.",&il)!=1||il<layer||il>=hi)continue;
  weights.emplace_back(item.first,&item.second);
 }
 std::sort(weights.begin(),weights.end(),[](auto &a,auto &b){
    int l=-1,r=-1;std::sscanf(a.first.c_str(),"blk.%d.",&l);std::sscanf(b.first.c_str(),"blk.%d.",&r);
    return l!=r?l<r:a.second->offset<b.second->offset;
 });
 auto& c=current->experts;
 size_t total=0;
 struct job {const tensor *t;size_t offset,size;};
 std::vector<job> jobs;
 {
   std::lock_guard<std::mutex> lock(c.mutex);
   for(auto &k:c.protected_keys)total+=k.bytes;
   const size_t next_bytes=std::accumulate(joint_weights.begin()+layer,joint_weights.begin()+hi,uint64_t(0));
   const auto window=mana_engine_prefill::next_window(pool,c.capacity,total,next_bytes,ahead_fraction,ahead_full_when_fits);
   const size_t cap=window.cap;
   ahead_ratios.push_back(window.fraction);
   ahead_full_overrides+=window.fraction>ahead_fraction;
   size_t queued=0;
   for(auto &item:weights){
    auto t=item.second;
    const size_t stride=t->bytes/t->count;
    for(size_t e=0;e<t->count;++e){
     size_t pos=t->offset+e*stride,begin=pos&~4095ull;
     key k{t->source.get(),begin,size_t(((pos+stride+4095)&~4095ull)-begin)};
     if(k.bytes>cap-queued)break;
     queued+=k.bytes;
     if(c.protect(k))total+=k.bytes;
     if(c.entries.count(k))continue;
     jobs.push_back({t,e*stride,stride});ahead_queued+=k.bytes;
    }
   }
   ahead_window_peak=std::max(ahead_window_peak,total);
 }
 ++ahead_groups;
 ahead_issued=std::chrono::steady_clock::now();
 ahead_futures.reserve(jobs.size());
 for(auto j:jobs)ahead_futures.push_back(current->io->submit([j]{read(*j.t,j.offset,j.size,false,false);},true));
}
}

