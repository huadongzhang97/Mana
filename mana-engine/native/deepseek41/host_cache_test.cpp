#include <functional>
#include <unordered_set>
#include "nlohmann/json.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <fstream>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>
#include <cstring>
#include <cstdio>
#include <cstdlib>
using json=nlohmann::ordered_json;
struct block {size_t size;std::unique_ptr<uint8_t[]> bytes;uint8_t*data;
 explicit block(size_t n,bool):size(n),bytes(new uint8_t[n]),data(bytes.get()){} };
struct file {uint64_t size=1ull<<30;std::atomic<int> reads{0};bool slow=false,fail=false;
 void read(uint64_t offset,void*data,size_t bytes){++reads;if(fail)throw std::runtime_error("injected read failure");if(slow)std::this_thread::sleep_for(std::chrono::milliseconds(20));
  for(size_t i=0;i<bytes;++i)((uint8_t*)data)[i]=(uint8_t)((offset/4096+i)%251);}};
struct key {const file*source;uint64_t offset;size_t bytes;bool operator==(const key&k)const{return source==k.source&&offset==k.offset&&bytes==k.bytes;}};
#include "hash.h"
struct hash {size_t operator()(const key&k)const{return mana_engine41_cache_hash::value((uintptr_t)k.source,k.offset,k.bytes);}};
#include "host_cache.inc"
#include "ram_target.h"
static void require(bool v,const char*m){if(!v)throw std::runtime_error(m);}
int main(){try{
 require(mana_engine41_ram_target::admission(100,90,10,64,8,96,30,8)==48,"working set admission");
 require(mana_engine41_ram_target::admission(100,40,12,64,8,96,30,8)==28,"physical admission");
 require(mana_engine41_ram_target::admission(100,90,10,64,8,40,30,8)==2,"commit admission");
 require(mana_engine41_ram_target::admission(100,0,12,64,90,40,30,8)==0,"admission underflow");
 require(mana_engine41_ram_target::admission(100,SIZE_MAX,12,0,8,0,30,8)==100,"unbounded quota admission");
 auto f=std::make_shared<file>();
 cache observed;observed.capacity=4096;std::unordered_set<uint64_t> present;
 observed.acquire(f,0,4096);observed.set_residency_observer([&](const key&k,bool on){if(on)present.insert(k.offset);else present.erase(k.offset);});
 require(present.count(0)==1,"observer initial snapshot");observed.acquire(f,4096,4096);
 require(present.size()==1&&present.count(4096),"observer eviction/admission");observed.resize(0);require(present.empty(),"observer pressure clear");
 observed.set_residency_observer({});observed.resize(4096);observed.acquire(f,8192,4096);require(present.empty(),"observer detach");
 cache c;c.capacity=8192;c.retained=true;c.phase_policy=true;
 auto lease=c.acquire(f,0,4096);c.acquire(f,4096,4096);c.phase(true);
 for(int i=0;i<64;++i)c.acquire(f,4096,4096);
 c.acquire(f,8192,4096);require(lease->data[0]==0,"leased data corrupted");
 auto reads=f->reads.load();c.phase(false);c.resize(0);
 require(c.acquire(f,0,4096).get()==lease.get()&&f->reads==reads,"phase/trim lost live lease");
 lease.reset();c.resize(32768);std::mt19937 rng(41);
 for(int i=0;i<12000;++i){if(i%300==0)c.phase(false);if(i%300==150)c.phase(true);
  if(i%751==0)c.resize(0);else if(i%751==1)c.resize(32768);
  size_t offset=(rng()%256)*12288,size=(1+rng()%3)*4096;auto b=c.acquire(f,offset,size);
  for(size_t j:{size_t(0),size/2,size-1})require(b->data[j]==(offset/4096+j)%251,"cache returned stale bytes");
  size_t total=0;require(c.samples.size()==c.entries.size()&&c.order.size()==c.entries.size(),"index cardinality");
  for(const auto&e:c.entries){total+=e.second.value->size;require(c.samples.at(e.second.sample)==e.first,"sample index");}
  require(total==c.used&&total<=c.capacity,"resident budget");
 }


 // A GPU duplicate may be less valuable than a host-only payload, but marking
 // it must not invalidate leases or bypass the protected-set capacity rule.
 cache dup;dup.capacity=8192;dup.phase_policy=true;dup.retained=true;dup.gpu_duplicate_priority=true;dup.phase(true);
 dup.acquire(f,0,4096);for(int i=0;i<20;++i)dup.acquire(f,0,4096);dup.acquire(f,4096,4096);
 dup.note_gpu_hits({key{f.get(),0,4096}});dup.acquire(f,8192,4096);
 require(!dup.entries.count({f.get(),0,4096})&&dup.entries.count({f.get(),4096,4096}),"GPU duplicate priority ineffective");
 require(dup.gpu_duplicate_marks==1&&dup.gpu_duplicate_evictions==1,"duplicate counters");
 auto held=dup.acquire(f,8192,4096);dup.note_gpu_hits({key{f.get(),8192,4096}});dup.acquire(f,12288,4096);
 require(held->data[0]==2&&dup.entries.count({f.get(),8192,4096}),"duplicate priority invalidated lease");
 dup.acquire_ready({f.get(),8192,4096});require(!dup.entries.at({f.get(),8192,4096}).gpu_backed,"host demand did not reset GPU hint");
 held.reset();dup.protect({f.get(),8192,4096});dup.note_gpu_hits({key{f.get(),8192,4096}});dup.acquire(f,16384,4096);
 require(dup.entries.count({f.get(),8192,4096}),"duplicate priority evicted protected payload");
 cache metrics;metrics.capacity=4096;metrics.phase_policy=true;metrics.phase(true);
 metrics.acquire(f,0,4096);metrics.note_gpu_hits({key{f.get(),0,4096}});metrics.acquire(f,4096,4096);metrics.acquire(f,0,4096);
 require(metrics.observed_first_read_bytes==8192&&metrics.observed_reread_bytes==4096&&metrics.decode_gpu_victim_reread_bytes==4096,"reread accounting incorrect");
 // Decode-only evidence survives payload eviction and ignores prefill scans.
 cache history;history.capacity=8192;history.phase_policy=true;history.retained=true;history.demand_history=true;
 history.acquire(f,0,4096);history.acquire(f,4096,4096);history.phase(true);
 for(int i=0;i<8;++i)history.acquire_ready({f.get(),0,4096},2,true);
 history.phase(false);for(int i=0;i<100;++i)history.acquire(f,4096,4096);
 history.phase(true);require(history.entries.at({f.get(),0,4096}).uses==4,"demand credit lost at phase boundary");
 require(history.entries.at({f.get(),4096,4096}).uses==0,"prefill polluted demand history");
 history.resize(0);history.resize(8192);history.acquire(f,0,4096);
 require(history.entries.at({f.get(),0,4096}).uses==4,"evicted demand evidence lost on reload");
 // Reuse indexes must remain valid across protection, pressure and size changes.
 c.set_size_reuse(true);c.phase_policy=true;c.retained=true;
 for(int i=0;i<8000;++i){
  if(i%157==0){c.clear_protection();if(!c.entries.empty())c.protect(c.entries.begin()->first);}
  if(i%157==19)c.clear_protection();
  size_t offset=(rng()%256)*12288,size=(1+rng()%3)*4096;auto b=c.acquire(f,offset,size);
  require(b->data[size-1]==(offset/4096+size-1)%251,"size reuse returned stale bytes");
  size_t indexed=0;for(const auto&group:c.reclaim_classes)for(size_t j=0;j<group.second.size();++j){
   const auto&k=group.second[j];const auto&e=c.entries.at(k);++indexed;
   require(k.bytes==group.first&&e.class_slot==j&&!c.protected_keys.count(k),"invalid size index");}
  require(indexed+c.protected_keys.size()==c.entries.size(),"size index cardinality");
 }
 c.clear_protection();c.set_size_reuse(false);require(c.reclaim_classes.empty(),"size index not disabled");
 cache concurrent;concurrent.capacity=8192;concurrent.phase_policy=true;concurrent.retained=true;
 auto slow=std::make_shared<file>();slow->slow=true;std::vector<std::future<std::shared_ptr<block>>> futures;
 for(int i=0;i<8;++i)futures.emplace_back(std::async(std::launch::async,[&]{return concurrent.acquire(slow,0,4096);}));
 std::shared_ptr<block> first;for(auto&future:futures){auto b=future.get();if(!first)first=b;require(first==b,"duplicate pending read");}
 require(slow->reads==1,"pending read not coalesced");
 concurrent.resize(0);concurrent.resize(8192);slow->fail=true;bool failed=false;
 try{concurrent.acquire(slow,4096,4096);}catch(const std::runtime_error&){failed=true;}
 require(failed&&concurrent.reserved==0&&concurrent.pending.empty()&&concurrent.samples.empty(),"failed read leaked reservation or index");
 slow->fail=false;auto retry=concurrent.acquire(slow,4096,4096);require(retry->data[0]==1,"failed key could not be retried");
 std::printf("12000 phase/eviction/pressure and 8000 size-class cases, lease survival 8-way pending-read coalescing and failed-read recovery passed\n");return 0;
}catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
