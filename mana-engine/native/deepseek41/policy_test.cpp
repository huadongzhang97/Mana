#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#define GGML_ASSERT(x) do {if(!(x)) std::abort();} while(0)
#include "gpu_policy.inc"
#include "hash.h"
#include "dispatch.h"
#include "prefill_window.h"
static void require(bool v){if(!v)std::abort();}

static void check_prefill_window() {
 struct Loan {
    bool enabled=true,streaming=false,suspended=false,hot=false,distributed=false;
    size_t chunks=4,width=4096,tokens=16047,leased_bytes=4096;
    std::vector<std::pair<int,Loan *>> lanes;
 } pool;
 for(int flags=0;flags<64;++flags)
 for(size_t n:{3,4,5})
 for(size_t tokens:{12287,12288,15155,15156,16047})
 for(size_t protected_bytes:{4095,4096,4097,8192,8193})
 for(double fraction:{0.15,0.88,1.0}){
    pool.enabled=flags&1;pool.streaming=flags&2;pool.suspended=flags&4;
    pool.hot=flags&8;pool.leased_bytes=flags&16?4096:0;
    pool.chunks=n;pool.tokens=tokens;
    const auto w=mana_engine_prefill::next_window(pool,8192,protected_bytes,4096,fraction,flags&32);
    const size_t space=protected_bytes>=8192?0:8192-protected_bytes;
    const bool full=flags==49 && n==4 && tokens>=15156 && space>=4096;
    require(w.fraction==(full?1.:fraction));
    require(w.cap==std::min(space,size_t(w.fraction*4096)));
 }
 Loan root,first,last;
 root.distributed=true;root.leased_bytes=0;
 auto cap=[&](){return mana_engine_prefill::next_window(root,8192,4096,4096,0.5,true).cap;};
 require(cap()==2048);
 root.lanes={{0,&first},{1,&last}};
 require(cap()==4096);
 last.hot=true;require(cap()==2048);
 last.hot=false;first.enabled=false;require(cap()==2048);
 first.enabled=true;root.width=1024;require(cap()==2048);
 root.width=4096;root.tokens=16047;
 // A protected union in the next step can consume the space again.
 require(mana_engine_prefill::next_window(root,8192,5000,4096,0.5,true).cap==2048);
 require(mana_engine_prefill::next_window(root,8192,4096,0,0.5,true).cap==0);
 std::cout<<"Prefill window capacity and loan checks passed\n";
}
int main(){
 check_prefill_window();
 require(mana_engine41_dispatch::quota(0,2,1200000,7*1024*1024,12)==0);
 require(mana_engine41_dispatch::quota(3,2,1200000,7*1024*1024,0)==0);
 require(mana_engine41_dispatch::quota(3,2,10000000,7*1024*1024,12)==0);
 require(mana_engine41_dispatch::quota(3,2,1000000,7*1024*1024,12)==1);
 require(mana_engine41_dispatch::quota(6,2,1000000,7*1024*1024,12)==2);
 for(int m=0;m<=6;++m)for(int n=0;n<=6;++n){int q=mana_engine41_dispatch::quota(m,n,1200000,9*1024*1024,12);require(q>=0&&q<=std::min(m,n));}

 // Regression: aligned offsets previously collapsed into just a few buckets.
 std::vector<size_t> buckets(65536,0);
 for(size_t i=0;i<46080;++i)++buckets[mana_engine41_cache_hash::value(0x12340000+(i/9216)*128,i*2502656ull,2502656)&65535];
 size_t occupied=std::count_if(buckets.begin(),buckets.end(),[](size_t n){return n>0;});
 require(occupied>30000&&*std::max_element(buckets.begin(),buckets.end())<16);
 std::cout<<"Aligned cache-key distribution passed: "<<occupied<<" / 65536 buckets\n";

 for(bool retained:{false,true}){
    moe_cache_lru cache;cache.init(4,16,8);cache.retained=retained;
    std::vector<std::vector<int32_t>> maps(4,std::vector<int32_t>(16,-1));
    for(int l=0;l<4;++l)cache.slot_map[l]=maps[l].data();
    std::vector<moe_cache_lru::fill> fills;size_t hits=0;
    // A prefill-seeded row must have exactly one owner after replacement.
    cache.publish_seed(2,7,0);
    cache.publish_seed(2,7,2);
    require(cache.key_of[0]==-1 && maps[2][7]==2);
    cache.publish_seed(1,8,2);
    require(maps[2][7]==-1 && maps[1][8]==2);
    cache.erase_seed_range(0,8);
    require(maps[1][8]==-1);
    for(int i=0;i<8;++i)cache.publish_seed(i%4,i,i);
    for(int round=0;round<500;++round){int l=round%4;std::vector<int32_t> ids={round%16,(round+1)%16,(round+3)%16,round%16};
        require(cache.plan(l,ids.data(),ids.size(),fills,hits));
        for(int e:ids)require(maps[l][e]>=0&&cache.key_of[maps[l][e]]==l*16+e);
        for(int layer=0;layer<4;++layer)for(int e=0;e<16;++e)if(maps[layer][e]>=0)require(cache.key_of[maps[layer][e]]==layer*16+e);
        int visited=0,previous=-1;
        for(int s=cache.head;s>=0;s=cache.next[s]){require(cache.prev[s]==previous);previous=s;require(++visited<=8);}
        require(visited==8&&previous==cache.tail);
    }
    std::vector<int32_t> too_many={0,1,2,3,4,5,6,7,8};require(!cache.plan(0,too_many.data(),too_many.size(),fills,hits));
 }
 std::cout<<"GPU retained/LRU slot-map stress passed (1000 batches)\n";
}
