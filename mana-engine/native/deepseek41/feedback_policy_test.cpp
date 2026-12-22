#include "batch_dispatch.h"
#include <algorithm>
#include <map>
#include <vector>
#include <cmath>
#include <cstdio>
#include <stdexcept>
int main(){try{
    size_t cases=0;
    for(int tokens:{1,2,3,6})for(int repeat=0;repeat<40;++repeat)
    for(double cpu:{100000.,500000.,2000000.})for(double transfer:{200000.,700000.})for(bool measured:{false,true})for(bool prepared:{false,true}){
        float ratios[512]{};if(prepared)for(int e=0;e<19;++e)ratios[e]=e%3==0?.56f:e%3==1?.74f:0.f;
        int ids[36],map[64],mask[36];std::fill(map,map+64,-1);map[3]=0;map[7]=1;
        int count=tokens*6;for(int i=0;i<count;++i)ids[i]=(i*(1+repeat%5)+repeat)%19;
        std::map<int,int> freq;for(int i=0;i<count;++i)if(map[ids[i]]<0)++freq[ids[i]];
        mana_engine41_device_selection selection{};double arithmetic=measured?200000.:350000.,handoff=measured?150000.:80000.,lag=measured?120000.:0;
        int quota=mana_engine41_select_batch_cpu(ids,count,map,2,true,cpu,transfer,&selection,mask,arithmetic,handoff,lag,measured,prepared?ratios:nullptr);
        std::vector<double> frequency;for(auto&f:freq)frequency.push_back(f.second*(ratios[f.first]>0?double(ratios[f.first]):1.));std::sort(frequency.begin(),frequency.end());
        int unique=int(freq.size()),limit=std::min(unique,2*tokens);double work_count=0,best=unique*transfer+arithmetic+(measured?handoff:0);
        for(int k=1;k<=limit;++k){work_count+=frequency[k-1];best=std::min(best,std::max(lag+work_count*cpu,(unique-k)*transfer+arithmetic)+handoff);}
        int occurrences=0;double work=0;std::map<int,int> assigned;
        for(int i=0;i<count;++i){if(map[ids[i]]>=0&&mask[i])throw std::runtime_error("GPU hit moved to CPU");
            if(assigned.count(ids[i])&&assigned[ids[i]]!=mask[i])throw std::runtime_error("expert occurrences split");assigned[ids[i]]=mask[i];occurrences+=mask[i];work+=mask[i]*(ratios[ids[i]]>0?double(ratios[ids[i]]):1.);}
        if(occurrences!=selection.count||quota>limit||selection.gpu_misses!=unique-quota)throw std::runtime_error("selection accounting");
        double actual=quota?std::max(lag+work*cpu,(unique-quota)*transfer+arithmetic)+handoff:unique*transfer+arithmetic+(measured?handoff:0);
        if(actual>best/.98+1)throw std::runtime_error("selected quota exceeds hysteresis tolerance from independent optimum");
        unsigned ready[64];for(int e=0;e<64;++e)ready[e]=(e+repeat)%3==0?7:((e+repeat)%3==1?3:0);
        int fixed[36],fixed_ready[36];mana_engine41_device_selection a{},b{};
        mana_engine41_select_batch_cpu(ids,count,map,2,false,cpu,transfer,&a,fixed);
        mana_engine41_select_batch_cpu(ids,count,map,2,false,cpu,transfer,&b,fixed_ready,arithmetic,handoff,lag,measured,prepared?ratios:nullptr,ready);
        for(int i=0;i<count;++i)if(fixed[i]!=fixed_ready[i])throw std::runtime_error("fixed placement changed");
        int only[36];mana_engine41_device_selection ro{};
        int qo=mana_engine41_select_batch_cpu(ids,count,map,2,true,cpu,transfer,&ro,only,arithmetic,handoff,lag,measured,prepared?ratios:nullptr,ready);
        double wo=0;std::vector<double> eligible;
        for(auto&f:freq)if(ready[f.first]==7)eligible.push_back(f.second*(ratios[f.first]>0?double(ratios[f.first]):1.));
        std::sort(eligible.begin(),eligible.end());double opt=unique*transfer+arithmetic+(measured?handoff:0),sum=0;
        for(int k=1;k<=std::min(int(eligible.size()),2*tokens);++k){sum+=eligible[k-1];opt=std::min(opt,std::max(lag+sum*cpu,(unique-k)*transfer+arithmetic)+handoff);}
        for(int i=0;i<count;++i){if(only[i]&&(ready[ids[i]]!=7||map[ids[i]]>=0))throw std::runtime_error("ready-only selected absent or GPU-resident expert");wo+=only[i]*(ratios[ids[i]]>0?double(ratios[ids[i]]):1.);}
        double co=qo?std::max(lag+wo*cpu,(unique-qo)*transfer+arithmetic)+handoff:unique*transfer+arithmetic+(measured?handoff:0);
        if(co>opt/.98+1||ro.gpu_misses!=unique-qo)throw std::runtime_error("ready-only optimum/accounting differs");
        ++cases;
    }
    printf("%zu independent quota checks passed, including lag, common handoff, hits and repeated experts\n",cases);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
