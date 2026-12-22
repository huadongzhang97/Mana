#pragma once
#include "hybrid.h"

// A GPU slot belongs to an expert, so sending an expert to CPU must cover every
// occurrence in this verification batch. Selection is grouped by expert; output
// positions retain the original token/rank index, independent of that grouping.
#ifdef __CUDACC__
#define MANA_ENGINE41_HD __host__ __device__
#else
#define MANA_ENGINE41_HD
#endif
#include "storage_dispatch.h"
MANA_ENGINE41_HD inline int mana_engine41_select_batch_cpu(
    const int*ids,int count,const int*map,int maximum,bool automatic,
    double cpu_ns,double transfer,mana_engine41_device_selection*choice,int*mask,
    double arithmetic=350000.0,double handoff=80000.0,double cpu_lag=0.0,bool measured=false,const float*ratios=nullptr,const unsigned*ready=nullptr){
    int experts[MANA_ENGINE41_BATCH_POSITIONS],frequency[MANA_ENGINE41_BATCH_POSITIONS],last[MANA_ENGINE41_BATCH_POSITIONS];
    auto weight=[&](int e,int f){return f*(ratios&&e<512&&ratios[e]>0?double(ratios[e]):1.0);};
    // With a residency hint, CPU candidates must have all three projections
    // in managed RAM. Optimize compute cost inside that pool; GPU misses still
    // include every absent expert. Fixed placement ignores this optional hint.
    // A hint never replaces a lease: stale residency uses normal fault handling.
    auto before=[&](int a,int af,int al,int b,int bf,int bl){
        if(ready&&(ready[a]==7)!=(ready[b]==7))return ready[a]==7;
        double aw=weight(a,af),bw=weight(b,bf);
        if(aw!=bw)return aw<bw;
        return al>bl;
    };
    int unique=0;
    for(int i=0;i<count;++i){
        mask[i]=0;if(map[ids[i]]>=0)continue;
        int j=0;while(j<unique&&experts[j]!=ids[i])++j;
        if(j==unique){experts[j]=ids[i];frequency[j]=0;last[j]=i;++unique;}
        ++frequency[j];last[j]=i;
    }
    if(automatic)for(int i=1;i<unique;++i){
        int e=experts[i],f=frequency[i],l=last[i],j=i;
        while(j>0&&before(e,f,l,experts[j-1],frequency[j-1],last[j-1])){
            experts[j]=experts[j-1];frequency[j]=frequency[j-1];last[j]=last[j-1];--j;
        }
        experts[j]=e;frequency[j]=f;last[j]=l;
    }
    int limit=maximum*(count/MANA_ENGINE41_ROUTED_EXPERTS);
    if(limit>unique)limit=unique;
    if(automatic&&ready){int available=0;for(int i=0;i<unique;++i)available+=ready[experts[i]]==7;if(limit>available)limit=available;}
    int quota=limit;
    if(automatic){
        quota=0;double best=unique*transfer+arithmetic+(measured?handoff:0),work=cpu_lag;
        if(cpu_ns>0&&transfer>0)for(int k=1;k<=limit;++k){
            work+=weight(experts[k-1],frequency[k-1])*cpu_ns;
            double gpu=(unique-k)*transfer+arithmetic;
            double cost=(work>gpu?work:gpu)+handoff;
            if(cost<best*0.98){best=cost;quota=k;}
        }
    }
    if(automatic&&choice->storage_presence&&choice->storage_step_ns>0){
        int storage_limit=maximum*(count/MANA_ENGINE41_ROUTED_EXPERTS);if(storage_limit>unique)storage_limit=unique;
        quota=mana_engine41_storage_quota(experts,frequency,last,unique,storage_limit,quota,cpu_ns,transfer,arithmetic,handoff,cpu_lag,measured,ratios,choice);
    }
    choice->gpu_misses=unique-quota;choice->count=0;choice->tokens=count/MANA_ENGINE41_ROUTED_EXPERTS;
    for(int k=0;k<quota;++k)for(int i=0;i<count;++i)if(ids[i]==experts[k]){
        int p=choice->count++;choice->ids[p]=ids[i];choice->positions[p]=i;mask[i]=1;
    }
    return quota;
}
#undef MANA_ENGINE41_HD
