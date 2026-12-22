// Included by both batch dispatchers after their host/device annotations.
MANA_ENGINE41_HD inline unsigned mana_engine41_storage_presence(const unsigned*p){
#ifdef __CUDA_ARCH__
    unsigned value;asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");return value;
#else
    return *p;
#endif
}
MANA_ENGINE41_HD inline int mana_engine41_storage_quota(int*experts,int*frequency,int*last,int unique,int limit,int previous,
 double cpu_ns,double transfer,double arithmetic,double handoff,double cpu_lag,bool measured,const float*ratios,mana_engine41_device_selection*choice){
    if(!choice->storage_presence||choice->storage_step_ns<=0||cpu_ns<=0||transfer<=0)return previous;
    bool resident[MANA_ENGINE41_BATCH_POSITIONS];int cold=0;
    for(int i=0;i<unique;++i){resident[i]=mana_engine41_storage_presence(choice->storage_presence+experts[i])==7;cold+=!resident[i];}
    if(!cold)return previous;
    // Stable partition: resident CPU work can overlap SSD supply of the GPU
    // branch. Within each class retain the executor's existing work ordering.
    for(int i=1;i<unique;++i)if(resident[i]){
        int e=experts[i],f=frequency[i],l=last[i],j=i;
        while(j>0&&!resident[j-1]){experts[j]=experts[j-1];frequency[j]=frequency[j-1];last[j]=last[j-1];resident[j]=false;--j;}
        experts[j]=e;frequency[j]=f;last[j]=l;resident[j]=true;
    }
    double supply=cold*choice->storage_step_ns;if(supply<choice->storage_floor_ns)supply=choice->storage_floor_ns;
    // The executor's measured branch timelines already include common supply
    // and CPU readiness. SSD predictions are lower bounds on those timelines,
    // not additional serial stages. Adding them again overestimates the GPU
    // branch and ignoring CPU lag overassigns work to the CPU.
    double baseline=unique*transfer+arithmetic;
    double best=(supply>baseline?supply:baseline)+(measured?handoff:0),work=0;int quota=0,cpu_cold=0;
    for(int k=1;k<=limit;++k){int e=experts[k-1];cpu_cold+=!resident[k-1];
        work+=frequency[k-1]*(ratios&&e<512&&ratios[e]>0?double(ratios[e]):1.0)*cpu_ns;
        double arrival=cpu_cold*choice->storage_step_ns;if(cpu_cold&&arrival<choice->storage_floor_ns)arrival=choice->storage_floor_ns;
        double cpu=(arrival>cpu_lag?arrival:cpu_lag)+work;
        double gpu=(unique-k)*transfer+arithmetic;if(gpu<supply)gpu=supply;
        double cost=(cpu>gpu?cpu:gpu)+handoff;
        if(cost<best*.98){best=cost;quota=k;}
    }
    ++choice->storage_evaluations;if(quota!=previous)++choice->storage_changed;
    return quota;
}
