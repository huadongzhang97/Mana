#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

// Source entries: GPU-resident descriptor[10], mapped-host descriptor[10].
__global__ void select_routes(const int64_t* table,const int64_t* ids,int64_t* gate,
        int64_t* down,int64_t* bases,int* order,int* cpu_rows,int64_t* sources,uint8_t* staging,
        int64_t stride,int topk,int experts,int family,int quota){
    if(threadIdx.x)return;
    for(int i=0;i<topk;i++)order[i]=i;
    if(family)for(int i=1;i<topk;i++)for(int j=i;j>0&&ids[order[j]]<ids[order[j-1]];j--){
        int tmp=order[j];order[j]=order[j-1];order[j-1]=tmp;
    }
    int count=0;
    for(int i=0;i<topk;i++){
        int e=int(ids[order[i]]);const int64_t* p=(e>=0&&e<experts)?table+int64_t(e)*20:nullptr;
        bool cpu=p&&!p[0]&&count<quota;
        cpu_rows[i]=cpu?count++:-1;
        bool upload=p&&!p[0]&&!cpu;
        if(p&&!p[0])p+=10;
        if(cpu)p=nullptr;
        sources[i]=upload&&p?p[9]:0;
        int64_t delta=sources[i]?reinterpret_cast<int64_t>(staging+i*stride)-p[9]:0;
        bases[i]=p&&p[0]?p[0]+delta:0;
        for(int j=0;j<6;j++)gate[i*6+j]=p&&p[j]?p[j]+delta:0;
        for(int j=0;j<3;j++)down[i*3+j]=p&&p[6+j]?p[6+j]+delta:0;
    }
}
__global__ void copy_routes(const int64_t* sources,uint8_t* staging,int64_t stride,int64_t bytes){
    auto source=reinterpret_cast<const uint8_t*>(sources[blockIdx.y]);if(!source)return;
    auto target=staging+int64_t(blockIdx.y)*stride;
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x,step=int64_t(gridDim.x)*blockDim.x;
    if((reinterpret_cast<uintptr_t>(source)|reinterpret_cast<uintptr_t>(target))&15){
        for(;i<bytes;i+=step)target[i]=source[i];return;
    }
    for(int64_t k=i;k<bytes/16;k+=step)reinterpret_cast<uint4*>(target)[k]=reinterpret_cast<const uint4*>(source)[k];
    for(int64_t k=bytes/16*16+i;k<bytes;k+=step)target[k]=source[k];
}
template<class V> __global__ void join_rows(V* gpu,const volatile V* host,const int* cpu_rows,
        int topk,int hidden){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=topk*hidden)return;
    __threadfence_system();
    int row=i/hidden,cpu=cpu_rows[row];
    if(cpu>=0)gpu[i]=host[cpu*hidden+i%hidden];
}
template<bool ROUND> __global__ void sum_rows(const __nv_bfloat16* values,const float* weights,
        const int* order,__nv_bfloat16* output,int topk,int hidden){
    int col=blockIdx.x*blockDim.x+threadIdx.x;if(col>=hidden)return;
    float sum=0;
    for(int i=0;i<topk;i++){
        float v=__fmul_rn(__bfloat162float(values[i*hidden+col]),weights[order[i]]);
        if(ROUND)v=__bfloat162float(__float2bfloat16_rn(v));
        sum=__fadd_rn(sum,v);
        if(ROUND)sum=__bfloat162float(__float2bfloat16_rn(sum));
    }
    output[col]=__float2bfloat16_rn(sum);
}
API int tm_decode_select(const void* table,const void* ids,void* gate,void* down,void* bases,
        void* order,void* cpu,void* sources,void* staging,int64_t stride,int64_t bytes,
        int topk,int experts,int family,int quota,void* stream){
    select_routes<<<1,32,0,(cudaStream_t)stream>>>((const int64_t*)table,(const int64_t*)ids,
        (int64_t*)gate,(int64_t*)down,(int64_t*)bases,(int*)order,(int*)cpu,(int64_t*)sources,
        (uint8_t*)staging,stride,topk,experts,family,quota);
    copy_routes<<<dim3(128,topk),256,0,(cudaStream_t)stream>>>((const int64_t*)sources,(uint8_t*)staging,stride,bytes);
    return int(cudaGetLastError());
}
API int tm_decode_select_only(const void* table,const void* ids,void* gate,void* down,void* bases,
        void* order,void* cpu,void* sources,void* staging,int64_t stride,int64_t bytes,
        int topk,int experts,int family,int quota,void* stream){
    select_routes<<<1,32,0,(cudaStream_t)stream>>>((const int64_t*)table,(const int64_t*)ids,
        (int64_t*)gate,(int64_t*)down,(int64_t*)bases,(int*)order,(int*)cpu,(int64_t*)sources,
        (uint8_t*)staging,stride,topk,experts,family,quota);
    return int(cudaGetLastError());
}
API int tm_decode_join(void* gpu,const void* host,const void* cpu,const void* order,
        const void* weights,void* output,int topk,int hidden,int family,void* stream){
    auto st=(cudaStream_t)stream;
    if(family){
        join_rows<<<(topk*hidden+255)/256,256,0,st>>>((uint16_t*)gpu,
            (const volatile uint16_t*)host,(const int*)cpu,topk,hidden);
        if(family==2)sum_rows<true><<<(hidden+255)/256,256,0,st>>>((const __nv_bfloat16*)gpu,
            (const float*)weights,(const int*)order,(__nv_bfloat16*)output,topk,hidden);
        else sum_rows<false><<<(hidden+255)/256,256,0,st>>>((const __nv_bfloat16*)gpu,
            (const float*)weights,(const int*)order,(__nv_bfloat16*)output,topk,hidden);
    }else join_rows<<<(topk*hidden+255)/256,256,0,st>>>((float*)gpu,(const volatile float*)host,(const int*)cpu,topk,hidden);
    return int(cudaGetLastError());
}

#include "decode_attention.cuh"
