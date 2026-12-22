// Independent research build. No CPU route readback in the expert path.
#include "quant.cu"
#include <limits.h>

struct DevicePlan {int key[8],slot[8],rank[8],missing[8],error;};
API int ds_host_alias(void* pointer,void** alias){return (int)cudaHostGetDevicePointer(alias,pointer,0);}

__global__ void plan_cache(const int64_t* routes,int layer,int per_layer,int count,const uint64_t* sources,
        int* lookup,int* owner,int64_t* age,int capacity,int total,DevicePlan* plan,
        int64_t* stats,int64_t* trace,int trace_capacity){
    __shared__ int64_t minima[256];__shared__ int victims[256];
    if(threadIdx.x==0){
        plan->error=(int)stats[3];
        for(int i=0;i<count;i++){
            int64_t expert=routes[i],key=int64_t(layer)*per_layer+expert;
            if(expert<0||expert>=per_layer||key<0||key>=total||!sources[key]){plan->error=1;break;}
            plan->key[i]=(int)key;plan->rank[i]=i;
            for(int j=0;j<i;j++)if(plan->key[j]==key)plan->error=2;
        }
        if(plan->error)stats[3]=plan->error;
        if(!plan->error){for(int i=1;i<count;i++)for(int j=i;j>0&&plan->key[j]<plan->key[j-1];j--){
            int key=plan->key[j];plan->key[j]=plan->key[j-1];plan->key[j-1]=key;
            int rank=plan->rank[j];plan->rank[j]=plan->rank[j-1];plan->rank[j-1]=rank;
        }
        for(int i=0;i<count;i++){plan->slot[i]=lookup[plan->key[i]];plan->missing[i]=plan->slot[i]<0;}}
    }
    __syncthreads();if(plan->error)return;
    // Every already-resident member of this whole request is protected before
    // choosing victims. No host lease is needed: all consumers share this stream.
    for(int i=0;i<count;i++){
        if(plan->missing[i]){
            int64_t best=LLONG_MAX;int slot=INT_MAX;
            for(int s=threadIdx.x;s<capacity;s+=blockDim.x){
                bool protected_slot=false;for(int j=0;j<count;j++)protected_slot|=plan->slot[j]==s;
                if(!protected_slot&&(age[s]<best||(age[s]==best&&s<slot))){best=age[s];slot=s;}
            }
            minima[threadIdx.x]=best;victims[threadIdx.x]=slot;__syncthreads();
            for(int d=128;d;d>>=1){
                if(threadIdx.x<d){int a=threadIdx.x,b=a+d;
                    if(minima[b]<minima[a]||(minima[b]==minima[a]&&victims[b]<victims[a])){minima[a]=minima[b];victims[a]=victims[b];}}
                __syncthreads();
            }
            if(threadIdx.x==0){
                int s=victims[0];
                if(s==INT_MAX){plan->error=3;stats[3]=3;}
                else {if(owner[s]>=0)lookup[owner[s]]=-1;owner[s]=plan->key[i];lookup[plan->key[i]]=s;plan->slot[i]=s;}
            }
            __syncthreads();if(plan->error)return;
        }
    }
    if(threadIdx.x==0){
        for(int i=0;i<count;i++){
            age[plan->slot[i]]=stats[0]*count+i+1;
            stats[plan->missing[i]?2:1]++;
            if(stats[0]<trace_capacity)trace[stats[0]*count+i]=routes[i];
        }
        stats[0]++;
    }
}

__global__ void copy_plan(const uint64_t* sources,const DevicePlan* plan,uint8_t* arena,int64_t stride){
    int e=blockIdx.y;if(plan->error||!plan->missing[e])return;
    auto src=(const uint4*)sources[plan->key[e]];auto dst=(uint4*)(arena+int64_t(plan->slot[e])*stride);
    for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<stride/16;i+=int64_t(gridDim.x)*blockDim.x)dst[i]=src[i];
}
__global__ void device_gemv(const uint8_t* arena,const DevicePlan* plan,int64_t stride,
        const __nv_bfloat16* x,__nv_bfloat16* y,int n,int k,int64_t wo,int64_t so,bool broadcast){
    if(plan->error)return;
    int e=blockIdx.y,r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;if(r>=n)return;
    auto base=arena+int64_t(plan->slot[e])*stride;auto w=base+wo;auto s=base+so;
    if(!broadcast)x+=int64_t(e)*k;
    float v[4]={0,0,0,0};
    for(int c=lane;c<k;c+=128){
        #pragma unroll
        for(int i=0;i<4;i++)v[i]=fmaf(decode<4>(w,s,r,c+32*i,k),__bfloat162float(x[c+32*i]),v[i]);
    }
    #pragma unroll
    for(int i=0;i<4;i++)for(int d=16;d;d>>=1)v[i]+=__shfl_down_sync(0xffffffff,v[i],d);
    if(lane==0)y[int64_t(e)*n+r]=__float2bfloat16_rn((v[0]+v[2])+(v[1]+v[3]));
}
__global__ void device_mid(const __nv_bfloat16* gate,const __nv_bfloat16* up,const float* weights,
        __nv_bfloat16* mid,int f,int count,float limit,const DevicePlan* plan){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=f*count||plan->error)return;
    float g=__bfloat162float(gate[i]),u=__bfloat162float(up[i]);
    if(limit>0){if(g>limit)g=limit;if(u>limit)u=limit;if(u<-limit)u=-limit;}
    mid[i]=__float2bfloat16_rn(((g/(1.f+expf(-g)))*u)*weights[plan->rank[i/f]]);
}
API int ds_device_experts(const void* sources,void* lookup,void* owner,void* ages,int capacity,int total,
        void* plan,void* stats,void* trace,int trace_capacity,const void* routes,int layer,int per_layer,
        void* arena,int64_t stride,const void* input,const void* weights,void* scratch,void* parts,void* output,
        int h,int f,int count,float limit,const int64_t* offsets,int blocks,void* stream){
    if(h<128||f<128||h%128||f%128||count<1||count>8||capacity<count||stride<16||stride%16||blocks<1||blocks>256||layer<0||per_layer<count||total<per_layer||int64_t(layer)*per_layer>=total||trace_capacity<0)return -1;
    auto st=(cudaStream_t)stream;auto p=(DevicePlan*)plan;
    plan_cache<<<1,256,0,st>>>((const int64_t*)routes,layer,per_layer,count,(const uint64_t*)sources,
        (int*)lookup,(int*)owner,(int64_t*)ages,capacity,total,p,(int64_t*)stats,(int64_t*)trace,trace_capacity);
    copy_plan<<<dim3(blocks,count),256,0,st>>>((const uint64_t*)sources,p,(uint8_t*)arena,stride);
    auto q=(__nv_bfloat16*)scratch;auto gate=q+h;auto up=gate+count*f;auto mid=up+count*f;auto mq=mid+count*f;
    qat<128,8><<<h/128,128,0,st>>>((const __nv_bfloat16*)input,q);
    device_gemv<<<dim3((f+3)/4,count),128,0,st>>>((const uint8_t*)arena,p,stride,q,gate,f,h,offsets[0],offsets[1],true);
    device_gemv<<<dim3((f+3)/4,count),128,0,st>>>((const uint8_t*)arena,p,stride,q,up,f,h,offsets[2],offsets[3],true);
    device_mid<<<(count*f+255)/256,256,0,st>>>(gate,up,(const float*)weights,mid,f,count,limit,p);
    qat<128,8><<<count*f/128,128,0,st>>>(mid,mq);
    device_gemv<<<dim3((h+3)/4,count),128,0,st>>>((const uint8_t*)arena,p,stride,mq,(__nv_bfloat16*)parts,h,f,offsets[4],offsets[5],false);
    expert_sum<<<(h+255)/256,256,0,st>>>((const __nv_bfloat16*)parts,(float*)output,h,count);
    return (int)cudaGetLastError();
}
