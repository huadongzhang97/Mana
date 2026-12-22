// Original encoded DeepSeek FP8 / MXFP4 execution on SM86.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

__device__ float fp4(uint8_t b) {
    unsigned m=b&7;
    unsigned bits=m>=2?0x3f000000u+(m<<22):(m?0x3f000000u:0u);
    return __uint_as_float(bits|((unsigned)(b&8)<<28));
}
__device__ float scale_pow2(float value,uint8_t scale) {
    // Normal powers of two are represented exactly. Retain ldexp for the two
    // endpoints where materializing the multiplier would under/overflow.
    if(scale>0 && scale<255)return value*__uint_as_float((unsigned)scale<<23);
    return ldexpf(value,(int)scale-127);
}
template<int B> __device__ float decode(const uint8_t* w,const uint8_t* s,int r,int c,int k) {
    if constexpr(B==4) {
        uint8_t b=w[(int64_t)r*(k/2)+c/2];
        unsigned code=(b>>((c&1)*4))&15,m=code&7;
        unsigned scale=s[(int64_t)r*(k/32)+c/32];
        if(scale>1&&scale<253){
            unsigned bits=m>=2?((scale+(m>>1)-1)<<23)|((m&1)<<22):(m?(scale-1)<<23:0);
            return __uint_as_float(bits|((code&8)<<28));
        }
        return scale_pow2(fp4(code),(uint8_t)scale);
    } else {
        __nv_fp8_e4m3 b;b.__x=w[(int64_t)r*k+c];
        return scale_pow2((float)b,s[(r/128)*(k/128)+c/128]);
    }
}
template<int B> __global__ void unpack(const uint8_t* w,const uint8_t* s,__nv_bfloat16* y,int n,int k) {
    int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<(int64_t)n*k)y[i]=__float2bfloat16_rn(decode<B>(w,s,(int)(i/k),(int)(i%k),k));
}
template<int B> __global__ void gemv(const uint8_t* w,const uint8_t* s,const __nv_bfloat16* x,
                                   __nv_bfloat16* y,int n,int k) {
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;if(r>=n)return;
    float v[4]={0,0,0,0};
    for(int c=lane;c<k;c+=128){
        #pragma unroll
        for(int i=0;i<4;i++)v[i]=fmaf(decode<B>(w,s,r,c+32*i,k),__bfloat162float(x[c+32*i]),v[i]);
    }
    #pragma unroll
    for(int i=0;i<4;i++)for(int d=16;d;d>>=1)v[i]+=__shfl_down_sync(0xffffffff,v[i],d);
    if(lane==0)y[r]=__float2bfloat16_rn((v[0]+v[2])+(v[1]+v[3]));
}
// FP8 uses the measured faster four-warps-per-row layout.
__global__ void gemv_fp8(const uint8_t* w,const uint8_t* s,const __nv_bfloat16* x,__nv_bfloat16* y,int k){
    int r=blockIdx.x;float v=0;
    for(int c=threadIdx.x;c<k;c+=128)v=fmaf(decode<8>(w,s,r,c,k),__bfloat162float(x[c]),v);
    for(int d=16;d;d>>=1)v+=__shfl_down_sync(0xffffffff,v,d);
    __shared__ float sums[4];if((threadIdx.x&31)==0)sums[threadIdx.x/32]=v;
    __syncthreads();
    if(threadIdx.x<32){
        v=threadIdx.x<4?sums[threadIdx.x]:0;
        for(int d=16;d;d>>=1)v+=__shfl_down_sync(0xffffffff,v,d);
        if(threadIdx.x==0)y[r]=__float2bfloat16_rn(v);
    }
}
__global__ void sinkhorn(const float* x,const float* scale,const float* base,float* pre,float* post,
                         float* comb,int iters,float eps) {
    // A tiny matrix per token: deterministic scalar reduction order, one warp per token.
    if(threadIdx.x)return;
    int row=blockIdx.x;x+=row*24;pre+=row*4;post+=row*4;comb+=row*16;
    float a[16];
    for(int i=0;i<4;i++){
        pre[i]=1/(1+expf(-(x[i]*scale[0]+base[i])))+eps;
        post[i]=2/(1+expf(-(x[4+i]*scale[1]+base[4+i])));
        float mx=-INFINITY,sum=0;
        for(int j=0;j<4;j++){a[i*4+j]=x[8+i*4+j]*scale[2]+base[8+i*4+j];mx=fmaxf(mx,a[i*4+j]);}
        for(int j=0;j<4;j++){a[i*4+j]=expf(a[i*4+j]-mx);sum+=a[i*4+j];}
        for(int j=0;j<4;j++)a[i*4+j]=a[i*4+j]/sum+eps;
    }
    for(int j=0;j<4;j++){float sum=eps;for(int i=0;i<4;i++)sum+=a[i*4+j];for(int i=0;i<4;i++)a[i*4+j]/=sum;}
    for(int iter=1;iter<iters;iter++){
        for(int i=0;i<4;i++){float sum=eps;for(int j=0;j<4;j++)sum+=a[i*4+j];for(int j=0;j<4;j++)a[i*4+j]/=sum;}
        for(int j=0;j<4;j++){float sum=eps;for(int i=0;i<4;i++)sum+=a[i*4+j];for(int i=0;i<4;i++)a[i*4+j]/=sum;}
    }
    for(int i=0;i<16;i++)comb[i]=a[i];
}
API int ds_dequant(const void* w,const void* s,void* y,int n,int k,int bits,void* stream){
    if(n<=0||k<=0||k%128||n%128||(bits!=4&&bits!=8))return -1;
    auto st=(cudaStream_t)stream;int blocks=(int)(((int64_t)n*k+255)/256);
    if(bits==4)unpack<4><<<blocks,256,0,st>>>((const uint8_t*)w,(const uint8_t*)s,(__nv_bfloat16*)y,n,k);
    else unpack<8><<<blocks,256,0,st>>>((const uint8_t*)w,(const uint8_t*)s,(__nv_bfloat16*)y,n,k);
    return (int)cudaGetLastError();
}
API int ds_gemv(const void* w,const void* s,const void* x,void* y,int n,int k,int bits,void* stream){
    if(n<=0||k<=0||k%128||n%128||(bits!=4&&bits!=8))return -1;
    auto st=(cudaStream_t)stream;
    if(bits==4)gemv<4><<<(n+3)/4,128,0,st>>>((const uint8_t*)w,(const uint8_t*)s,(const __nv_bfloat16*)x,(__nv_bfloat16*)y,n,k);
    else gemv_fp8<<<n,128,0,st>>>((const uint8_t*)w,(const uint8_t*)s,(const __nv_bfloat16*)x,(__nv_bfloat16*)y,k);
    return (int)cudaGetLastError();
}

// Slots are copied into kernel parameters on the host: no tiny blocking H2D
// metadata allocation. Each row preserves the scalar GEMV's reduction order.
struct ExpertSlots { int64_t value[8]; };
__global__ void group_gemv(const uint8_t* arena,ExpertSlots slots,int64_t stride,
        const __nv_bfloat16* x,__nv_bfloat16* y,int n,int k,int64_t wo,int64_t so,bool broadcast) {
    int e=blockIdx.y,r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;if(r>=n)return;
    const uint8_t* base=arena+slots.value[e]*stride;
    const uint8_t* w=base+wo;const uint8_t* s=base+so;
    if(!broadcast)x+=(int64_t)e*k;
    float v[4]={0,0,0,0};
    for(int c=lane;c<k;c+=128){
        #pragma unroll
        for(int i=0;i<4;i++)v[i]=fmaf(decode<4>(w,s,r,c+32*i,k),__bfloat162float(x[c+32*i]),v[i]);
    }
    #pragma unroll
    for(int i=0;i<4;i++)for(int d=16;d;d>>=1)v[i]+=__shfl_down_sync(0xffffffff,v[i],d);
    if(lane==0)y[(int64_t)e*n+r]=__float2bfloat16_rn((v[0]+v[2])+(v[1]+v[3]));
}
API int ds_group_gemv(const void* arena,const int64_t* slots,int64_t stride,const void* x,void* y,
        int n,int k,int count,int64_t wo,int64_t so,int broadcast,void* stream) {
    if(n<=0||k<=0||n%128||k%128||count<1||count>8||wo<0||so<0||stride<=0)return -1;
    ExpertSlots ids={};for(int i=0;i<count;i++){if(slots[i]<0)return -1;ids.value[i]=slots[i];}
    group_gemv<<<dim3((n+3)/4,count),128,0,(cudaStream_t)stream>>>((const uint8_t*)arena,ids,stride,
        (const __nv_bfloat16*)x,(__nv_bfloat16*)y,n,k,wo,so,broadcast!=0);
    return (int)cudaGetLastError();
}
__global__ void expert_sum(const __nv_bfloat16* x,float* y,int h,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<h){float v=0;for(int e=0;e<count;e++)v+=__bfloat162float(x[(int64_t)e*h+i]);y[i]=v;}
}
API int ds_expert_sum(const void* x,void* y,int h,int count,void* stream) {
    if(h<=0||count<1||count>8)return -1;
    expert_sum<<<(h+255)/256,256,0,(cudaStream_t)stream>>>((const __nv_bfloat16*)x,(float*)y,h,count);
    return (int)cudaGetLastError();
}

__global__ void hadamard_bf16(const __nv_bfloat16* x,__nv_bfloat16* y,int width,float scale) {
    extern __shared__ float values[];
    int row=blockIdx.x;
    for(int i=threadIdx.x;i<width;i+=blockDim.x)values[i]=__bfloat162float(x[(int64_t)row*width+i]);
    __syncthreads();
    for(int step=1;step<width;step*=2){
        // Width <= 1024 and blockDim 256: each thread owns at most four values.
        float next[4];
        for(int j=0,i=threadIdx.x;i<width;i+=blockDim.x,j++)
            next[j]=(i&step)?values[i^step]-values[i]:values[i]+values[i^step];
        __syncthreads();
        for(int j=0,i=threadIdx.x;i<width;i+=blockDim.x,j++)values[i]=next[j];
        __syncthreads();
    }
    for(int i=threadIdx.x;i<width;i+=blockDim.x)y[(int64_t)row*width+i]=__float2bfloat16_rn(values[i]*scale);
}
API int ds_hadamard(const void* x,void* y,int rows,int width,float scale,void* stream){
    if(rows<1||width<1||width>1024||(width&(width-1)))return -1;
    hadamard_bf16<<<rows,256,width*sizeof(float),(cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x,(__nv_bfloat16*)y,width,scale);
    return (int)cudaGetLastError();
}

__global__ void rms_apply_bf16(const float* x,const float* variance,const float* weight,
                              __nv_bfloat16* out,int count,int width,float eps){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)out[i]=__float2bfloat16_rn(weight[i%width]*(x[i]*rsqrtf(variance[i/width]+eps)));
}
API int ds_rms_apply(const void* x,const void* variance,const void* weight,void* out,int count,int width,float eps,void* stream){
    if(count<1||width<1||count%width)return -1;
    rms_apply_bf16<<<(count+255)/256,256,0,(cudaStream_t)stream>>>((const float*)x,
        (const float*)variance,(const float*)weight,(__nv_bfloat16*)out,count,width,eps);
    return (int)cudaGetLastError();
}
API int ds_sinkhorn(const void* x,const void* scale,const void* base,void* pre,void* post,void* comb,
                    int rows,int iters,float eps,void* stream){
    sinkhorn<<<rows,32,0,(cudaStream_t)stream>>>((const float*)x,(const float*)scale,(const float*)base,
        (float*)pre,(float*)post,(float*)comb,iters,eps);
    return (int)cudaGetLastError();
}

template<int BLOCK,int BITS> __global__ void qat(const __nv_bfloat16* x,__nv_bfloat16* y) {
    int lane=threadIdx.x;int64_t offset=(int64_t)blockIdx.x*BLOCK+lane;
    float v=__bfloat162float(x[offset]),amax=fabsf(v);
    for(int d=16;d;d>>=1)amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,d));
    __shared__ float maxima[4];
    if((lane&31)==0)maxima[lane/32]=amax;
    __syncthreads();
    amax=maxima[0];for(int w=1;w<BLOCK/32;w++)amax=fmaxf(amax,maxima[w]);
    float norm=fmaxf(amax,BITS==8?1e-4f:6*ldexpf(1.f,-126))/(BITS==8?448.f:6.f);
    unsigned bits=__float_as_uint(norm);
    int exponent=(int)((bits>>23)&255)-127+((bits&0x7fffff)!=0);
    float scale=ldexpf(1.f,exponent),z=v/scale,result;
    if constexpr(BITS==8){__nv_fp8_e4m3 q(fminf(448.f,fmaxf(-448.f,z)));result=(float)q;}
    else {
        const float bounds[7]={.25f,.75f,1.25f,1.75f,2.5f,3.5f,5.f};
        int i=0;float a=fabsf(z);
        for(int j=0;j<7;j++)if(a>bounds[j]||(a==bounds[j]&&(j&1)))i=j+1;
        result=copysignf(fp4(i),z);
    }
    y[offset]=__float2bfloat16_rn(result*scale);
}
API int ds_qat(const void* x,void* y,int64_t count,int block,int bits,void* stream){
    if(count<=0||count%block)return -1;
    int n=(int)(count/block);auto st=(cudaStream_t)stream;
    if(bits==8&&block==128)qat<128,8><<<n,128,0,st>>>((const __nv_bfloat16*)x,(__nv_bfloat16*)y);
    else if(bits==8&&block==64)qat<64,8><<<n,64,0,st>>>((const __nv_bfloat16*)x,(__nv_bfloat16*)y);
    else if(bits==4&&block==32)qat<32,4><<<n,32,0,st>>>((const __nv_bfloat16*)x,(__nv_bfloat16*)y);
    else return -1;
    return (int)cudaGetLastError();
}

// Fixed-workspace decode: one native submission, original GEMV and QAT order.
struct RouteRanks {int value[8];};
__global__ void expert_mid(const __nv_bfloat16* gate,const __nv_bfloat16* up,const float* weights,
        __nv_bfloat16* mid,int f,int count,float limit,RouteRanks ranks){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=f*count)return;
    float g=__bfloat162float(gate[i]),u=__bfloat162float(up[i]);
    if(limit>0){if(g>limit)g=limit;if(u>limit)u=limit;if(u<-limit)u=-limit;}
    float v=(g/(1.f+expf(-g)))*u;
    mid[i]=__float2bfloat16_rn(v*weights[ranks.value[i/f]]);
}
API int ds_compact_experts(const void* arena,const int64_t* slots,const int* ranks,int64_t stride,
        const void* input,const void* weights,void* scratch,void* parts,void* output,
        int h,int f,int count,float limit,const int64_t* offsets,void* stream){
    if(h<128||f<128||h%128||f%128||count<1||count>8||stride<1||!output)return -1;
    ExpertSlots ids={};RouteRanks order={};
    for(int i=0;i<count;i++){if(slots[i]<0||ranks[i]<0||ranks[i]>=8)return -1;ids.value[i]=slots[i];order.value[i]=ranks[i];}
    auto st=(cudaStream_t)stream;auto base=(const uint8_t*)arena;auto q=(__nv_bfloat16*)scratch;
    auto gate=q+h;auto up=gate+count*f;auto mid=up+count*f;auto mq=mid+count*f;
    qat<128,8><<<h/128,128,0,st>>>((const __nv_bfloat16*)input,q);
    group_gemv<<<dim3((f+3)/4,count),128,0,st>>>(base,ids,stride,q,gate,f,h,offsets[0],offsets[1],true);
    group_gemv<<<dim3((f+3)/4,count),128,0,st>>>(base,ids,stride,q,up,f,h,offsets[2],offsets[3],true);
    expert_mid<<<(count*f+255)/256,256,0,st>>>(gate,up,(const float*)weights,mid,f,count,limit,order);
    qat<128,8><<<count*f/128,128,0,st>>>(mid,mq);
    group_gemv<<<dim3((h+3)/4,count),128,0,st>>>(base,ids,stride,mq,(__nv_bfloat16*)parts,h,f,offsets[4],offsets[5],false);
    expert_sum<<<(h+255)/256,256,0,st>>>((const __nv_bfloat16*)parts,(float*)output,h,count);
    return (int)cudaGetLastError();
}
