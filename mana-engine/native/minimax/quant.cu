// GGML block layouts follow llama.cpp (MIT), see THIRD_PARTY_LICENSE.txt.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

__device__ float fp16(const uint8_t * p) { return __half2float(*(const __half *)p); }

template<int T> __device__ float weight(const uint8_t * p, int i) {
    if constexpr (T == 0) return ((const float *)p)[i];
    if constexpr (T == 1) return __half2float(((const __half *)p)[i]);
    if constexpr (T == 8) {
        p += (i/32)*34;
        return fp16(p) * ((const int8_t *)(p+2))[i%32];
    }
    if constexpr (T == 12 || T == 13) {
        p += (i/256)*(T==12 ? 144 : 176);
        int j=i%256, g=j/32;
        const uint8_t * s=p+4;
        int sc=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
        int mn=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
        const uint8_t * q=p+(T==12 ? 16 : 48);
        int val=(q[(j/64)*32+j%32] >> ((g%2)*4)) & 15;
        if constexpr (T==13) val |= ((p[16+j%32]>>g)&1)<<4;
        return (fp16(p)*sc)*val - fp16(p+2)*mn;
    }
    if constexpr (T == 14) {
        p += (i/256)*210;
        int j=i%256;
        int lo=(p[(j/128)*64+j%64] >> (((j%128)/64)*4))&15;
        int hi=(p[128+(j/128)*32+j%32] >> (((j%128)/32)*2))&3;
        return fp16(p+208)*((const int8_t *)(p+192))[j/16]*((lo|(hi<<4))-32);
    }
    return 0;
}

template<int T> __global__ void unpack(const uint8_t * p, float * out, int64_t n) {
    int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]=weight<T>(p,(int)i);
}

template<int T> __global__ void gemv(const uint8_t * p, const float * x, float * out, int rows,int cols, int stride) {
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;if(row>=rows)return;
    const uint8_t * w=p+(int64_t)row*stride;
    float s[4]={0,0,0,0};
    for(int c=lane;c<cols;c+=128){
        #pragma unroll
        for(int i=0;i<4;i++)if(c+32*i<cols)s[i]=fmaf(weight<T>(w,c+32*i),x[c+32*i],s[i]);
    }
    #pragma unroll
    for(int i=0;i<4;i++)for(int d=16;d;d>>=1)s[i]+=__shfl_down_sync(0xffffffff,s[i],d);
    if(lane==0)out[row]=(s[0]+s[2])+(s[1]+s[3]);
}

// Reuse each unpacked weight across a small verification tile. Each input row
// keeps gemv's four FMA chains, lane reduction, and final addition order.
template<int T, int B> __global__ void gemv_rows(const uint8_t * p, const float * x,
        float * out, int rows, int cols, int stride, int batch) {
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(row>=rows)return;
    int first=blockIdx.y*B;
    const uint8_t * w=p+(int64_t)row*stride;
    float s[B][4]={};
    for(int c=lane;c<cols;c+=128){
        #pragma unroll
        for(int i=0;i<4;i++)if(c+32*i<cols){
            float v=weight<T>(w,c+32*i);
            #pragma unroll
            for(int b=0;b<B;b++)if(first+b<batch)
                s[b][i]=fmaf(v,x[(int64_t)(first+b)*cols+c+32*i],s[b][i]);
        }
    }
    #pragma unroll
    for(int i=0;i<4;i++)for(int d=16;d;d>>=1){
        #pragma unroll
        for(int b=0;b<B;b++)s[b][i]+=__shfl_down_sync(0xffffffff,s[b][i],d);
    }
    if(lane==0){
        #pragma unroll
        for(int b=0;b<B;b++)if(first+b<batch)
            out[(int64_t)(first+b)*rows+row]=(s[b][0]+s[b][2])+(s[b][1]+s[b][3]);
    }
}

template<int T> void launch_gemv_rows(const uint8_t * p,const float * x,float * out,
        int rows,int cols,int stride,int batch,cudaStream_t stream) {
    if(batch<=2)gemv_rows<T,2><<<dim3((rows+3)/4,1),128,0,stream>>>(p,x,out,rows,cols,stride,batch);
    else if(batch<=4)gemv_rows<T,4><<<dim3((rows+3)/4,1),128,0,stream>>>(p,x,out,rows,cols,stride,batch);
    else gemv_rows<T,8><<<dim3((rows+3)/4,(batch+7)/8),128,0,stream>>>(p,x,out,rows,cols,stride,batch);
}

struct ExpertSlots { int64_t value[8]; };
struct ExpertRowSlots { int64_t value[64]; };
template<bool POINTERS=false> __global__ void moe_gate_up(const uint8_t * arena, ExpertSlots slots, int64_t stride,
                           const float * x, float * mid, int h, int f, int up_offset,const int64_t* device_pointers=nullptr) {
    int row=blockIdx.x*4+threadIdx.x/32,expert=blockIdx.y,lane=threadIdx.x&31;if(row>=f)return;
    const uint8_t * base=device_pointers?reinterpret_cast<const uint8_t*>(device_pointers[expert]):
        POINTERS?reinterpret_cast<const uint8_t*>(slots.value[expert]):arena+slots.value[expert]*stride;
    if(!base)return;
    const uint8_t * gate=base+(int64_t)row*(h/256*144);
    const uint8_t * up=gate+up_offset;
    float g[4]={0,0,0,0},u[4]={0,0,0,0};
    for(int c=lane;c<h;c+=128){
        #pragma unroll
        for(int i=0;i<4;i++){float v=x[c+32*i];g[i]=fmaf(weight<12>(gate,c+32*i),v,g[i]);u[i]=fmaf(weight<12>(up,c+32*i),v,u[i]);}
    }
    #pragma unroll
    for(int i=0;i<4;i++)for(int d=16;d;d>>=1){g[i]+=__shfl_down_sync(0xffffffff,g[i],d);u[i]+=__shfl_down_sync(0xffffffff,u[i],d);}
    if(lane==0){float a=(g[0]+g[2])+(g[1]+g[3]),b=(u[0]+u[2])+(u[1]+u[3]);mid[expert*f+row]=(a/(1.0f+expf(-a)))*b;}
}

template<int T,bool POINTERS=false> __global__ void moe_down(const uint8_t * arena,ExpertSlots slots,int64_t stride,
                                        const float * mid,float * out,int h,int f,int offset,const int64_t* device_pointers=nullptr) {
    int row=blockIdx.x*4+threadIdx.x/32,expert=blockIdx.y,lane=threadIdx.x&31;if(row>=h)return;
    constexpr int bytes=T==12?144:(T==13?176:210);
    const uint8_t * base=device_pointers?reinterpret_cast<const uint8_t*>(device_pointers[expert]):
        POINTERS?reinterpret_cast<const uint8_t*>(slots.value[expert]):arena+slots.value[expert]*stride;
    if(!base)return;
    const uint8_t * w=base+offset+(int64_t)row*(f/256*bytes);
    const float * x=mid+expert*f;
    float s[4]={0,0,0,0};
    for(int c=lane;c<f;c+=128){
        #pragma unroll
        for(int i=0;i<4;i++)s[i]=fmaf(weight<T>(w,c+32*i),x[c+32*i],s[i]);
    }
    #pragma unroll
    for(int i=0;i<4;i++)for(int d=16;d;d>>=1)s[i]+=__shfl_down_sync(0xffffffff,s[i],d);
    if(lane==0)out[expert*h+row]=(s[0]+s[2])+(s[1]+s[3]);
}

// Flatten token/rank routes without changing the ordinary fused expert math.
__global__ void moe_rows_gate_up(const uint8_t * arena,ExpertRowSlots slots,int64_t stride,
        const float * input,float * mid,int h,int f,int up_offset,int topk) {
    int row=blockIdx.x*4+threadIdx.x/32,expert=blockIdx.y,lane=threadIdx.x&31;if(row>=f)return;
    const uint8_t * gate=arena+slots.value[expert]*stride+(int64_t)row*(h/256*144);
    const uint8_t * up=gate+up_offset;
    const float * x=input+(int64_t)(expert/topk)*h;
    float g[4]={0,0,0,0},u[4]={0,0,0,0};
    for(int c=lane;c<h;c+=128){
        #pragma unroll
        for(int i=0;i<4;i++){float v=x[c+32*i];g[i]=fmaf(weight<12>(gate,c+32*i),v,g[i]);u[i]=fmaf(weight<12>(up,c+32*i),v,u[i]);}
    }
    #pragma unroll
    for(int i=0;i<4;i++)for(int d=16;d;d>>=1){g[i]+=__shfl_down_sync(0xffffffff,g[i],d);u[i]+=__shfl_down_sync(0xffffffff,u[i],d);}
    if(lane==0){float a=(g[0]+g[2])+(g[1]+g[3]),b=(u[0]+u[2])+(u[1]+u[3]);mid[expert*f+row]=(a/(1.0f+expf(-a)))*b;}
}

template<int T> __global__ void moe_rows_down(const uint8_t * arena,ExpertRowSlots slots,int64_t stride,
        const float * mid,float * out,int h,int f,int offset) {
    int row=blockIdx.x*4+threadIdx.x/32,expert=blockIdx.y,lane=threadIdx.x&31;if(row>=h)return;
    constexpr int bytes=T==12?144:(T==13?176:210);
    const uint8_t * w=arena+slots.value[expert]*stride+offset+(int64_t)row*(f/256*bytes);
    const float * x=mid+expert*f;
    float s[4]={0,0,0,0};
    for(int c=lane;c<f;c+=128){
        #pragma unroll
        for(int i=0;i<4;i++)s[i]=fmaf(weight<T>(w,c+32*i),x[c+32*i],s[i]);
    }
    #pragma unroll
    for(int i=0;i<4;i++)for(int d=16;d;d>>=1)s[i]+=__shfl_down_sync(0xffffffff,s[i],d);
    if(lane==0)out[expert*h+row]=(s[0]+s[2])+(s[1]+s[3]);
}

API int tm_cuda_moe_host(const void * arena,const int64_t * slots,int64_t stride,const float * x,
                    float * mid,float * out,int h,int f,int n,int down_type,int up_offset,int down_offset,void * stream) {
    if(h<=0 || f<=0 || n<=0 || n>8 || h%256 || f%256)return -1;
    if(down_type!=12 && down_type!=13 && down_type!=14)return -2;
    ExpertSlots ids={};for(int i=0;i<n;i++){if(slots[i]<0)return -1;ids.value[i]=slots[i];}
    moe_gate_up<><<<dim3((f+3)/4,n),128,0,(cudaStream_t)stream>>>((const uint8_t *)arena,ids,stride,x,mid,h,f,up_offset);
    #define CASE(T) case T: moe_down<T><<<dim3((h+3)/4,n),128,0,(cudaStream_t)stream>>>((const uint8_t *)arena,ids,stride,mid,out,h,f,down_offset); break;
    switch(down_type) {CASE(12) CASE(13) CASE(14)}
    #undef CASE
    return (int)cudaGetLastError();
}

API int tm_cuda_moe_pointers(const int64_t * pointers,const float * x,float * mid,float * out,
                    int h,int f,int n,int down_type,int up_offset,int down_offset,void * stream) {
    if(!pointers||!x||!mid||!out||h<=0||f<=0||n<=0||n>8||h%256||f%256)return -1;
    if(down_type!=12&&down_type!=13&&down_type!=14)return -2;
    ExpertSlots ids={};for(int i=0;i<n;i++){if(!pointers[i])return -1;ids.value[i]=pointers[i];}
    moe_gate_up<true><<<dim3((f+3)/4,n),128,0,(cudaStream_t)stream>>>(nullptr,ids,0,x,mid,h,f,up_offset);
    #define CASE_PTR(T) case T: moe_down<T,true><<<dim3((h+3)/4,n),128,0,(cudaStream_t)stream>>>(nullptr,ids,0,mid,out,h,f,down_offset);break;
    switch(down_type){CASE_PTR(12) CASE_PTR(13) CASE_PTR(14)}
    #undef CASE_PTR
    return (int)cudaGetLastError();
}
API int tm_cuda_moe_device(const int64_t * pointers,const float * x,float * mid,float * out,
                    int h,int f,int n,int down_type,int up_offset,int down_offset,void * stream) {
    if(!pointers||!x||!mid||!out||h<=0||f<=0||n<=0||n>8||h%256||f%256)return -1;
    if(down_type!=12&&down_type!=13&&down_type!=14)return -2;
    ExpertSlots ids={};auto st=(cudaStream_t)stream;
    moe_gate_up<true><<<dim3((f+3)/4,n),128,0,st>>>(nullptr,ids,0,x,mid,h,f,up_offset,pointers);
    #define CASE_DEVICE(T) case T: moe_down<T,true><<<dim3((h+3)/4,n),128,0,st>>>(nullptr,ids,0,mid,out,h,f,down_offset,pointers);break;
    switch(down_type){CASE_DEVICE(12) CASE_DEVICE(13) CASE_DEVICE(14)}
    #undef CASE_DEVICE
    return (int)cudaGetLastError();
}

API int tm_cuda_moe_rows_host(const void * arena,const int64_t * slots,int64_t stride,const float * x,
        float * mid,float * out,int h,int f,int tokens,int topk,int down_type,int up_offset,int down_offset,void * stream) {
    if(!arena || !slots || !x || !mid || !out || h<=0 || f<=0 || h%256 || f%256
            || tokens<1 || tokens>8 || topk<1 || topk>8)return -1;
    if(down_type!=12 && down_type!=13 && down_type!=14)return -2;
    int64_t gate_bytes=(int64_t)h*f/256*144;
    int64_t down_bytes=(int64_t)h*f/256*(down_type==12?144:(down_type==13?176:210));
    if(up_offset!=gate_bytes || down_offset!=gate_bytes*2 || stride<gate_bytes*2+down_bytes)return -1;
    int n=tokens*topk;
    ExpertRowSlots ids={};for(int i=0;i<n;i++){if(slots[i]<0)return -1;ids.value[i]=slots[i];}
    moe_rows_gate_up<<<dim3((f+3)/4,n),128,0,(cudaStream_t)stream>>>((const uint8_t *)arena,ids,stride,x,mid,h,f,up_offset,topk);
    #define CASE(T) case T: moe_rows_down<T><<<dim3((h+3)/4,n),128,0,(cudaStream_t)stream>>>((const uint8_t *)arena,ids,stride,mid,out,h,f,down_offset); break;
    switch(down_type){CASE(12) CASE(13) CASE(14)}
    #undef CASE
    return (int)cudaGetLastError();
}

API int tm_cuda_dequant(int type, const void * src, float * out, int64_t n, void * stream) {
    if(n<=0 || n>2147483647) return -1;
    #define CASE(T) case T: unpack<T><<<(unsigned)((n+255)/256),256,0,(cudaStream_t)stream>>>((const uint8_t *)src,out,n); break;
    switch(type) { CASE(0) CASE(1) CASE(8) CASE(12) CASE(13) CASE(14) default:return -2; }
    #undef CASE
    return (int)cudaGetLastError();
}

API int tm_cuda_gemv(int type, const void * src, const float * x, float * out, int rows, int cols, int stride, void * stream) {
    if(rows<=0 || cols<=0 || stride<=0) return -1;
    #define CASE(T) case T: gemv<T><<<(rows+3)/4,128,0,(cudaStream_t)stream>>>((const uint8_t *)src,x,out,rows,cols,stride); break;
    switch(type) { CASE(0) CASE(1) CASE(8) CASE(12) CASE(13) CASE(14) default:return -2; }
    #undef CASE
    return (int)cudaGetLastError();
}

API int tm_cuda_gemv_rows(int type,const void * src,const float * x,float * out,
        int rows,int cols,int stride,int batch,void * stream) {
    if(!src || !x || !out || rows<=0 || cols<=0 || stride<=0 || batch<2 || batch>16)return -1;
    int block=1,bytes=0;
    switch(type){
        case 0:bytes=4;break;
        case 1:bytes=2;break;
        case 8:block=32;bytes=34;break;
        case 12:block=256;bytes=144;break;
        case 13:block=256;bytes=176;break;
        case 14:block=256;bytes=210;break;
        default:return -2;
    }
    if(cols%block || (int64_t)(cols/block)*bytes!=stride)return -1;
    #define CASE(T) case T: launch_gemv_rows<T>((const uint8_t *)src,x,out,rows,cols,stride,batch,(cudaStream_t)stream); break;
    switch(type){CASE(0) CASE(1) CASE(8) CASE(12) CASE(13) CASE(14)}
    #undef CASE
    return (int)cudaGetLastError();
}

// Keep the framework's mean reduction; fuse only elementwise normalization.
// --fmad=false preserves the separate multiplication/addition rounding points.
__global__ void rms_apply(const float* x,const float* variance,const float* weight,float* out,
                         int rows,int width,float eps) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rows*width)out[i]=(x[i]*rsqrtf(variance[i/width]+eps))*weight[i%width];
}
API int tm_cuda_rms_apply(const void* x,const void* variance,const void* weight,void* out,
                         int rows,int width,float eps,void* stream) {
    if(rows<1||width<1)return -1;
    rms_apply<<<(rows*width+255)/256,256,0,(cudaStream_t)stream>>>((const float*)x,
        (const float*)variance,(const float*)weight,(float*)out,rows,width,eps);
    return (int)cudaGetLastError();
}
__global__ void partial_rope(const float* x,const float* cs,const float* sn,float* out,
                            int rows,int heads,int width,int rotary) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows*heads*width)return;
    int d=i%width,base=i-d,position=i/(heads*width),half=rotary/2;
    if(d>=rotary){out[i]=x[i];return;}
    int j=d%half;float c=cs[position*half+j],s=sn[position*half+j];
    float a=x[base+j],b=x[base+j+half];
    out[i]=d<half?a*c-b*s:b*c+a*s;
}
API int tm_cuda_rope(const void* x,const void* cs,const void* sn,void* out,
                    int rows,int heads,int width,int rotary,void* stream) {
    if(rows<1||heads<1||width<1||rotary<2||rotary>width||rotary%2)return -1;
    partial_rope<<<(rows*heads*width+255)/256,256,0,(cudaStream_t)stream>>>((const float*)x,
        (const float*)cs,(const float*)sn,(float*)out,rows,heads,width,rotary);
    return (int)cudaGetLastError();
}
