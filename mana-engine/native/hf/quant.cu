// Portable original MXFP4 / block-FP8 execution, including SM86.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

// Original encoding decoded with exact IEEE bit construction. In particular,
// E8M0 exponent zero is 2^-127 (not zero), and 255 is NaN. Avoid ldexpf's
// general-purpose range handling in every weight of every GEMV.
__device__ __forceinline__ float e2m1_scaled(unsigned v, unsigned exponent) {
    const unsigned magnitude=v&7;
    const float value=magnitude<2 ? float(magnitude)*.5f
        : __uint_as_float(((126+(magnitude>>1))<<23)|((magnitude&1)<<22));
    const unsigned sign=(v&8)<<28;
    const float signed_value=__uint_as_float(__float_as_uint(value)|sign);
    const float scale=__uint_as_float(exponent ? exponent<<23 : 0x00400000u);
    return exponent==255 ? NAN : signed_value*scale;
}
__device__ __forceinline__ float e4m3(unsigned value) {
    const unsigned exponent=(value>>3)&15,mantissa=value&7,sign=(value&128)<<24;
    float magnitude=exponent ? __uint_as_float(((exponent+120)<<23)|(mantissa<<20))
                             : float(mantissa)*(1.f/512.f);
    if(exponent==15&&mantissa==7)magnitude=NAN;
    return __uint_as_float(__float_as_uint(magnitude)|sign);
}
template<int B> __device__ __forceinline__ float decode(const uint8_t* w,const void* scales,int r,int c,int k) {
    if constexpr(B==4) {
        uint8_t b=w[(int64_t)r*(k/2)+c/2];
        unsigned v=(b>>((c&1)*4))&15;
        unsigned e=((const uint8_t*)scales)[(int64_t)r*(k/32)+c/32];
        return e2m1_scaled(v,e);
    } else {
        float value=e4m3(w[(int64_t)r*k+c]);
        return __bfloat162float(__float2bfloat16_rn(value*((const float*)scales)[(r/128)*((k+127)/128)+c/128]));
    }
}
template<int B> __global__ void dequant(const uint8_t* w,const void* s,__nv_bfloat16* y,int n,int k){
    int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<(int64_t)n*k)y[i]=__float2bfloat16_rn(decode<B>(w,s,int(i/k),int(i%k),k));
}
template<int B> __global__ void gemv(const uint8_t* w,const void* s,const __nv_bfloat16* x,__nv_bfloat16* y,int n,int k){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(r>=n)return;
    float a=0;
    for(int c=lane;c<k;c+=32)a=fmaf(decode<B>(w,s,r,c,k),__bfloat162float(x[c]),a);
    for(int d=16;d;d>>=1)a+=__shfl_down_sync(0xffffffff,a,d);
    if(lane==0)y[r]=__float2bfloat16_rn(a);
}
// Experts remain in their original independent arena slots. Only a tiny
// pointer table is passed in CUDA launch parameters; no separate H2D copy,
// pinned allocation, or expert weight concatenation/repacking is required.
// All current architectures select at most eight experts per token.
struct GroupPointers { uint64_t values[16*3]; };
template<int B, bool DEVICE_TABLE=false> __global__ void grouped_gemv(GroupPointers pointers,const __nv_bfloat16* inputs,
        __nv_bfloat16* output,int n,int k,int input_stride,const uint64_t* device_pointers=nullptr) {
    const int expert=blockIdx.y;
    const auto p=DEVICE_TABLE?device_pointers:pointers.values;
    const auto w=reinterpret_cast<const uint8_t*>(p[expert*3]);
    if(!w)return;
    const auto s=reinterpret_cast<const void*>(p[expert*3+1]);
    const auto bias=reinterpret_cast<const __nv_bfloat16*>(p[expert*3+2]);
    const auto x=inputs+(int64_t)expert*input_stride;
    auto y=output+(int64_t)expert*n;
    const int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(row>=n)return;
    float sum=0.f;
    for(int c=lane;c<k;c+=32)sum=fmaf(decode<B>(w,s,row,c,k),__bfloat162float(x[c]),sum);
    for(int distance=16;distance;distance>>=1)sum+=__shfl_down_sync(0xffffffff,sum,distance);
    if(lane==0) {
        // GPT-OSS expert bias follows, rather than participates in, the BF16
        // matmul rounding. Keep that boundary even in the fused launch.
        __nv_bfloat16 rounded=__float2bfloat16_rn(sum);
        if(bias)rounded=__float2bfloat16_rn(__fadd_rn(__bfloat162float(rounded),__bfloat162float(bias[row])));
        y[row]=rounded;
    }
}
API int hf_dequant(const void* w,const void* s,void* y,int n,int k,int bits,void* stream){
    if(n<=0||k<=0||(bits!=4&&bits!=8)||(bits==4&&k%32))return -1;
    auto st=(cudaStream_t)stream;int blocks=int(((int64_t)n*k+255)/256);
    if(bits==4)dequant<4><<<blocks,256,0,st>>>((const uint8_t*)w,s,(__nv_bfloat16*)y,n,k);
    else dequant<8><<<blocks,256,0,st>>>((const uint8_t*)w,s,(__nv_bfloat16*)y,n,k);
    return int(cudaGetLastError());
}
API int hf_gemv(const void* w,const void* s,const void* x,void* y,int n,int k,int bits,void* stream){
    if(n<=0||k<=0||(bits!=4&&bits!=8)||(bits==4&&k%32))return -1;
    auto st=(cudaStream_t)stream;
    if(bits==4)gemv<4><<<(n+3)/4,128,0,st>>>((const uint8_t*)w,s,(const __nv_bfloat16*)x,(__nv_bfloat16*)y,n,k);
    else gemv<8><<<(n+3)/4,128,0,st>>>((const uint8_t*)w,s,(const __nv_bfloat16*)x,(__nv_bfloat16*)y,n,k);
    return int(cudaGetLastError());
}
API int hf_grouped_gemv(const void* pointers,const void* x,void* y,int experts,int n,int k,
        int bits,int input_stride,void* stream) {
    if(experts<=0||experts>16||n<=0||k<=0||(bits!=4&&bits!=8)||(bits==4&&k%32)
            ||(input_stride!=0&&input_stride!=k))return -1;
    GroupPointers table={};
    for(int i=0;i<experts*3;i++)table.values[i]=((const uint64_t*)pointers)[i];
    const dim3 grid((n+3)/4,experts);
    const auto st=(cudaStream_t)stream;
    if(bits==4)grouped_gemv<4><<<grid,128,0,st>>>(table,
        (const __nv_bfloat16*)x,(__nv_bfloat16*)y,n,k,input_stride);
    else grouped_gemv<8><<<grid,128,0,st>>>(table,
        (const __nv_bfloat16*)x,(__nv_bfloat16*)y,n,k,input_stride);
    return int(cudaGetLastError());
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Preserve the individual BF16 TensorIterator boundaries while submitting
// gate clipping, sigmoid/SILU and multiplication as one CUDA operation.
__global__ void expert_activation(const __nv_bfloat16* gate,const __nv_bfloat16* up,
        __nv_bfloat16* result,int count,int kind,float limit) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float g=__bfloat162float(gate[kind==0 ? 2*i : i]);
    float u=__bfloat162float(kind==0 ? gate[2*i+1] : up[i]);
    if(kind!=1) {
        // Propagate NaNs, matching torch.clamp rather than fmin/fmax.
        if(g>limit)g=limit;
        if(u>limit)u=limit;
        if(u<-limit)u=-limit;
    }
    float value;
    if(kind==0) {
        const float scaled=bf16_round(__fmul_rn(g,1.702f));
        const float sigmoid=bf16_round(1.f/(1.f+expf(-scaled)));
        const float activated=bf16_round(__fmul_rn(g,sigmoid));
        const float shifted=bf16_round(__fadd_rn(u,1.f));
        value=__fmul_rn(activated,shifted);
    } else {
        const float activated=bf16_round(g/(1.f+expf(-g)));
        value=__fmul_rn(activated,u);
    }
    result[i]=__float2bfloat16_rn(value);
}
API int hf_expert_activation(const void* gate,const void* up,void* result,
        int count,int kind,float limit,void* stream) {
    if(!gate||!result||count<=0||kind<0||kind>2||(kind!=0&&!up)
            ||!isfinite(limit)||limit<=0)return -1;
    expert_activation<<<(count+255)/256,256,0,(cudaStream_t)stream>>>(
        (const __nv_bfloat16*)gate,(const __nv_bfloat16*)up,
        (__nv_bfloat16*)result,count,kind,limit);
    return int(cudaGetLastError());
}

// Optional one-token gate/up/activation fusion. Each warp retains exactly the
// c=lane+32*i FMA sequence and shuffle tree of grouped_gemv. Only independent
// projections are interleaved; their BF16 matmul, bias and activation boundaries
// remain explicit. The original GEMV/activation exports remain the baseline.
struct GatedPointers { uint64_t values[16*6]; };
template<int B,int KIND, bool DEVICE_TABLE=false> __global__ void grouped_gated(GatedPointers pointers,
        const __nv_bfloat16* x,__nv_bfloat16* output,int n,int k,float limit,const uint64_t* device_pointers=nullptr) {
    const int expert=blockIdx.y,row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(row>=n)return;
    const auto p=DEVICE_TABLE?device_pointers:pointers.values;
    const auto gate_w=reinterpret_cast<const uint8_t*>(p[expert*6]);
    if(!gate_w)return;
    const auto gate_s=reinterpret_cast<const void*>(p[expert*6+1]);
    const auto gate_b=reinterpret_cast<const __nv_bfloat16*>(p[expert*6+2]);
    const auto up_w=reinterpret_cast<const uint8_t*>(p[expert*6+3]);
    const auto up_s=reinterpret_cast<const void*>(p[expert*6+4]);
    const auto up_b=reinterpret_cast<const __nv_bfloat16*>(p[expert*6+5]);
    const int gate_row=KIND==0?2*row:row,up_row=KIND==0?2*row+1:row;
    float gate_sum=0.f,up_sum=0.f;
    for(int c=lane;c<k;c+=32) {
        const float input=__bfloat162float(x[c]);
        gate_sum=fmaf(decode<B>(gate_w,gate_s,gate_row,c,k),input,gate_sum);
        up_sum=fmaf(decode<B>(up_w,up_s,up_row,c,k),input,up_sum);
    }
    for(int distance=16;distance;distance>>=1) {
        gate_sum+=__shfl_down_sync(0xffffffff,gate_sum,distance);
        up_sum+=__shfl_down_sync(0xffffffff,up_sum,distance);
    }
    if(lane==0) {
        float g=bf16_round(gate_sum),u=bf16_round(up_sum);
        if(gate_b)g=bf16_round(__fadd_rn(g,__bfloat162float(gate_b[gate_row])));
        if(up_b)u=bf16_round(__fadd_rn(u,__bfloat162float(up_b[up_row])));
        if constexpr(KIND!=1) {
            if(g>limit)g=limit;
            if(u>limit)u=limit;
            if(u<-limit)u=-limit;
        }
        float value;
        if constexpr(KIND==0) {
            const float scaled=bf16_round(__fmul_rn(g,1.702f));
            const float sigmoid=bf16_round(1.f/(1.f+expf(-scaled)));
            const float activated=bf16_round(__fmul_rn(g,sigmoid));
            const float shifted=bf16_round(__fadd_rn(u,1.f));
            value=__fmul_rn(activated,shifted);
        } else {
            const float activated=bf16_round(g/(1.f+expf(-g)));
            value=__fmul_rn(activated,u);
        }
        output[(int64_t)expert*n+row]=__float2bfloat16_rn(value);
    }
}
API int hf_grouped_gated(const void* pointers,const void* x,void* y,
        int experts,int n,int k,int bits,int kind,float limit,void* stream) {
    if(!pointers||!x||!y||experts<=0||experts>16||n<=0||k<=0
            ||(bits!=4&&bits!=8)||(bits==4&&k%32)||kind<0||kind>2
            ||!isfinite(limit)||limit<=0)return -1;
    GatedPointers table={};
    for(int i=0;i<experts*6;i++)table.values[i]=((const uint64_t*)pointers)[i];
    const dim3 grid((n+3)/4,experts);
    const auto st=(cudaStream_t)stream;
    #define GATED_CASE(B,K) grouped_gated<B,K><<<grid,128,0,st>>>(table, \
        (const __nv_bfloat16*)x,(__nv_bfloat16*)y,n,k,limit)
    if(bits==4) {
        if(kind==0){GATED_CASE(4,0);}
        else if(kind==1){GATED_CASE(4,1);}
        else {GATED_CASE(4,2);}
    } else {
        if(kind==0){GATED_CASE(8,0);}
        else if(kind==1){GATED_CASE(8,1);}
        else {GATED_CASE(8,2);}
    }
    #undef GATED_CASE
    return int(cudaGetLastError());
}

// Identical projection math with device-produced descriptor tables. A null
// descriptor denotes a CPU row; its output is filled after CPU completion.
API int hf_device_ffn(const void* gate,const void* down,const void* x,void* mid,void* out,
        int experts,int hidden,int middle,int family,float limit,void* stream){
    if(!gate||!down||!x||!mid||!out||experts<1||experts>16||hidden<1||middle<1
            ||(family!=1&&family!=2))return -1;
    auto st=(cudaStream_t)stream;
    GatedPointers g={};GroupPointers d={};
    if(family==1){
        grouped_gated<4,1,true><<<dim3((middle+3)/4,experts),128,0,st>>>(g,(const __nv_bfloat16*)x,
            (__nv_bfloat16*)mid,middle,hidden,limit,(const uint64_t*)gate);
        grouped_gemv<4,true><<<dim3((hidden+3)/4,experts),128,0,st>>>(d,(const __nv_bfloat16*)mid,
            (__nv_bfloat16*)out,hidden,middle,middle,(const uint64_t*)down);
    }else{
        grouped_gated<8,2,true><<<dim3((middle+3)/4,experts),128,0,st>>>(g,(const __nv_bfloat16*)x,
            (__nv_bfloat16*)mid,middle,hidden,limit,(const uint64_t*)gate);
        grouped_gemv<8,true><<<dim3((hidden+3)/4,experts),128,0,st>>>(d,(const __nv_bfloat16*)mid,
            (__nv_bfloat16*)out,hidden,middle,middle,(const uint64_t*)down);
    }
    return int(cudaGetLastError());
}

// MiniMax uses the full-attention/plain-SiLU family with original FP8 experts.
// Preserve the existing entry point ABI for MiMo MXFP4 and GLM FP8 callers.
API int hf_device_ffn_fp8_silu(const void* gate,const void* down,const void* x,void* mid,void* out,
        int experts,int hidden,int middle,int family,float limit,void* stream){
    if(!gate||!down||!x||!mid||!out||experts<1||experts>16||hidden<1||middle<1||family!=1)return -1;
    auto st=(cudaStream_t)stream;GatedPointers g={};GroupPointers d={};
    grouped_gated<8,1,true><<<dim3((middle+3)/4,experts),128,0,st>>>(g,(const __nv_bfloat16*)x,
        (__nv_bfloat16*)mid,middle,hidden,limit,(const uint64_t*)gate);
    grouped_gemv<8,true><<<dim3((hidden+3)/4,experts),128,0,st>>>(d,(const __nv_bfloat16*)mid,
        (__nv_bfloat16*)out,hidden,middle,middle,(const uint64_t*)down);
    return int(cudaGetLastError());
}

// Keep Torch's exact mean reduction; only fuse the surrounding pointwise
// operations. The temporary squared values and reduction are both FP32.
__global__ void rms_squared(const __nv_bfloat16* x,float* squared,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) {
        const float value=__bfloat162float(x[i]);
        squared[i]=__fmul_rn(value,value);
    }
}
__global__ void rms_apply(const __nv_bfloat16* x,const __nv_bfloat16* weight,
        const float* means,__nv_bfloat16* y,int count,int width,float epsilon,int scale_after_cast) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float value=__fmul_rn(__bfloat162float(x[i]),rsqrtf(__fadd_rn(means[i/width],epsilon)));
    if(scale_after_cast)value=bf16_round(value);
    value=__fmul_rn(value,__bfloat162float(weight[i%width]));
    y[i]=__float2bfloat16_rn(value);
}
API int hf_rms_squared(const void* x,void* squared,int count,void* stream) {
    if(!x||!squared||count<=0)return -1;
    rms_squared<<<(count+255)/256,256,0,(cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x,(float*)squared,count);
    return int(cudaGetLastError());
}
API int hf_rms_apply(const void* x,const void* weight,const void* means,void* y,
        int count,int width,float epsilon,int scale_after_cast,void* stream) {
    if(!x||!weight||!means||!y||count<=0||width<=0||count%width
            ||!isfinite(epsilon)||epsilon<=0||(scale_after_cast!=0&&scale_after_cast!=1))return -1;
    rms_apply<<<(count+255)/256,256,0,(cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x,(const __nv_bfloat16*)weight,(const float*)means,
        (__nv_bfloat16*)y,count,width,epsilon,scale_after_cast);
    return int(cudaGetLastError());
}

template<bool FLOAT_PHASE> __device__ __forceinline__ float rope_phase(const void* p,int64_t i) {
    if constexpr(FLOAT_PHASE)return bf16_round(((const float*)p)[i]);
    else return __bfloat162float(((const __nv_bfloat16*)p)[i]);
}
template<bool FLOAT_PHASE> __global__ void rotary_apply(const __nv_bfloat16* x,const void* cos,
        const void* sin,__nv_bfloat16* y,int count,int second,int dim,int rotary,int phase_width,
        int stride0,int stride1,int stride2,int head_major,int kind) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const int column=i%dim,row1=(i/dim)%second,row0=i/(dim*second);
    const int64_t source=(int64_t)row0*stride0+(int64_t)row1*stride1;
    const float value=__bfloat162float(x[source+(int64_t)column*stride2]);
    if(column>=rotary) { y[i]=__float2bfloat16_rn(value);return; }
    const int half=rotary/2,partner=column<half?column+half:column-half;
    const float other=__bfloat162float(x[source+(int64_t)partner*stride2]);
    const int token=head_major?row1:row0;
    const int64_t phase=(int64_t)token*phase_width+(kind==0?column%half:column);
    const float c=rope_phase<FLOAT_PHASE>(cos,phase),s=rope_phase<FLOAT_PHASE>(sin,phase);
    const float own_product=bf16_round(__fmul_rn(value,c));
    float result;
    if(kind==0) {
        const float other_product=bf16_round(__fmul_rn(other,s));
        result=column<half?__fsub_rn(own_product,other_product):__fadd_rn(own_product,other_product);
    } else {
        // MiMo first negates the BF16 partner, then multiplies. Keep the
        // original sign and rounding boundaries, including signed zeros.
        const float other_product=bf16_round(__fmul_rn(column<half?-other:other,s));
        result=__fadd_rn(own_product,other_product);
    }
    y[i]=__float2bfloat16_rn(result);
}
API int hf_rotary(const void* x,const void* cos,const void* sin,void* y,
        int count,int second,int dim,int rotary,int phase_width,int stride0,int stride1,int stride2,
        int head_major,int kind,int float_phase,void* stream) {
    if(!x||!cos||!sin||!y||count<=0||second<=0||dim<=0||count%dim
            ||rotary<=0||rotary>dim||rotary%2||stride0<0||stride1<0||stride2<0
            ||(head_major!=0&&head_major!=1)||(kind!=0&&kind!=1)
            ||phase_width!=(kind==0?rotary/2:rotary)||(float_phase!=0&&float_phase!=1))return -1;
    const auto st=(cudaStream_t)stream;
    if(float_phase)rotary_apply<true><<<(count+255)/256,256,0,st>>>(
        (const __nv_bfloat16*)x,cos,sin,(__nv_bfloat16*)y,count,second,dim,rotary,phase_width,
        stride0,stride1,stride2,head_major,kind);
    else rotary_apply<false><<<(count+255)/256,256,0,st>>>(
        (const __nv_bfloat16*)x,cos,sin,(__nv_bfloat16*)y,count,second,dim,rotary,phase_width,
        stride0,stride1,stride2,head_major,kind);
    return int(cudaGetLastError());
}


// MiMo and GLM intentionally use different accumulation boundaries. Preserve
// the expert-id ordering while removing many tiny TensorIterator launches.
// MiMo sums separate FP32 products/additions, then converts once to BF16.
// GLM rounds every product and every running addition to BF16.
struct ExpertRanks { int values[16]; };
template<bool STEP_BF16> __global__ void ordered_sum(const __nv_bfloat16* projected,
        const float* weights,ExpertRanks ranks,__nv_bfloat16* output,int experts,int width) {
    const int column=blockIdx.x*blockDim.x+threadIdx.x;
    if(column>=width)return;
    float sum=0.f;
    for(int expert=0;expert<experts;expert++) {
        float product=__fmul_rn(__bfloat162float(projected[(int64_t)expert*width+column]),
                               weights[ranks.values[expert]]);
        if constexpr(STEP_BF16)product=__bfloat162float(__float2bfloat16_rn(product));
        sum=__fadd_rn(sum,product);
        if constexpr(STEP_BF16)sum=__bfloat162float(__float2bfloat16_rn(sum));
    }
    output[column]=__float2bfloat16_rn(sum);
}
API int hf_ordered_sum(const void* projected,const void* weights,const void* rank_indices,
        void* output,int experts,int width,int step_bf16,void* stream) {
    if(experts<=0||experts>16||width<=0||(step_bf16!=0&&step_bf16!=1))return -1;
    ExpertRanks ranks={};
    unsigned seen=0;
    for(int expert=0;expert<experts;expert++) {
        const int rank=((const int*)rank_indices)[expert];
        if(rank<0||rank>=experts||(seen&(1u<<rank)))return -1;
        ranks.values[expert]=rank;seen|=1u<<rank;
    }
    const auto st=(cudaStream_t)stream;
    if(step_bf16)ordered_sum<true><<<(width+255)/256,256,0,st>>>(
        (const __nv_bfloat16*)projected,(const float*)weights,ranks,(__nv_bfloat16*)output,experts,width);
    else ordered_sum<false><<<(width+255)/256,256,0,st>>>(
        (const __nv_bfloat16*)projected,(const float*)weights,ranks,(__nv_bfloat16*)output,experts,width);
    return int(cudaGetLastError());
}

// Adapted from this project's native/deepseek/quant.cu ds_sinkhorn.
// Equations follow DeepSeek's MIT reference; license and copyright notice:
// ../deepseek/THIRD_PARTY_LICENSE.txt. GLM uses the same hc=4 coefficient map.
// Keep the caller's GLM normalization and BF16 residual mixing unchanged.
__global__ void glm_sinkhorn(const float* x,const float* scale,const float* base,
                            float* pre,float* post,float* comb,int iters,float eps) {
    if(threadIdx.x)return;
    int row=blockIdx.x;x+=row*24;pre+=row*4;post+=row*4;comb+=row*16;
    float a[16];
    for(int i=0;i<4;i++) {
        pre[i]=1/(1+expf(-(x[i]*scale[0]+base[i])))+eps;
        post[i]=2/(1+expf(-(x[4+i]*scale[1]+base[4+i])));
        float mx=-INFINITY,sum=0;
        for(int j=0;j<4;j++){a[i*4+j]=x[8+i*4+j]*scale[2]+base[8+i*4+j];mx=fmaxf(mx,a[i*4+j]);}
        for(int j=0;j<4;j++){a[i*4+j]=expf(a[i*4+j]-mx);sum+=a[i*4+j];}
        for(int j=0;j<4;j++)a[i*4+j]=a[i*4+j]/sum+eps;
    }
    for(int j=0;j<4;j++){float sum=eps;for(int i=0;i<4;i++)sum+=a[i*4+j];for(int i=0;i<4;i++)a[i*4+j]/=sum;}
    for(int iter=1;iter<iters;iter++) {
        for(int i=0;i<4;i++){float sum=eps;for(int j=0;j<4;j++)sum+=a[i*4+j];for(int j=0;j<4;j++)a[i*4+j]/=sum;}
        for(int j=0;j<4;j++){float sum=eps;for(int i=0;i<4;i++)sum+=a[i*4+j];for(int i=0;i<4;i++)a[i*4+j]/=sum;}
    }
    for(int i=0;i<16;i++)comb[i]=a[i];
}
API int hf_sinkhorn(const void* x,const void* scale,const void* base,void* pre,void* post,void* comb,
                    int rows,int iters,float eps,void* stream) {
    if(rows<=0||iters<=0||iters>1024||!isfinite(eps)||eps<=0)return -1;
    glm_sinkhorn<<<rows,32,0,(cudaStream_t)stream>>>((const float*)x,(const float*)scale,(const float*)base,
        (float*)pre,(float*)post,(float*)comb,iters,eps);
    return int(cudaGetLastError());
}

// GLM Kimi Delta Attention recurrence, following the Apache-2.0 Transformers
// glm5_next reference cited in mana_engine/glm_flash.py. Q/K are normalized by the
// caller in FP32. Each lane owns one value column, so its complete recurrent
// state stays in registers across the chunk; no token x state tensor exists.
// Explicit rounded operations preserve the reference's separate FP32 multiply
// and add boundaries. Reduction order may differ from Torch's parallel sum.
template<int D> __global__ void glm_kda(const float* q,const float* k,const float* v,
        const float* log_decay,const float* beta,float* state,float* output,int rows,int heads) {
    const int head=blockIdx.x,col=blockIdx.y*32+threadIdx.x;
    const bool active=col<D;
    __shared__ float qs[D],ks[D],decay[D];
    float recurrent[D];
    #pragma unroll
    for(int i=0;i<D;i++)recurrent[i]=active?state[((int64_t)head*D+i)*D+col]:0.f;
    for(int row=0;row<rows;row++) {
        const int64_t base=((int64_t)row*heads+head)*D;
        for(int i=threadIdx.x;i<D;i+=32) {
            qs[i]=q[base+i];ks[i]=k[base+i];decay[i]=expf(log_decay[base+i]);
        }
        __syncthreads();
        if(active) {
            float m0=0.f,m1=0.f,m2=0.f,m3=0.f;
            #pragma unroll
            for(int i=0;i<D;i++) {
                recurrent[i]=__fmul_rn(recurrent[i],decay[i]);
                const float product=__fmul_rn(recurrent[i],ks[i]);
                if(i%4==0)m0=__fadd_rn(m0,product);
                else if(i%4==1)m1=__fadd_rn(m1,product);
                else if(i%4==2)m2=__fadd_rn(m2,product);
                else m3=__fadd_rn(m3,product);
            }
            const float memory=__fadd_rn(__fadd_rn(m0,m1),__fadd_rn(m2,m3));
            const float delta=__fmul_rn(__fsub_rn(v[base+col],memory),beta[(int64_t)row*heads+head]);
            float o0=0.f,o1=0.f,o2=0.f,o3=0.f;
            #pragma unroll
            for(int i=0;i<D;i++) {
                recurrent[i]=__fadd_rn(recurrent[i],__fmul_rn(ks[i],delta));
                const float product=__fmul_rn(recurrent[i],qs[i]);
                if(i%4==0)o0=__fadd_rn(o0,product);
                else if(i%4==1)o1=__fadd_rn(o1,product);
                else if(i%4==2)o2=__fadd_rn(o2,product);
                else o3=__fadd_rn(o3,product);
            }
            output[base+col]=__fadd_rn(__fadd_rn(o0,o1),__fadd_rn(o2,o3));
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<D;i++)if(active)state[((int64_t)head*D+i)*D+col]=recurrent[i];
}
API int hf_kda(const void* q,const void* k,const void* v,const void* log_decay,
        const void* beta,void* state,void* output,int rows,int heads,int dim,void* stream) {
    if(rows<=0||heads<=0||heads>65535)return -1;
    const dim3 grid(heads,(dim+31)/32);
    const auto st=(cudaStream_t)stream;
    #define KDA_CASE(D) case D: glm_kda<D><<<grid,32,0,st>>>((const float*)q,(const float*)k,\
        (const float*)v,(const float*)log_decay,(const float*)beta,(float*)state,(float*)output,rows,heads);break
    switch(dim) {
        KDA_CASE(2);KDA_CASE(4);KDA_CASE(8);KDA_CASE(16);KDA_CASE(32);KDA_CASE(64);KDA_CASE(128);
        default:return -1;
    }
    #undef KDA_CASE
    return int(cudaGetLastError());
}
