// Batched form of the existing native GPT MXFP4 kernels. Same row arithmetic.
#include "quant.cu"
#include <math_constants.h>
namespace eagle_gpu {
__device__ __forceinline__ const uint64_t* descriptor(
        const uint64_t* table, const int64_t* ids, int rank, int layer, int experts) {
    const int64_t expert = ids[rank];
    if (expert < 0 || expert >= experts) return nullptr;
    const uint64_t* entry = table + ((int64_t)layer * experts + expert) * 9;
    return entry[0] ? entry : nullptr;
}

__global__ void gated(const uint64_t* table, const int64_t* ids,
        const __nv_bfloat16* input, __nv_bfloat16* activated,
        int layer, int experts, int hidden, int intermediate, int topk, float limit) {
    const int pair = blockIdx.y;
    const int rank = pair % topk, token = pair / topk;
    ids += token * topk;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= intermediate) return;
    const uint64_t* entry = descriptor(table, ids, rank, layer, experts);
    if (!entry) return;
    const auto gate_w = reinterpret_cast<const uint8_t*>(entry[0]);
    const auto gate_s = reinterpret_cast<const void*>(entry[1]);
    const auto gate_b = reinterpret_cast<const __nv_bfloat16*>(entry[2]);
    const auto up_w = reinterpret_cast<const uint8_t*>(entry[3]);
    const auto up_s = reinterpret_cast<const void*>(entry[4]);
    const auto up_b = reinterpret_cast<const __nv_bfloat16*>(entry[5]);
    const int gate_row = 2 * row, up_row = 2 * row + 1;
    float gate_sum = 0.f, up_sum = 0.f;
    for (int c = lane; c < hidden; c += 32) {
        const float value = __bfloat162float(input[(int64_t)token * hidden + c]);
        gate_sum = fmaf(decode<4>(gate_w, gate_s, gate_row, c, hidden), value, gate_sum);
        up_sum = fmaf(decode<4>(up_w, up_s, up_row, c, hidden), value, up_sum);
    }
    for (int distance = 16; distance; distance >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffff, gate_sum, distance);
        up_sum += __shfl_down_sync(0xffffffff, up_sum, distance);
    }
    if (lane == 0) {
        float g = bf16_round(gate_sum), u = bf16_round(up_sum);
        if (gate_b) g = bf16_round(__fadd_rn(g, __bfloat162float(gate_b[gate_row])));
        if (up_b) u = bf16_round(__fadd_rn(u, __bfloat162float(up_b[up_row])));
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
        const float scaled = bf16_round(__fmul_rn(g, 1.702f));
        const float sigmoid = bf16_round(1.f / (1.f + expf(-scaled)));
        const float value = bf16_round(__fmul_rn(g, sigmoid));
        const float shifted = bf16_round(__fadd_rn(u, 1.f));
        activated[(int64_t)pair * intermediate + row] =
            __float2bfloat16_rn(__fmul_rn(value, shifted));
    }
}

__global__ void down(const uint64_t* table, const int64_t* ids,
        const __nv_bfloat16* activated, __nv_bfloat16* output,
        int layer, int experts, int hidden, int intermediate, int topk) {
    const int pair = blockIdx.y;
    const int rank = pair % topk, token = pair / topk;
    ids += token * topk;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= hidden) return;
    const uint64_t* entry = descriptor(table, ids, rank, layer, experts);
    if (!entry) return;
    const auto weight = reinterpret_cast<const uint8_t*>(entry[6]);
    const auto scale = reinterpret_cast<const void*>(entry[7]);
    const auto bias = reinterpret_cast<const __nv_bfloat16*>(entry[8]);
    const auto input = activated + (int64_t)pair * intermediate;
    float sum = 0.f;
    for (int c = lane; c < intermediate; c += 32)
        sum = fmaf(decode<4>(weight, scale, row, c, intermediate), __bfloat162float(input[c]), sum);
    for (int distance = 16; distance; distance >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, distance);
    if (lane == 0) {
        __nv_bfloat16 rounded = __float2bfloat16_rn(sum);
        if (bias) rounded = __float2bfloat16_rn(
            __fadd_rn(__bfloat162float(rounded), __bfloat162float(bias[row])));
        output[(int64_t)pair * hidden + row] = rounded;
    }
}


__global__ void merge_rows(const uint64_t* table,const int64_t* ids,const uint16_t* gpu,
        const uint16_t* cpu,uint16_t* out,int rows,int layer,int experts,int hidden,int topk) {
    const int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(int64_t)rows*topk*hidden)return;
    const int pair=int(i/hidden),token=pair/topk,rank=pair%topk;
    out[i]=descriptor(table,ids+token*topk,rank,layer,experts)?gpu[i]:cpu[i];
}
__device__ bool better(float a,int ai,float b,int bi) {
    if(isnan(a))return !isnan(b)||ai<bi;
    if(isnan(b))return false;
    return a>b||(a==b&&ai<bi);
}
__global__ void argmax_rows(const __nv_bfloat16* x,int64_t* out,int vocab) {
    __shared__ float values[256];__shared__ int indices[256];
    const int row=blockIdx.x,lane=threadIdx.x;
    float best=-CUDART_INF_F;int at=vocab;
    for(int i=lane;i<vocab;i+=256) {
        const float v=__bfloat162float(x[(int64_t)row*vocab+i]);
        if(better(v,i,best,at)){best=v;at=i;}
    }
    values[lane]=best;indices[lane]=at;__syncthreads();
    for(int width=128;width; width>>=1) {
        if(lane<width&&better(values[lane+width],indices[lane+width],values[lane],indices[lane])) {
            values[lane]=values[lane+width];indices[lane]=indices[lane+width];
        }
        __syncthreads();
    }
    if(!lane)out[row]=indices[0];
}
}
API int eagle_gpu_launch(const uint64_t* table,const int64_t* ids,const void* x,
        void* act,void* out,int rows,int layer,int experts,int hidden,int middle,int topk,
        float limit,void* stream) {
    if(!table||!ids||!x||!act||!out||rows<1||rows>8||topk<1||topk>16||hidden<1||middle<1)return 1;
    eagle_gpu::gated<<<dim3((middle+3)/4,rows*topk),128,0,(cudaStream_t)stream>>>(table,ids,
        (const __nv_bfloat16*)x,(__nv_bfloat16*)act,layer,experts,hidden,middle,topk,limit);
    eagle_gpu::down<<<dim3((hidden+3)/4,rows*topk),128,0,(cudaStream_t)stream>>>(table,ids,
        (const __nv_bfloat16*)act,(__nv_bfloat16*)out,layer,experts,hidden,middle,topk);
    return (int)cudaGetLastError();
}
API int eagle_gpu_merge(const uint64_t* table,const int64_t* ids,const void* gpu,
        const void* cpu,void* out,int rows,int layer,int experts,int hidden,int topk,void* stream) {
    const int64_t count=(int64_t)rows*topk*hidden;
    eagle_gpu::merge_rows<<<(unsigned)((count+255)/256),256,0,(cudaStream_t)stream>>>(table,ids,
        (const uint16_t*)gpu,(const uint16_t*)cpu,(uint16_t*)out,rows,layer,experts,hidden,topk);
    return (int)cudaGetLastError();
}
API int eagle_gpu_argmax(const void* logits,int64_t* out,int rows,int vocab,void* stream) {
    if(!logits||!out||rows<1||rows>8||vocab<1)return 1;
    eagle_gpu::argmax_rows<<<rows,256,0,(cudaStream_t)stream>>>((const __nv_bfloat16*)logits,out,vocab);
    return (int)cudaGetLastError();
}
