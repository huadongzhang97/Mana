#pragma once
__device__ __forceinline__ float mana_engine_e4m3_gpu(uint8_t q){
 unsigned e=(q>>3)&15,m=q&7,sign=(unsigned)(q&128)<<24;
 if(e==0)return __uint_as_float(__float_as_uint(float(m)*(1.f/512.f))^sign);
 if((q&127)==127)return __uint_as_float(0x7fc00000u|sign);
 return __uint_as_float(sign|((e+120)<<23)|(m<<20));
}
__device__ __forceinline__ float mana_engine_fp8_scale_gpu(const uint8_t*p){return __uint_as_float(((unsigned)p[128]|((unsigned)p[129]<<8))<<16);}
// A finite E4M3 code becomes its exact value divided by 256 when its
// magnitude bits occupy the low exponent and high mantissa bits of binary16.
// This also holds for E4M3 subnormals. Handle the two NaN codes separately.
__device__ __forceinline__ float2 mana_engine_unpack_scaled_pair(unsigned pair) {
    const unsigned lanes = (pair & 0xffu) | ((pair & 0xff00u) << 8);
    unsigned halves = ((lanes & 0x007f007fu) << 7) | ((lanes & 0x00800080u) << 8);
    const unsigned nan_lanes = __vcmpeq2(lanes & 0x007f007fu, 0x007f007fu);
    halves |= nan_lanes & 0x7e007e00u;
    const half low = __ushort_as_half(static_cast<unsigned short>(halves));
    const half high = __ushort_as_half(static_cast<unsigned short>(halves >> 16));
    return __half22float2(__halves2half2(low, high));
}

__device__ __forceinline__ float mana_engine_vec_dot_fp8_q8_1(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ a,
        const int &block, const int &lane) {
    const uint8_t *weights = static_cast<const uint8_t *>(vx) + size_t(block) * 130;
    const auto &activation = a[lane / 8];
    // The 130-byte block stride guarantees 2-byte alignment, even for odd blocks.
    const auto *pairs = reinterpret_cast<const uint16_t *>(weights + lane * 4);
    const float2 lo = mana_engine_unpack_scaled_pair(pairs[0]);
    const float2 hi = mana_engine_unpack_scaled_pair(pairs[1]);
    const int8_t *q = activation.qs + (lane % 8) * 4;
    float sum = lo.x * float(q[0]);
    sum += lo.y * float(q[1]);
    sum += hi.x * float(q[2]);
    sum += hi.y * float(q[3]);
    return (sum * 256.0f) * mana_engine_fp8_scale_gpu(weights) * __low2float(activation.ds);
}
template<typename D>__global__ void mana_engine_dequant_fp8_kernel(const uint8_t*p,D*out,int64_t n){
 int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;const uint8_t*b=p+(i/128)*130;
 out[i]=(D)(mana_engine_e4m3_gpu(b[i%128])*mana_engine_fp8_scale_gpu(b));
}
template<typename D>static void mana_engine_dequant_fp8_cuda(const void*p,D*out,int64_t n,cudaStream_t stream){
 mana_engine_dequant_fp8_kernel<<<(n+255)/256,256,0,stream>>>((const uint8_t*)p,out,n);
}
