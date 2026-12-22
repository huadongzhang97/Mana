#include "mana_engine_fp8.h"
#include <cassert>
#include <immintrin.h>
#include <cstring>
#include "ggml.h"
namespace mana_engine {
static inline __m256 values8(const uint8_t* p) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    // E4M3 and binary16 have the same exponent at an offset of eight.
    // Shifting the payload makes an exact half representation of x/256,
    // including signed zero and subnormals. Widen and rescale in FP32.
    const __m128i lanes = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)));
    const __m128i halves = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(lanes,_mm_set1_epi16(127)),7),
                                        _mm_slli_epi16(_mm_and_si128(lanes,_mm_set1_epi16(128)),8));
    return _mm256_mul_ps(_mm256_cvtph_ps(halves),_mm256_set1_ps(256.0f));
#else
    const __m256i u = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p));
    const __m256i e = _mm256_and_si256(_mm256_srli_epi32(u,3),_mm256_set1_epi32(15));
    const __m256i m = _mm256_and_si256(u,_mm256_set1_epi32(7));
    const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(u,_mm256_set1_epi32(128)),24);
    const __m256 normal = _mm256_castsi256_ps(_mm256_or_si256(sign,_mm256_or_si256(_mm256_slli_epi32(_mm256_add_epi32(e,_mm256_set1_epi32(120)),23),_mm256_slli_epi32(m,20))));
    const __m256 sub = _mm256_xor_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(m),_mm256_set1_ps(1.f/512.f)),_mm256_castsi256_ps(sign));
    return _mm256_blendv_ps(normal,sub,_mm256_castsi256_ps(_mm256_cmpeq_epi32(e,_mm256_setzero_si256())));
#endif
}
float fp8_dot_q8_0(const uint8_t* row, const void* activation, int n) {
    const auto* a=(const uint8_t*)activation;
    __m256 sum=_mm256_setzero_ps();
    for(int b=0;b<n/128;++b) {
        uint16_t sb;std::memcpy(&sb,row+b*130+128,2); uint32_t bits=(uint32_t)sb<<16;
        float ws;std::memcpy(&ws,&bits,4);
        for(int q=0;q<4;++q) {
            const uint8_t* ab=a+(b*4+q)*34;
            ggml_fp16_t ah;std::memcpy(&ah,ab,2);
            const __m256 scale=_mm256_set1_ps(ws*ggml_fp16_to_fp32(ah));
            for(int j=0;j<32;j+=8) {
                __m256 w=values8(row+b*130+q*32+j);
                __m256 x=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(ab+2+j))));
                sum=_mm256_fmadd_ps(_mm256_mul_ps(w,x),scale,sum);
            }
        }
    }
    alignas(32) float v[8];_mm256_store_ps(v,sum);
    return (v[0]+v[4])+(v[1]+v[5])+(v[2]+v[6])+(v[3]+v[7]);
}
}

extern "C" void mana_engine_vec_dot_fp8_q8_0(int n,float*s,size_t bs,const void*x,size_t bx,const void*y,size_t by,int nrc){
 (void)bs;(void)bx;(void)by;assert(nrc==1&&n%128==0);*s=mana_engine::fp8_dot_q8_0((const uint8_t*)x,y,n);
}
