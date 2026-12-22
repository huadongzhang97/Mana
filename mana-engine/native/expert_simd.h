#pragma once
#include <immintrin.h>
#include <cstdint>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

// All expert formats use the same 32 independent FMA lanes. Splitting each
// 16-wide value into a pair of AVX2 vectors preserves the warp reduction tree.
namespace expert_simd {
inline bool supported() {
    unsigned ecx, ebx;
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs,1,0); ecx=regs[2];
    __cpuidex(regs,7,0); ebx=regs[1];
#else
    unsigned a,b,c,d;
    __cpuid_count(1,0,a,b,c,d); ecx=c;
    __cpuid_count(7,0,a,b,c,d); ebx=b;
#endif
    constexpr unsigned avx_osxsave_fma=(1u<<28)|(1u<<27)|(1u<<12);
    if ((ecx&avx_osxsave_fma)!=avx_osxsave_fma || !(ebx&(1u<<5))) return false;
#if MANA_ENGINE_AVX512
    constexpr unsigned wide=(1u<<16)|(1u<<17)|(1u<<30)|(1u<<31);
    return (ebx&wide)==wide && (_xgetbv(0)&0xe6)==0xe6;
#else
    return (_xgetbv(0)&6)==6;
#endif
}

#if MANA_ENGINE_AVX512
using Vec = __m512;
inline Vec zero() { return _mm512_setzero_ps(); }
inline Vec load(const float* p) { return _mm512_loadu_ps(p); }
inline Vec madd(Vec a,Vec b,Vec c) { return _mm512_fmadd_ps(a,b,c); }
#else
struct Vec { __m256 lo,hi; };
inline Vec zero() { return {_mm256_setzero_ps(),_mm256_setzero_ps()}; }
inline Vec load(const float* p) { return {_mm256_loadu_ps(p),_mm256_loadu_ps(p+8)}; }
inline Vec madd(Vec a,Vec b,Vec c) {
    return {_mm256_fmadd_ps(a.lo,b.lo,c.lo),_mm256_fmadd_ps(a.hi,b.hi,c.hi)};
}
#endif
inline float reduce32(Vec low,Vec high) {
#if MANA_ENGINE_AVX512
    const __m512 c=_mm512_add_ps(low,high);
    __m128 a=_mm_add_ps(_mm512_castps512_ps128(c),_mm512_extractf32x4_ps(c,2));
    const __m128 b=_mm_add_ps(_mm512_extractf32x4_ps(c,1),_mm512_extractf32x4_ps(c,3));
#else
    const __m256 c=_mm256_add_ps(_mm256_add_ps(low.lo,high.lo),_mm256_add_ps(low.hi,high.hi));
    __m128 a=_mm256_castps256_ps128(c);
    const __m128 b=_mm256_extractf128_ps(c,1);
#endif
    a=_mm_add_ps(a,b);
    a=_mm_add_ps(a,_mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_add_ss(a,_mm_shuffle_ps(a,a,_MM_SHUFFLE(1,1,1,1))));
}
}
