// Original GGUF bytes, F32 activations and CUDA-matching FMA lane order.
// GGML block layouts follow llama.cpp (MIT), see THIRD_PARTY_LICENSE.txt.
#include "../expert_simd.h"
using namespace expert_simd;
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

static float half(const uint8_t* p) {
    uint16_t v;
    memcpy(&v,p,sizeof(v));
#if defined(__F16C__) || (defined(_MSC_VER) && MANA_ENGINE_AVX512)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(v)));
#else
    // AVX2 and F16C are separate CPUID bits.
    const unsigned exp=(v>>10)&31, frac=v&1023;
    if(!exp) return (v&0x8000 ? -float(frac) : float(frac))*0x1p-24f;
    const uint32_t bits=((v&0x8000u)<<16) | ((exp==31?255:exp+112)<<23) | (frac<<13);
    float value;
    memcpy(&value,&bits,sizeof(value));
    return value;
#endif
}
#ifdef _MSC_VER
#define TM_ALWAYS_INLINE __forceinline
#else
#define TM_ALWAYS_INLINE inline __attribute__((always_inline))
#endif
template<int T> static TM_ALWAYS_INLINE Vec unpack16(__m128i bytes,float scale,float minimum) {
#if MANA_ENGINE_AVX512
    auto q=_mm512_cvtepu8_epi32(bytes);
    if constexpr(T==14) q=_mm512_sub_epi32(q,_mm512_set1_epi32(32));
    auto value=_mm512_mul_ps(_mm512_set1_ps(scale),_mm512_cvtepi32_ps(q));
    if constexpr(T!=14) value=_mm512_sub_ps(value,_mm512_set1_ps(minimum));
    return value;
#else
    auto convert=[=](__m128i b) {
        auto q=_mm256_cvtepu8_epi32(b);
        if constexpr(T==14) q=_mm256_sub_epi32(q,_mm256_set1_epi32(32));
        auto value=_mm256_mul_ps(_mm256_set1_ps(scale),_mm256_cvtepi32_ps(q));
        if constexpr(T!=14) value=_mm256_sub_ps(value,_mm256_set1_ps(minimum));
        return value;
    };
    return {convert(bytes),convert(_mm_srli_si128(bytes,8))};
#endif
}
template<int T> static TM_ALWAYS_INLINE Vec block16(const uint8_t* p,int g,int lane,float scale,float minimum) {
    const __m128i mask15=_mm_set1_epi8(15);
    if constexpr (T==12 || T==13) {
        __m128i q=_mm_loadu_si128((const __m128i*)(p+(T==12?16:48)+(g/2)*32+lane));
        if(g&1)q=_mm_srli_epi16(q,4);
        q=_mm_and_si128(q,mask15);
        if constexpr (T==13) {
            __m128i hi=_mm_loadu_si128((const __m128i*)(p+16+lane));
            hi=_mm_srl_epi16(hi,_mm_cvtsi32_si128(g));
            hi=_mm_slli_epi16(_mm_and_si128(hi,_mm_set1_epi8(1)),4);
            q=_mm_or_si128(q,hi);
        }
        return unpack16<T>(q,scale,minimum);
    } else {
        __m128i lo=_mm_loadu_si128((const __m128i*)(p+(g/4)*64+(g%2)*32+lane));
        if(g%4>=2)lo=_mm_srli_epi16(lo,4);
        lo=_mm_and_si128(lo,mask15);
        __m128i hi=_mm_loadu_si128((const __m128i*)(p+128+(g/4)*32+lane));
        hi=_mm_srl_epi16(hi,_mm_cvtsi32_si128((g%4)*2));
        hi=_mm_slli_epi16(_mm_and_si128(hi,_mm_set1_epi8(3)),4);
        return unpack16<T>(_mm_or_si128(lo,hi),scale,minimum);
    }
}
template<int T> static float dot(const uint8_t* w,const float* x,int columns) {
    Vec low[4],high[4];
    for(int j=0;j<4;j++)low[j]=high[j]=zero();
    constexpr int bytes=T==12?144:T==13?176:210;
    for(int c=0;c<columns;c+=256){
        const uint8_t* p=w+(c/256)*bytes;
        const float d=half(p+(T==14?208:0)),dm=T==14?0:half(p+2);
        for(int part=0;part<2;part++)for(int j=0;j<4;j++) {
            const int g=part*4+j,offset=c+g*32;
            float sc0,sc1,mn=0;
            if constexpr(T==12||T==13){
                const uint8_t* s=p+4;
                const int sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
                const int mi=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
                sc0=sc1=d*sc;mn=dm*mi;
            }else{
                sc0=d*((const int8_t*)(p+192))[g*2];sc1=d*((const int8_t*)(p+192))[g*2+1];
            }
            low[j]=madd(block16<T>(p,g,0,sc0,mn),load(x+offset),low[j]);
            high[j]=madd(block16<T>(p,g,16,sc1,mn),load(x+offset+16),high[j]);
        }
    }
    float s[4];
    for(int j=0;j<4;j++)s[j]=reduce32(low[j],high[j]);
    return (s[0]+s[2])+(s[1]+s[3]);
}

template<int T> static void dot_pair(const uint8_t* w0,const uint8_t* w1,const float* x,int columns,float* y0,float* y1) {
    Vec low[2][4],high[2][4];
    for(int r=0;r<2;r++)for(int j=0;j<4;j++)low[r][j]=high[r][j]=zero();
    constexpr int bytes=T==12?144:T==13?176:210;
    for(int c=0;c<columns;c+=256){
        const uint8_t* block[2]={w0+(c/256)*bytes,w1+(c/256)*bytes};
        float d[2],dm[2];
        for(int r=0;r<2;r++){d[r]=half(block[r]+(T==14?208:0));dm[r]=T==14?0:half(block[r]+2);}
        for(int part=0;part<2;part++)for(int j=0;j<4;j++) {
            const int g=part*4+j,offset=c+g*32;
            const Vec x0=load(x+offset),x1=load(x+offset+16);
            for(int r=0;r<2;r++) {
                const uint8_t* p=block[r];float sc0,sc1,mn=0;
                if constexpr(T==12||T==13){
                    const uint8_t* scale=p+4;
                    const int sc=g<4?scale[g]&63:(scale[g+4]&15)|((scale[g-4]>>6)<<4);
                    const int mi=g<4?scale[g+4]&63:(scale[g+4]>>4)|((scale[g]>>6)<<4);
                    sc0=sc1=d[r]*sc;mn=dm[r]*mi;
                }else{
                    sc0=d[r]*((const int8_t*)(p+192))[g*2];sc1=d[r]*((const int8_t*)(p+192))[g*2+1];
                }
                low[r][j]=madd(block16<T>(p,g,0,sc0,mn),x0,low[r][j]);
                high[r][j]=madd(block16<T>(p,g,16,sc1,mn),x1,high[r][j]);
            }
        }
    }
    for(int r=0;r<2;r++) {
        float sums[4];for(int j=0;j<4;j++)sums[j]=reduce32(low[r][j],high[r][j]);
        *(r?y1:y0)=(sums[0]+sums[2])+(sums[1]+sums[3]);
    }
}

API int tm_cpu_supported() { return expert_simd::supported(); }
API int tm_cpu_ffn_abi() { return 1; }
API int tm_cpu_ffn(const uint64_t* bases,const float* x,float* out,int experts,
                  int hidden,int middle,int down_type,int threads) {
    if(!bases||!x||!out||experts<1||experts>8||hidden<=0||middle<=0||
       hidden%256||middle%256||threads<1||threads>256||
       (down_type!=12&&down_type!=13&&down_type!=14))return 1;
    for(int e=0;e<experts;e++)if(!bases[e])return 1;
    try {
        const size_t gate_stride=(size_t)hidden/256*144;
        const size_t down_stride=(size_t)middle/256*(down_type==12?144:down_type==13?176:210);
        const size_t gate_bytes=gate_stride*middle;
        thread_local std::vector<float> scratch;scratch.resize((size_t)experts*middle);
        float* act=scratch.data();
        #pragma omp parallel num_threads(threads)
        {
            #pragma omp for schedule(static)
            for(int i=0;i<experts*middle;i++) {
                const int e=i/middle,r=i%middle;
                const uint8_t* base=(const uint8_t*)bases[e]+r*gate_stride;
                float g,u;dot_pair<12>(base,base+gate_bytes,x,hidden,&g,&u);
                act[i]=(g/(1.f+std::exp(-g)))*u;
            }
            #pragma omp for schedule(static)
            for(int i=0;i<experts*hidden;i++) {
                const int e=i/hidden,r=i%hidden;
                const uint8_t* w=(const uint8_t*)bases[e]+2*gate_bytes+r*down_stride;
                const float* v=act+(size_t)e*middle;
                out[i]=down_type==12?dot<12>(w,v,middle):
                       down_type==13?dot<13>(w,v,middle):dot<14>(w,v,middle);
            }
        }
        return 0;
    } catch(...) { return 2; }
}
