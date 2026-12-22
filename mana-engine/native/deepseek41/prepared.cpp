// Exact execution layout derived from pinned llama.cpp IQ1_S (MIT).
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml.h"
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#include <cstring>
#include <cstdlib>
#include "prepared.h"

// Experimental lossless execution layouts, not new model quantizations.
struct prepared_iq1 {
    uint8_t codes[64];
    uint16_t d;
    int8_t scale[8];
};
static_assert(sizeof(prepared_iq1) == 74);
void prepare_iq1(const block_iq1_s* x, prepared_iq1* dst, size_t count) {
    for(size_t i=0;i<count;++i) {
        auto& z=dst[i]; z.d=x[i].d;
        int8_t codes[256];
        for(int ib=0;ib<8;++ib) {
#ifdef MANA_ENGINE41_USE_VNNI
            uint32_t low;memcpy(&low,x[i].qs+ib*4,4);
            uint64_t packed=_pdep_u64(low,0x00ff00ff00ff00ffULL)|_pdep_u64(x[i].qh[ib],0x700070007000700ULL);
            uint16_t indexes[4];memcpy(indexes,&packed,sizeof(indexes));
#else
            uint16_t indexes[4];
            for(int k=0;k<4;++k)
                indexes[k]=x[i].qs[ib*4+k] | (((x[i].qh[ib]>>(3*k))&7)<<8);
#endif
            for(int k=0;k<4;++k)memcpy(codes+ib*32+k*8,&iq1s_grid[indexes[k]],8);
            z.scale[ib]=(int8_t)((2*((x[i].qh[ib]>>12)&7)+1)*(x[i].qh[ib]&0x8000?-1:1));
        }
        for(int g=0;g<4;++g)for(int j=0;j<16;++j) {
            unsigned v=0;for(int k=0;k<4;++k)v|=unsigned(codes[g*64+j+k*16]+1)<<(2*k);
            z.codes[g*16+j]=(uint8_t)v;
        }
    }
}
inline void prepared_dot(int n,float*s,const prepared_iq1*x,const block_q8_K*y) {
    __m256 accum=_mm256_setzero_ps();float correction=0;
#ifdef MANA_ENGINE41_USE_VNNI
    const __m512i zero=_mm512_setzero_si512();
    const __m512i shifts=_mm512_set_epi32(6,6,6,6,4,4,4,4,2,2,2,2,0,0,0,0);
#endif
    for(int i=0;i<n/256;++i) {
#ifdef MANA_ENGINE41_USE_VNNI
        __m512i sums=_mm512_setzero_si512();int shift=0;
        for(int ib=0;ib<8;ib+=2) {
            auto packed=_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)(x[i].codes+ib*8)));
            __m512i codes=_mm512_sub_epi8(_mm512_and_si512(_mm512_srlv_epi32(packed,shifts),_mm512_set1_epi8(3)),_mm512_set1_epi8(1));
            const int s1=x[i].scale[ib],s2=x[i].scale[ib+1];
            __m512i scales=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8((char)std::abs(s1))),_mm256_set1_epi8((char)std::abs(s2)),1);
            __m512i q=_mm512_loadu_si512((const void*)(y[i].qs+ib*32));
            __m512i magnitude=_mm512_maskz_mov_epi8(_mm512_cmpneq_epi8_mask(codes,zero),scales);
            __m512i signed_q=_mm512_mask_sub_epi8(q,_mm512_cmplt_epi8_mask(codes,zero),zero,q);
            sums=_mm512_dpbusd_epi32(sums,magnitude,signed_q);
            shift+=(y[i].bsums[2*ib]+y[i].bsums[2*ib+1])*s1+(y[i].bsums[2*ib+2]+y[i].bsums[2*ib+3])*s2;
        }
        __m256i folded=_mm256_add_epi32(_mm512_castsi512_si256(sums),_mm512_extracti64x4_epi64(sums,1));
        float d=y[i].d*_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x[i].d)));
#else
        // Each 16-byte tile encodes two 32-lane groups. Decode the lower
        // and upper halves separately, keeping GGML's eight integer sums.
        __m256i folded=_mm256_setzero_si256();
        int shift=0;
        for(int ib=0;ib<8;++ib) {
            const auto packed=_mm256_broadcastsi128_si256(
                _mm_loadu_si128((const __m128i*)(x[i].codes+(ib/2)*16)));
            const int bit=(ib&1)*4;
            const auto shifts=_mm256_set_m128i(_mm_set1_epi32(bit+2),_mm_set1_epi32(bit));
            const auto codes=_mm256_sub_epi8(_mm256_and_si256(
                _mm256_srlv_epi32(packed,shifts),_mm256_set1_epi8(3)),_mm256_set1_epi8(1));
            const auto q=_mm256_loadu_si256((const __m256i*)(y[i].qs+ib*32));
            // Byte sign application preserves the reference's -128 behavior.
            const auto pairs=_mm256_maddubs_epi16(_mm256_abs_epi8(codes),_mm256_sign_epi8(q,codes));
            const int sc=x[i].scale[ib];
            folded=_mm256_add_epi32(folded,_mm256_madd_epi16(pairs,_mm256_set1_epi16(std::abs(sc))));
            shift+=(y[i].bsums[2*ib]+y[i].bsums[2*ib+1])*sc;
        }
        float d=y[i].d*ggml_fp16_to_fp32(x[i].d);
#endif
        accum=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(folded),accum);correction+=d*shift;
    }
    __m128 sum=_mm_add_ps(_mm256_extractf128_ps(accum,1),_mm256_castps256_ps128(accum));sum=_mm_add_ps(sum,_mm_movehl_ps(sum,sum));sum=_mm_add_ss(sum,_mm_movehdup_ps(sum));
    *s=_mm_cvtss_f32(sum)+IQ1S_DELTA*correction;
}

size_t mana_engine41_prepared_block_bytes(){return sizeof(prepared_iq1);}
void mana_engine41_prepare_iq1(void*dst,const void*src,size_t blocks){prepare_iq1((const block_iq1_s*)src,(prepared_iq1*)dst,blocks);}
void mana_engine41_prepared_dot(int n,float*out,const void*w,const void*q){prepared_dot(n,out,(const prepared_iq1*)w,(const block_q8_K*)q);}
