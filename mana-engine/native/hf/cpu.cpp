// Original HF MXFP4/E8M0 and block-FP8 experts: bounded CPU FFN execution.
#include "../expert_simd.h"
using namespace expert_simd;
#include <stdint.h>
#include <cmath>
#include <cstring>
#include <vector>
#include <new>
#include <omp.h>
#ifdef _WIN32
#include <intrin.h>
#define API extern "C" __declspec(dllexport)
#else
#include <cpuid.h>
#define API extern "C"
#endif

static inline float float_bits(uint32_t bits) { float x;std::memcpy(&x,&bits,4);return x; }
static inline uint32_t bits_float(float x) { uint32_t bits;std::memcpy(&bits,&x,4);return bits; }
static inline float from_bf16(uint16_t x) { return float_bits(uint32_t(x)<<16); }
static inline uint16_t to_bf16(float x) {
    const uint32_t bits=bits_float(x);
    if((bits&0x7fffffffu)>0x7f800000u)return uint16_t((bits>>16)|0x0040u);
    return uint16_t((bits+0x7fffu+((bits>>16)&1u))>>16);
}
static inline float rounded(float x) { return from_bf16(to_bf16(x)); }
static inline float e8m0(uint8_t exponent) {
    return exponent==255 ? NAN : float_bits(exponent ? uint32_t(exponent)<<23 : 0x00400000u);
}
#if MANA_ENGINE_AVX512
static inline __m512 round_bf16(__m512 x) {
    const __m512i bits=_mm512_castps_si512(x);
    const __m512i bias=_mm512_add_epi32(_mm512_set1_epi32(0x7fff),
        _mm512_and_si512(_mm512_srli_epi32(bits,16),_mm512_set1_epi32(1)));
    const __mmask16 nan=_mm512_cmp_epu32_mask(_mm512_and_si512(bits,_mm512_set1_epi32(0x7fffffff)),
        _mm512_set1_epi32(0x7f800000),_MM_CMPINT_GT);
    __m512i result=_mm512_and_si512(_mm512_add_epi32(bits,bias),_mm512_set1_epi32(0xffff0000));
    result=_mm512_mask_mov_epi32(result,nan,_mm512_or_si512(bits,_mm512_set1_epi32(0x00400000)));
    return _mm512_castsi512_ps(result);
}
static inline __m512 fp8_values(const uint8_t* data) {
    const __m512i bits=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)data));
    const __m512i magnitude=_mm512_and_si512(bits,_mm512_set1_epi32(127));
    const __m512i sign=_mm512_slli_epi32(_mm512_and_si512(bits,_mm512_set1_epi32(128)),24);
    // E4M3 normal exponent and mantissa are contiguous in the F32 encoding.
    // Zero/subnormal codes and the reserved NaN code retain their exact cases.
    __m512 value=_mm512_castsi512_ps(_mm512_add_epi32(
        _mm512_slli_epi32(magnitude,20),_mm512_set1_epi32(0x3c000000)));
    value=_mm512_mask_mov_ps(value,_mm512_cmp_epu32_mask(magnitude,_mm512_set1_epi32(8),_MM_CMPINT_LT),
        _mm512_mul_ps(_mm512_cvtepi32_ps(magnitude),_mm512_set1_ps(1.f/512.f)));
    value=_mm512_mask_mov_ps(value,_mm512_cmpeq_epi32_mask(magnitude,_mm512_set1_epi32(127)),_mm512_set1_ps(NAN));
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(value),sign));
}
static inline Vec dequant8(const uint8_t* w,float scale) {
    return round_bf16(_mm512_mul_ps(fp8_values(w),_mm512_set1_ps(scale)));
}
static inline Vec fp4_table(uint8_t exponent) {
    const Vec levels=_mm512_setr_ps(0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,
                                    -0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f);
    return _mm512_mul_ps(levels,_mm512_set1_ps(e8m0(exponent)));
}
static inline Vec lookup4(__m128i codes,Vec table) {
    return _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(codes),table);
}
#else
static inline __m256 round_bf16(__m256 x) {
    const __m256i bits=_mm256_castps_si256(x);
    const __m256i bias=_mm256_add_epi32(_mm256_set1_epi32(0x7fff),
        _mm256_and_si256(_mm256_srli_epi32(bits,16),_mm256_set1_epi32(1)));
    const __m256i nan=_mm256_cmpgt_epi32(_mm256_and_si256(bits,_mm256_set1_epi32(0x7fffffff)),
                                         _mm256_set1_epi32(0x7f800000));
    const __m256i r=_mm256_and_si256(_mm256_add_epi32(bits,bias),_mm256_set1_epi32(0xffff0000));
    return _mm256_castsi256_ps(_mm256_blendv_epi8(r,
        _mm256_or_si256(bits,_mm256_set1_epi32(0x00400000)),nan));
}
static inline __m256 fp8_values(const uint8_t* data) {
    const __m256i bits=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)data));
    const __m256i m=_mm256_and_si256(bits,_mm256_set1_epi32(127));
    const __m256i sign=_mm256_slli_epi32(_mm256_and_si256(bits,_mm256_set1_epi32(128)),24);
    __m256 v=_mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(m,20),_mm256_set1_epi32(0x3c000000)));
    v=_mm256_blendv_ps(v,_mm256_mul_ps(_mm256_cvtepi32_ps(m),_mm256_set1_ps(1.f/512.f)),
                       _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(8),m)));
    v=_mm256_blendv_ps(v,_mm256_set1_ps(NAN),
                       _mm256_castsi256_ps(_mm256_cmpeq_epi32(m,_mm256_set1_epi32(127))));
    return _mm256_or_ps(v,_mm256_castsi256_ps(sign));
}
static inline Vec dequant8(const uint8_t* w,float scale) {
    const __m256 f=_mm256_set1_ps(scale);
    return {round_bf16(_mm256_mul_ps(fp8_values(w),f)),
            round_bf16(_mm256_mul_ps(fp8_values(w+8),f))};
}
// AVX2 permutes eight magnitudes. Apply the sign bit separately, including -0.
static inline __m256 fp4_table(uint8_t exponent) {
    return _mm256_mul_ps(_mm256_setr_ps(0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f),
                         _mm256_set1_ps(e8m0(exponent)));
}
static inline __m256 lookup8(__m128i bytes,__m256 table) {
    const __m256i codes=_mm256_cvtepu8_epi32(bytes);
    const auto sign=_mm256_slli_epi32(_mm256_and_si256(codes,_mm256_set1_epi32(8)),28);
    return _mm256_xor_ps(_mm256_permutevar8x32_ps(table,codes),_mm256_castsi256_ps(sign));
}
static inline Vec lookup4(__m128i codes,__m256 table) {
    return {lookup8(codes,table),lookup8(_mm_srli_si128(codes,8),table)};
}
#endif

struct Matrix { const uint8_t* weight;const void* scale;const uint16_t* bias;int rows,columns,bits; };
// Decode one block for all rows in a tile. Fixed tiles specialize decode and
// EAGLE, while the prefill tail uses its actual row count.
template<int Rows=0> static inline void projection_rows(const Matrix& matrix,int row,const float* x,
        int stride,int count,float* result) {
    if constexpr (Rows) count=Rows;
    Vec a[Rows ? Rows : 4],b[Rows ? Rows : 4];
    for(int i=0;i<count;++i)a[i]=b[i]=zero();
    const int columns=matrix.columns;
    for(int col=0;col<columns;col+=32) {
        Vec w0,w1;
        if(matrix.bits==4) {
            const uint8_t* weight=matrix.weight+(int64_t)row*(columns/2)+col/2;
            const uint8_t exponent=((const uint8_t*)matrix.scale)[(int64_t)row*(columns/32)+col/32];
            const __m128i packed=_mm_loadu_si128((const __m128i*)weight);
            const __m128i mask=_mm_set1_epi8(15);
            const __m128i lo=_mm_and_si128(packed,mask);
            const __m128i hi=_mm_and_si128(_mm_srli_epi16(packed,4),mask);
            const auto table=fp4_table(exponent);
            w0=lookup4(_mm_unpacklo_epi8(lo,hi),table);
            w1=lookup4(_mm_unpackhi_epi8(lo,hi),table);
        } else {
            const uint8_t* weight=matrix.weight+(int64_t)row*columns+col;
            const float scale=((const float*)matrix.scale)[(int64_t)(row/128)*((columns+127)/128)+col/128];
            w0=dequant8(weight,scale);
            w1=dequant8(weight+16,scale);
        }
        for(int i=0;i<count;++i) {
            const float* value=x+(int64_t)i*stride+col;
            a[i]=madd(w0,load(value),a[i]);
            b[i]=madd(w1,load(value+16),b[i]);
        }
    }
    for(int i=0;i<count;++i) {
        float value=rounded(reduce32(a[i],b[i]));
        if(matrix.bias)value=rounded(value+from_bf16(matrix.bias[row]));
        result[i]=value;
    }
}
static inline float projection(const Matrix& matrix,int row,const float* x) {
    float value;
    projection_rows<1>(matrix,row,x,0,1,&value);
    return value;
}
static inline float activation(float gate,float up,int architecture,float limit) {
    if(architecture!=1) {
        // std::fmin/fmax would suppress NaNs, unlike torch.clamp.
        if(gate>limit)gate=limit;
        if(up>limit)up=limit;
        if(up < -limit)up=-limit;
    }
    if(architecture==0) {
        const float alpha_gate=rounded(gate*1.702f);
        const float sigmoid=rounded(1.f/(1.f+std::exp(-alpha_gate)));
        return rounded(rounded(gate*sigmoid)*rounded(up+1.f));
    }
    const float silu=rounded(gate/(1.f+std::exp(-gate)));
    return rounded(silu*up);
}
API int hf_cpu_abi() { return 1; }
API int hf_cpu_supported() { return expert_simd::supported(); }
// table contains [expert][gate,up,down][weight,scale,bias] pointers. For GPT
// gate and up refer to the same interleaved matrix, without copying its rows.
API int hf_cpu_ffn(const uint64_t* table,const uint16_t* input,uint16_t* output,
        int experts,int hidden,int intermediate,int bits,int architecture,float limit,int threads) {
    if(!table||!input||!output||experts<1||experts>16||hidden<=0||intermediate<=0
            ||hidden%32||intermediate%32||(bits!=4&&bits!=8)||architecture<0||architecture>2
            ||threads<1||threads>256||!std::isfinite(limit)||limit<=0)return 1;
    try {
        thread_local std::vector<float> x,activated;
        x.resize(hidden);activated.resize((size_t)experts*intermediate);
        for(int col=0;col<hidden;col++)x[col]=from_bf16(input[col]);
        Matrix matrices[16][3];
        for(int expert=0;expert<experts;expert++)for(int part=0;part<3;part++) {
            const uint64_t* pointers=table+expert*9+part*3;
            if(!pointers[0]||!pointers[1])return 1;
            matrices[expert][part]={reinterpret_cast<const uint8_t*>(pointers[0]),
                reinterpret_cast<const void*>(pointers[1]),reinterpret_cast<const uint16_t*>(pointers[2]),
                part==2?hidden:(architecture==0?2*intermediate:intermediate),
                part==2?intermediate:hidden,bits};
        }
        const float* xv=x.data();float* act=activated.data();
        #pragma omp parallel num_threads(threads)
        {
            #pragma omp for schedule(static)
            for(int index=0;index<experts*intermediate;index++) {
                const int expert=index/intermediate,row=index%intermediate;
                const float gate=projection(matrices[expert][0],architecture==0?2*row:row,xv);
                const float up=projection(matrices[expert][1],architecture==0?2*row+1:row,xv);
                act[index]=activation(gate,up,architecture,limit);
            }
            #pragma omp for schedule(static)
            for(int index=0;index<experts*hidden;index++) {
                const int expert=index/hidden,row=index%hidden;
                output[index]=to_bf16(projection(matrices[expert][2],row,act+(size_t)expert*intermediate));
            }
        }
    } catch(const std::bad_alloc&) { return 2; }
      catch(...) { return 3; }
    return 0;
}
// A single original encoded expert over multiple selected prefill rows. This
// is additive ABI: decoding's hf_cpu_ffn and its dispatch are unchanged.
API int hf_cpu_ffn_rows(const uint64_t* table,const uint16_t* input,uint16_t* output,
        int rows,int hidden,int intermediate,int bits,int architecture,float limit,int threads) {
    if(!table||!input||!output||rows<1||rows>1024||hidden<=0||intermediate<=0
            ||hidden%32||intermediate%32||(bits!=4&&bits!=8)||architecture<0||architecture>2
            ||(int64_t)rows*hidden>=INT32_MAX||(int64_t)rows*intermediate>=INT32_MAX
            ||threads<1||threads>256||!std::isfinite(limit)||limit<=0)return 1;
    try {
        thread_local std::vector<float> x,activated;
        x.resize((size_t)rows*hidden);activated.resize((size_t)rows*intermediate);
        for(size_t col=0;col<x.size();col++)x[col]=from_bf16(input[col]);
        Matrix matrices[3];
        for(int part=0;part<3;part++) {
            const uint64_t* pointers=table+part*3;
            if(!pointers[0]||!pointers[1])return 1;
            matrices[part]={reinterpret_cast<const uint8_t*>(pointers[0]),
                reinterpret_cast<const void*>(pointers[1]),reinterpret_cast<const uint16_t*>(pointers[2]),
                part==2?hidden:(architecture==0?2*intermediate:intermediate),
                part==2?intermediate:hidden,bits};
        }
        const int tiles=(rows+3)/4;
        const float* xv=x.data();float* act=activated.data();
        #pragma omp parallel num_threads(threads)
        {
            #pragma omp for schedule(static)
            for(int index=0;index<tiles*intermediate;index++) {
                const int tile=index/intermediate,row=index%intermediate,begin=tile*4;
                const int count=rows-begin<4?rows-begin:4;
                float gate[4],up[4];
                projection_rows(matrices[0],architecture==0?2*row:row,
                    xv+(int64_t)begin*hidden,hidden,count,gate);
                projection_rows(matrices[1],architecture==0?2*row+1:row,
                    xv+(int64_t)begin*hidden,hidden,count,up);
                for(int input=0;input<count;input++)
                    act[(int64_t)(begin+input)*intermediate+row]=activation(gate[input],up[input],architecture,limit);
            }
            #pragma omp for schedule(static)
            for(int index=0;index<tiles*hidden;index++) {
                const int tile=index/hidden,row=index%hidden,begin=tile*4;
                const int count=rows-begin<4?rows-begin:4;
                float value[4];
                projection_rows(matrices[2],row,act+(int64_t)begin*intermediate,intermediate,count,value);
                for(int input=0;input<count;input++)output[(int64_t)(begin+input)*hidden+row]=to_bf16(value[input]);
            }
        }
    } catch(const std::bad_alloc&) { return 2; }
      catch(...) { return 3; }
    return 0;
}
// Projection-only ABI exists for independent lane-order / encoding validation.
API int hf_cpu_gemv(const void* weight,const void* scale,const void* input,void* output,
        int rows,int columns,int bits,int threads) {
    if(!weight||!scale||!input||!output||rows<1||columns<1||columns%32||(bits!=4&&bits!=8)
            ||threads<1||threads>256)return 1;
    try {
        std::vector<float> x(columns);
        for(int col=0;col<columns;col++)x[col]=from_bf16(((const uint16_t*)input)[col]);
        const Matrix matrix={(const uint8_t*)weight,scale,nullptr,rows,columns,bits};
        #pragma omp parallel for num_threads(threads) schedule(static)
        for(int row=0;row<rows;row++)((uint16_t*)output)[row]=to_bf16(projection(matrix,row,x.data()));
    } catch(...) { return 2; }
    return 0;
}
