#pragma once
#include <stdint.h>
#include <string.h>
#include <math.h>
// MANA_ENGINE GGUF extension: 128 verbatim E4M3 codes followed by their BF16 scale.
// This is a storage repacking of official block FP8, not a new quantizer.
static inline float mana_engine_e4m3_cpu(uint8_t q){
 unsigned e=(q>>3)&15,m=q&7,sign=(unsigned)(q&128)<<24,bits;float value;
 if(e==0){value=(float)m*(1.0f/512.0f);memcpy(&bits,&value,4);bits^=sign;}
 else if((q&127)==127)bits=0x7fc00000u|sign;
 else bits=sign|((e+120)<<23)|(m<<20);
 memcpy(&value,&bits,4);return value;
}
static inline float mana_engine_bf16_scale(const uint8_t*b){uint32_t bits=((uint32_t)b[0]|((uint32_t)b[1]<<8))<<16;float f;memcpy(&f,&bits,4);return f;}
static inline void mana_engine_dequant_fp8(const void* data,float*out,int64_t n){
 const uint8_t*in=(const uint8_t*)data;
 for(int64_t b=0;b<n/128;++b){const uint8_t*p=in+b*130;float s=mana_engine_bf16_scale(p+128);for(int j=0;j<128;++j)out[b*128+j]=mana_engine_e4m3_cpu(p[j])*s;}
}
static inline int mana_engine_validate_fp8(const void* data,size_t bytes){
 if(bytes%130)return 0;const uint8_t*p=(const uint8_t*)data;
 for(size_t at=0;at<bytes;at+=130){float s=mana_engine_bf16_scale(p+at+128);if(!isfinite(s)||s<=0)return 0;for(int j=0;j<128;++j)if((p[at+j]&127)==127)return 0;}return 1;
}
#ifdef __cplusplus
extern "C" {
#endif
void mana_engine_vec_dot_fp8_q8_0(int,float*,size_t,const void*,size_t,const void*,size_t,int);
#ifdef __cplusplus
}
#endif
