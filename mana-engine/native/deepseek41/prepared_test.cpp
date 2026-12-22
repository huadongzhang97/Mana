#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "prepared.h"
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <stdexcept>
int main(){try{
    ggml_cpu_init();uint32_t seed=17;auto random=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};size_t exact=0;
    for(int n:{256,768,2304,5120})for(int row=0;row<128;++row){
        std::vector<block_iq1_s> w(n/256);std::vector<block_q8_K> q(n/256);
        std::vector<unsigned char> prepared(w.size()*mana_engine41_prepared_block_bytes());
        for(auto&b:w){b.d=row%7?ggml_fp32_to_fp16(.001f*(1+random()%100)):uint16_t(row%2?0x8001:1);for(auto&v:b.qs)v=(uint8_t)random();for(auto&v:b.qh)v=(uint16_t)random();}
        mana_engine41_prepare_iq1(prepared.data(),w.data(),w.size());
        for(int input=0;input<16;++input){
            for(auto&b:q){b.d=.003f*(1+random()%30);for(auto&v:b.qs)v=input==0?-128:input==1?127:input==2?0:(int8_t)random();
                for(int s=0;s<16;++s){int sum=0;for(int k=0;k<16;++k)sum+=b.qs[s*16+k];b.bsums[s]=(int16_t)sum;}}
            float reference,actual;ggml_get_type_traits_cpu(GGML_TYPE_IQ1_S)->vec_dot(n,&reference,0,w.data(),0,q.data(),0,1);
            mana_engine41_prepared_dot(n,&actual,prepared.data(),q.data());
            if(!std::isfinite(actual)||memcmp(&actual,&reference,sizeof(float)))throw std::runtime_error("prepared IQ1 dot differs");++exact;
        }
    }
    printf("%zu randomized dot outputs bitwise exact, including signed-byte endpoints and half subnormals\n",exact);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
