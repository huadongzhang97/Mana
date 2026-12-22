#pragma once
#include <cstddef>
#ifdef MANA_ENGINE41_PREPARED_AVAILABLE
size_t mana_engine41_prepared_block_bytes();
void mana_engine41_prepare_iq1(void*,const void*,size_t);
void mana_engine41_prepared_dot(int,float*,const void*,const void*);
#else
inline size_t mana_engine41_prepared_block_bytes(){return 0;}
inline void mana_engine41_prepare_iq1(void*,const void*,size_t){}
inline void mana_engine41_prepared_dot(int,float*,const void*,const void*){}
#endif
