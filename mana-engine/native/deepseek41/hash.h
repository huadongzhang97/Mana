#pragma once
#include <cstdint>
#include <cstddef>
namespace mana_engine41_cache_hash {
inline size_t value(uintptr_t source,uint64_t offset,size_t bytes){
    // Direct-I/O offsets and sizes are 4096-aligned. Mix their high bits into
    // low bits before MSVC unordered_map applies its power-of-two bucket mask.
    uint64_t x=offset^(uint64_t(source)*0x9e3779b97f4a7c15ull)^(uint64_t(bytes)*0xbf58476d1ce4e5b9ull);
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x=(x^(x>>27))*0x94d049bb133111ebull;
    return size_t(x^(x>>31));
}
}
