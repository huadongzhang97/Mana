#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace fixed_selector {
struct candidate { int layer; uint64_t bytes; };
struct result { size_t count=0; uint64_t bytes=0; };
// Identical ranked prefix and single-layer groups; only the union test differs.
inline result select(const std::vector<uint64_t>& layers,
 const std::vector<candidate>& ranked,uint64_t capacity,bool overlap) {
 if(layers.empty())throw std::runtime_error("empty geometry");
 const auto maximum=*std::max_element(layers.begin(),layers.end());
 if(maximum>capacity)throw std::runtime_error("layer exceeds arena");
 std::vector<uint64_t> local(layers.size(),0);result r;
 for(const auto& item:ranked) {
  if(item.layer<0||size_t(item.layer)>=layers.size()||
     item.bytes>layers[item.layer]-local[item.layer])throw std::runtime_error("invalid candidate");
  if(item.bytes>capacity-r.bytes)break;
  local[item.layer]+=item.bytes;auto held=r.bytes+item.bytes;
  bool feasible=held<=capacity-maximum;
  if(overlap){feasible=true;for(size_t l=0;l<layers.size();++l)
   if(layers[l]-local[l]>capacity-held){feasible=false;break;}}
  if(!feasible)break;
  ++r.count;r.bytes=held;
 }
 return r;
}
}

