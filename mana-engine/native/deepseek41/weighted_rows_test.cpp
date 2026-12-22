#include "weighted_rows.h"
#include <random>
#include <vector>
#include <cmath>
#include <cstdio>
#include <stdexcept>
int main(){try{std::mt19937 rng(431);int cases=0;
 for(int groups:{1,2,3,7,36})for(int workers:{1,2,3,16,24,36,128,256})for(int tiles:{1,8,64,160})for(int repeat=0;repeat<20;++repeat){
  std::vector<double>w(groups),prefix(groups*tiles+1);double largest=0;
  for(int g=0;g<groups;++g){w[g]=(1+rng()%6)*(rng()%2?.56:1.);largest=std::max(largest,w[g]);for(int t=0;t<tiles;++t){int i=g*tiles+t;prefix[i+1]=prefix[i]+w[g];}}
  int last=0;double ideal=prefix.back()/workers;
  for(int rank=1;rank<=workers;++rank){int cut=mana_engine41_weighted_tile_boundary(w.data(),groups,tiles,workers,rank);
   if(cut<last||cut>groups*tiles)throw std::runtime_error("nonmonotonic/invalid weighted cut");
   if(std::abs(prefix[cut]-prefix[last]-ideal)>2*largest+1e-7)throw std::runtime_error("unbalanced estimated row work");last=cut;}
  if(last!=groups*tiles)throw std::runtime_error("missing row tiles");++cases;
 }
 printf("%d randomized weighted partitions cover all rows once, with bounded work imbalance\n",cases);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
