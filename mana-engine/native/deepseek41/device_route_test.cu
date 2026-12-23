#include "device_route.h"
#include "pinning.h"
#include "ggml-cuda/common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#ifdef _WIN32
#include <malloc.h>
#endif
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(int argc,char**argv){try{
 ggml_tensor route_map_tensor{},node{};
 node.op=GGML_OP_MAP_CUSTOM3;node.src[0]=&route_map_tensor;
 ggml_set_name(&route_map_tensor,"mana_engine41.route_map.17");
 if(!mana_engine41_graph_route_node(&node))throw std::runtime_error("numbered expert route map not recognized");
 ggml_set_name(&route_map_tensor,"mana_engine41.route_other.17");
 if(mana_engine41_graph_route_node(&node))throw std::runtime_error("unrelated tensor recognized as expert route map");
#ifdef _WIN32
 _putenv_s("MANA_ENGINE41_DEMAND_AUDIT","1");
#else
 setenv("MANA_ENGINE41_DEMAND_AUDIT","1",1);
#endif
 constexpr int layers=3,experts=384,slots=190;const int count=argc>1?std::atoi(argv[1]):12;
 if(count!=6&&count!=12)throw std::runtime_error("test count must be 6 or 12");
 size_t stride[3]={1024,1536,2048};void*banks[3];
 size_t extent=layers*experts*3*2048+4096;char*host;
#ifdef _WIN32
 host=(char*)_aligned_malloc(extent,4096);
#else
 if(posix_memalign((void**)&host,4096,extent))throw std::bad_alloc();
#endif
 if(!host)throw std::bad_alloc();
 const char *error = nullptr;
 if(!mana_engine41_pin_host(host,extent,&error))throw std::runtime_error(error ? error : "host registration failed");
 std::vector<const void*> ptrs(layers*experts*3);for(size_t i=0;i<extent;++i)host[i]=(char)((i*13+i/2048*17)%251);
 for(size_t key=0;key<ptrs.size();++key)if(!mana_engine41_device_pointer(host+key*2048+32,&ptrs[key]))throw std::runtime_error("mapped pointer");
 for(int p=0;p<3;++p)check(cudaMalloc(&banks[p],slots*stride[p]));
 
 auto backend=ggml_backend_cuda_init(0);auto stream=((ggml_backend_cuda_context*)backend->context)->stream();
 int*di,*dm;check(cudaMalloc(&di,count*sizeof(int)));check(cudaMalloc(&dm,experts*sizeof(int)));
 ggml_tensor ids{},map{};ids.data=di;ids.ne[0]=count;ids.ne[1]=ids.ne[2]=ids.ne[3]=1;map.data=dm;
 std::vector<int> picks(count),mapping(experts);std::vector<char> actual(2048);
 auto*g=mana_engine41_device_create(ptrs.data(),layers,experts,slots,banks,stride);
 cudaGraph_t graphs[layers];cudaGraphExec_t execs[layers];
 for(int l=0;l<layers;++l){check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));mana_engine41_device_route(g,backend,&ids,&map,l);check(cudaStreamEndCapture(stream,&graphs[l]));check(cudaGraphInstantiate(&execs[l],graphs[l],0));}
 uint64_t hash=1469598103934665603ull;size_t bytes=0;for(int step=0;step<600;++step){int l=(step/3)%layers;
  for(int i=0;i<count;++i)picks[i]=(step*7+(i%9)*3)%experts;
  check(cudaMemcpyAsync(di,picks.data(),count*sizeof(int),cudaMemcpyHostToDevice,stream));check(cudaGraphLaunch(execs[l],stream));
  check(cudaMemcpyAsync(mapping.data(),dm,experts*sizeof(int),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
  std::vector<int32_t> mirror(layers*experts);mana_engine41_device_export(g,mirror.data(),mirror.size());
  for(auto x:mirror){hash^=uint64_t(x+1);hash*=1099511628211ull;}
  for(int e:picks){int slot=mapping[e];if(mirror[l*experts+e]!=slot)throw std::runtime_error("prefill mirror differs from GPU map");if(slot<0||slot>=slots)throw std::runtime_error("selected expert missing");
   for(int p=0;p<3;++p){check(cudaMemcpy(actual.data(),(char*)banks[p]+slot*stride[p],stride[p],cudaMemcpyDeviceToHost));
    if(memcmp(actual.data(),host+((l*experts+e)*3+p)*2048+32,stride[p]))throw std::runtime_error("wrong cached expert bytes");bytes+=stride[p];}}
 }
 uint64_t stats[4];mana_engine41_device_stats(g,stats);if(stats[0]!=600||stats[1]+stats[2]!=600*count||stats[3]!=stats[2]*(stride[0]+stride[1]+stride[2]))throw std::runtime_error("device counters");
 uint64_t demand[8];if(!mana_engine41_device_demand_stats(g,demand)||demand[0]!=600*std::min(count,9)||demand[1]||demand[6]!=stats[2])throw std::runtime_error("unique demand counters");
 printf("map checksum=%llu count=%d\n",(unsigned long long)hash,count);
 printf("600 CUDA graph replays, protected duplicate routes, %zu exact bytes, hits=%llu misses=%llu\n",bytes,(unsigned long long)stats[1],(unsigned long long)stats[2]);
 for(int l=0;l<layers;++l){check(cudaGraphExecDestroy(execs[l]));check(cudaGraphDestroy(graphs[l]));}
 mana_engine41_device_destroy(g);for(auto*b:banks)check(cudaFree(b));check(cudaFree(di));check(cudaFree(dm));check(cudaHostUnregister(host));
#ifdef _WIN32
 _aligned_free(host);
#else
 free(host);
#endif
 ggml_backend_free(backend);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
