#include "device_route.h"
#include "hybrid.h"
#include "ggml-cuda/common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <cstdio>
#include <cstring>
extern "C" void mana_engine41_hybrid_end(const ggml_tensor*,ggml_tensor*,void*);
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void calculate(void*opaque){auto*b=(mana_engine41_hybrid_mailbox*)opaque;auto*c=b->selection;
 std::fill(b->positions,b->positions+MANA_ENGINE41_BATCH_POSITIONS,-1);
 for(int k=0;k<c->count;++k){b->positions[k]=c->positions[k];for(int i=0;i<b->hidden;++i)b->output[k*b->hidden+i]=b->input[(c->positions[k]/6)*b->hidden+i]+c->ids[k]*0.125f;}}
size_t exercise_batch(int tokens,int shared){
 constexpr int experts=384,slots=47,hidden=256;const int count=tokens*6;
 const int rank_stride=hidden+8,token_stride=rank_stride*6+13;
 size_t strides[3]={1024,1536,2048};void*banks[3];char*host;
 check(cudaHostAlloc((void**)&host,experts*3*2048,cudaHostAllocMapped));std::vector<const void*> pointers(experts*3);
 for(int i=0;i<experts*3*2048;++i)host[i]=(char)((i*29+i/2048*3)%251);
 for(int k=0;k<experts*3;++k)if(!mana_engine41_device_pointer(host+k*2048,&pointers[k]))throw std::runtime_error("batch mapped expert");
 for(int p=0;p<3;++p){check(cudaMalloc(&banks[p],(slots+1)*strides[p]));check(cudaMemset(banks[p],0,(slots+1)*strides[p]));}
 auto backend=ggml_backend_cuda_init(0);auto stream=((ggml_backend_cuda_context*)backend->context)->stream();
 mana_engine41_hybrid_mailbox box{};box.hidden=hidden;box.owner=&box;box.compute=calculate;box.device_dispatch=true;mana_engine41_hybrid_register(0,&box);
 int*di,*dm;float*dx,*dy;check(cudaMalloc(&di,count*4));check(cudaMalloc(&dm,experts*4));check(cudaMalloc(&dx,tokens*hidden*4));check(cudaMalloc(&dy,tokens*token_stride*4));
 ggml_tensor ids{},map{},x{},y{},down{};ids.data=di;ids.ne[0]=count;ids.ne[1]=ids.ne[2]=ids.ne[3]=1;map.data=dm;
 x.data=dx;x.type=GGML_TYPE_F32;x.ne[0]=hidden;x.ne[1]=1;x.ne[2]=tokens;x.ne[3]=1;x.nb[0]=4;x.nb[1]=x.nb[2]=hidden*4;x.nb[3]=tokens*hidden*4;
 y.data=dy;y.ne[2]=tokens;y.nb[1]=rank_stride*4;y.nb[2]=token_stride*4;snprintf(down.name,sizeof(down.name),"moe_cache.blk.0.ffn_down_exps.weight");
 auto*g=mana_engine41_device_create(pointers.data(),1,experts,slots,banks,strides);
 check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
 mana_engine41_device_route(g,backend,&ids,&map,0,&x,0,500000,shared==6?6:2,false);mana_engine41_hybrid_end(&down,&y,stream);
 cudaGraph_t graph;check(cudaStreamEndCapture(stream,&graph));cudaGraphExec_t exec;check(cudaGraphInstantiate(&exec,graph,0));
 std::vector<int> picks(count),mapping(experts);std::vector<float> input(tokens*hidden),output(tokens*token_stride),expected(output.size());std::vector<char> actual(2048);size_t exact=0;
 for(int step=0;step<100;++step){
  for(int t=0;t<tokens;++t){for(int r=0;r<6;++r)picks[t*6+r]=(step*37+r+(r<shared?0:t*6))%experts;for(int i=0;i<hidden;++i)input[t*hidden+i]=t*8+i*.03125f+step*.5f;}
  std::fill(expected.begin(),expected.end(),-13.0f);
  check(cudaMemcpyAsync(di,picks.data(),count*4,cudaMemcpyHostToDevice,stream));check(cudaMemcpyAsync(dx,input.data(),input.size()*4,cudaMemcpyHostToDevice,stream));check(cudaMemcpyAsync(dy,expected.data(),expected.size()*4,cudaMemcpyHostToDevice,stream));
  if(step==0){mana_engine41_device_route(g,backend,&ids,&map,0,&x,0,500000,shared==6?6:2,false);mana_engine41_hybrid_end(&down,&y,stream);}else check(cudaGraphLaunch(exec,stream));check(cudaMemcpyAsync(output.data(),dy,output.size()*4,cudaMemcpyDeviceToHost,stream));check(cudaMemcpyAsync(mapping.data(),dm,experts*4,cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));mana_engine41_feedback_poll();
  int cpu=0;for(int k=0;k<count;++k){int e=picks[k],slot=mapping[e],t=k/6,r=k%6;if(slot==slots){++cpu;for(int i=0;i<hidden;++i)expected[t*token_stride+r*rank_stride+i]=input[t*hidden+i]+e*.125f;}
   else{if(slot<0||slot>=slots)throw std::runtime_error("batch missing GPU expert");for(int p=0;p<3;++p){check(cudaMemcpy(actual.data(),(char*)banks[p]+slot*strides[p],strides[p],cudaMemcpyDeviceToHost));if(memcmp(actual.data(),host+(e*3+p)*2048,strides[p]))throw std::runtime_error("batch GPU bytes");}}
  }
  if(cpu!=box.selection->count||box.selection->tokens!=tokens)throw std::runtime_error("batch selection coverage");
  for(size_t i=0;i<output.size();++i){if(output[i]!=expected[i])throw std::runtime_error("batch token/rank merge or padding");++exact;}
 }
 uint64_t feedback[3];double times[6];mana_engine41_feedback_stats(feedback,times);
 if(feedback[1])throw std::runtime_error("feedback event timing failed");
 if(std::getenv("MANA_ENGINE41_JOINT_FEEDBACK")&&std::atoi(std::getenv("MANA_ENGINE41_JOINT_FEEDBACK"))>0&&feedback[0]!=100)throw std::runtime_error("feedback did not observe every graph replay");
 check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));mana_engine41_hybrid_destroy();mana_engine41_device_destroy(g);for(auto*b:banks)check(cudaFree(b));check(cudaFree(di));check(cudaFree(dm));check(cudaFree(dx));check(cudaFree(dy));check(cudaFreeHost(host));ggml_backend_free(backend);return exact;
}
int main(){try{
 constexpr int experts=384,slots=190,count=6,hidden=256;size_t stride[3]={1024,1536,2048};void*banks[3];
 char*host;check(cudaHostAlloc((void**)&host,experts*3*2048,cudaHostAllocMapped));std::vector<const void*> pointers(experts*3);
 for(int i=0;i<experts*3*2048;++i)host[i]=(char)((i*17+i/2048*3)%251);
 for(int k=0;k<experts*3;++k)if(!mana_engine41_device_pointer(host+k*2048,&pointers[k]))throw std::runtime_error("mapped expert pointer");
 for(int p=0;p<3;++p){check(cudaMalloc(&banks[p],(slots+1)*stride[p]));check(cudaMemset(banks[p],0,(slots+1)*stride[p]));}
 auto backend=ggml_backend_cuda_init(0);auto stream=((ggml_backend_cuda_context*)backend->context)->stream();
 mana_engine41_hybrid_mailbox box{};box.hidden=hidden;box.owner=&box;box.compute=calculate;mana_engine41_hybrid_register(0,&box);
 int*di,*dm;float*dx,*dy;check(cudaMalloc(&di,count*sizeof(int)));check(cudaMalloc(&dm,experts*sizeof(int)));check(cudaMalloc(&dx,hidden*sizeof(float)));check(cudaMalloc(&dy,count*hidden*sizeof(float)));
 ggml_tensor ids{},map{},x{},y{},down{};ids.data=di;ids.ne[0]=count;ids.ne[1]=ids.ne[2]=ids.ne[3]=1;map.data=dm;x.data=dx;x.type=GGML_TYPE_F32;x.ne[0]=hidden;x.ne[1]=x.ne[2]=x.ne[3]=y.ne[2]=1;x.nb[0]=4;x.nb[1]=x.nb[2]=x.nb[3]=hidden*4;y.data=dy;y.nb[1]=hidden*sizeof(float);snprintf(down.name,sizeof(down.name),"moe_cache.blk.0.ffn_down_exps.weight");
 std::vector<float> input(hidden),output(count*hidden);std::vector<int> picks(count),mapping(experts);std::vector<char> actual(2048);
 for(int i=0;i<hidden;++i)input[i]=i*0.03125f;for(int i=0;i<count;++i)picks[i]=i;
 check(cudaMemcpyAsync(dx,input.data(),hidden*sizeof(float),cudaMemcpyHostToDevice,stream));check(cudaMemcpyAsync(di,picks.data(),count*sizeof(int),cudaMemcpyHostToDevice,stream));
 auto*g=mana_engine41_device_create(pointers.data(),1,experts,slots,banks,stride);
 mana_engine41_device_route(g,backend,&ids,&map,0,&x,0,500000,2,false);check(cudaStreamSynchronize(stream));
 check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));check(cudaMemsetAsync(dy,0,count*hidden*sizeof(float),stream));mana_engine41_hybrid_end(&down,&y,stream);cudaGraph_t graph;check(cudaStreamEndCapture(stream,&graph));cudaGraphExec_t exec;check(cudaGraphInstantiate(&exec,graph,0));
 size_t exact=0;for(int step=0;step<300;++step){
  for(int i=0;i<count;++i)picks[i]=(step*7+i*3)%experts;
  check(cudaMemcpyAsync(di,picks.data(),count*sizeof(int),cudaMemcpyHostToDevice,stream));mana_engine41_device_route(g,backend,&ids,&map,0,&x,0,500000,1+step%6,step%2);
  check(cudaGraphLaunch(exec,stream));check(cudaMemcpyAsync(output.data(),dy,output.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));check(cudaMemcpyAsync(mapping.data(),dm,experts*sizeof(int),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
  for(int k=0;k<count;++k){int e=picks[k],slot=mapping[e];bool cpu=slot==slots;
   for(int i=0;i<hidden;++i){float expected=cpu?input[i]+e*0.125f:0;if(output[k*hidden+i]!=expected)throw std::runtime_error("CPU selection merge mismatch");++exact;}
   if(!cpu){if(slot<0||slot>=slots)throw std::runtime_error("GPU selection missing");for(int p=0;p<3;++p){check(cudaMemcpy(actual.data(),(char*)banks[p]+slot*stride[p],stride[p],cudaMemcpyDeviceToHost));if(memcmp(actual.data(),host+(e*3+p)*2048,stride[p]))throw std::runtime_error("GPU selected expert mismatch");}}
  }
 }
 check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));
 check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
 mana_engine41_device_route(g,backend,&ids,&map,0,&x,0,500000,3,false);
 check(cudaMemsetAsync(dy,0,count*hidden*sizeof(float),stream));mana_engine41_hybrid_end(&down,&y,stream);
 check(cudaStreamEndCapture(stream,&graph));check(cudaGraphInstantiate(&exec,graph,0));
 for(int step=0;step<300;++step){
  for(int i=0;i<count;++i)picks[i]=(step*13+i*5)%experts;
  check(cudaMemcpyAsync(di,picks.data(),count*sizeof(int),cudaMemcpyHostToDevice,stream));
  check(cudaGraphLaunch(exec,stream));check(cudaMemcpyAsync(output.data(),dy,output.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
  check(cudaMemcpyAsync(mapping.data(),dm,experts*sizeof(int),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
  for(int k=0;k<count;++k){int e=picks[k],slot=mapping[e];bool cpu=slot==slots;
   for(int i=0;i<hidden;++i){float expected=cpu?input[i]+e*0.125f:0;if(output[k*hidden+i]!=expected)throw std::runtime_error("captured CPU selection merge mismatch");++exact;}
   if(!cpu){if(slot<0||slot>=slots)throw std::runtime_error("captured GPU selection missing");for(int p=0;p<3;++p){check(cudaMemcpy(actual.data(),(char*)banks[p]+slot*stride[p],stride[p],cudaMemcpyDeviceToHost));if(memcmp(actual.data(),host+(e*3+p)*2048,stride[p]))throw std::runtime_error("captured GPU selected expert mismatch");}}
  }
 }
 printf("300 external + 300 fully captured route/CPU callback/merge iterations; %zu values exact\n",exact);
 check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));mana_engine41_hybrid_destroy();mana_engine41_device_destroy(g);for(auto*b:banks)check(cudaFree(b));check(cudaFree(di));check(cudaFree(dm));check(cudaFree(dx));check(cudaFree(dy));check(cudaFreeHost(host));ggml_backend_free(backend);
#ifdef _WIN32
 _putenv_s("MANA_ENGINE41_BATCH_HYBRID","1");
#else
 setenv("MANA_ENGINE41_BATCH_HYBRID","1",1);
#endif
 size_t batch_exact=0;for(int tokens:{2,3,6})for(int shared:{0,3,6})batch_exact+=exercise_batch(tokens,shared);
 printf("9 eager + 891 batched graph replays; %zu values exact including stride padding and repeated-expert coverage\n",batch_exact);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
