#include "hybrid.h"
#include "ggml-cuda/common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <stdexcept>
#include <algorithm>
extern "C" void mana_engine41_hybrid_begin(const ggml_tensor*,const ggml_tensor*,void*);
extern "C" void mana_engine41_hybrid_end(const ggml_tensor*,ggml_tensor*,void*);
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void compute(void*opaque){auto*b=(mana_engine41_hybrid_mailbox*)opaque;if(b->input[0]<0)throw std::runtime_error("injected CPU service failure");for(int e=0;e<6;++e)for(int i=0;i<b->hidden;++i)b->output[e*b->hidden+i]=b->input[i]*(e+1);}
void exercise(bool early,bool biased=false){
 constexpr int n=5120;float*x,*y,*hx,*hy;check(cudaMalloc(&x,n*sizeof(float)));check(cudaMalloc(&y,6*n*sizeof(float)));
 check(cudaMallocHost(&hx,n*sizeof(float)));check(cudaMallocHost(&hy,6*n*sizeof(float)));
 float*bias=nullptr;int*ids=nullptr;std::vector<float> bh(6*n);std::vector<int> ih(6);
 for(int e=0;e<6;++e){ih[e]=(e+2)%6;for(int r=0;r<n;++r)bh[e*n+r]=float(e*10+r%5);}
 if(biased){check(cudaMalloc(&bias,bh.size()*4));check(cudaMalloc(&ids,24));check(cudaMemcpy(bias,bh.data(),bh.size()*4,cudaMemcpyHostToDevice));check(cudaMemcpy(ids,ih.data(),24,cudaMemcpyHostToDevice));}
 mana_engine41_hybrid_mailbox box{};box.hidden=n;box.compute=compute;box.owner=&box;mana_engine41_hybrid_register(0,&box);
 ggml_tensor w{},down{},in{},out{};snprintf(w.name,sizeof(w.name),"moe_cache.blk.0.ffn_up_exps.weight");snprintf(down.name,sizeof(down.name),"moe_cache.blk.0.ffn_down_exps.weight");
 in.type=GGML_TYPE_F32;in.ne[0]=n;in.ne[1]=in.ne[2]=in.ne[3]=out.ne[2]=1;in.nb[0]=sizeof(float);in.nb[1]=in.nb[2]=in.nb[3]=n*sizeof(float);in.data=x;out.data=y;out.nb[1]=n*sizeof(float);
 ggml_tensor bt{},it{};if(biased){bt.type=GGML_TYPE_F32;bt.data=bias;bt.nb[0]=4;bt.nb[1]=n*4;it.type=GGML_TYPE_I32;it.data=ids;it.nb[0]=4;it.nb[1]=24;out.op=GGML_OP_ADD_ID;out.src[1]=&bt;out.src[2]=&it;}
 ggml_backend_t backend=ggml_backend_cuda_init(0);auto*ctx=(ggml_backend_cuda_context*)backend->context;cudaStream_t stream=ctx->stream();
 check(cudaMemsetAsync(x,0,n*sizeof(float),stream));if(early)mana_engine41_hybrid_early(backend,0,&in);
 check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));if(!early)mana_engine41_hybrid_begin(&w,&in,stream);
 check(cudaMemsetAsync(y,0,6*n*sizeof(float),stream));mana_engine41_hybrid_end(&down,&out,stream);
 cudaGraph_t graph;check(cudaStreamEndCapture(stream,&graph));cudaGraphExec_t executable;check(cudaGraphInstantiate(&executable,graph,0));
 check(cudaGraphLaunch(executable,stream));check(cudaStreamSynchronize(stream));
 for(int step=0;step<100;++step){for(int i=0;i<n;++i)hx[i]=(i+step)%31;int count=step%7;std::fill(box.positions,box.positions+6,-1);
   for(int e=0;e<count;++e)box.positions[e]=5-e;
   check(cudaMemcpyAsync(x,hx,n*sizeof(float),cudaMemcpyHostToDevice,stream));if(early)mana_engine41_hybrid_early(backend,0,&in);check(cudaGraphLaunch(executable,stream));
   check(cudaMemcpyAsync(hy,y,6*n*sizeof(float),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
   for(int row=0;row<6;++row)for(int i=0;i<n;++i){int e=5-row;float expected=e<count?hx[i]*(e+1):0;if(biased&&e<count)expected+=bh[ih[row]*n+i];if(hy[row*n+i]!=expected)throw std::runtime_error("hybrid captured overwrite/ordering mismatch");}
 }
 if(early&&biased){
   std::fill(hx,hx+n,-1.0f);box.positions[0]=0;
   check(cudaMemcpyAsync(x,hx,n*sizeof(float),cudaMemcpyHostToDevice,stream));
   mana_engine41_hybrid_early(backend,0,&in);check(cudaGraphLaunch(executable,stream));check(cudaStreamSynchronize(stream));
   if(!mana_engine41_hybrid_service_error())throw std::runtime_error("CPU failure did not reach host status");
 }
 check(cudaGraphExecDestroy(executable));check(cudaGraphDestroy(graph));mana_engine41_hybrid_destroy();if(box.input||box.output||box.positions||box.selection||box.device_dispatch)throw std::runtime_error("destroy leaves dangling CPU mailbox");ggml_backend_free(backend);
 if(bias)check(cudaFree(bias));if(ids)check(cudaFree(ids));
 check(cudaFree(x));check(cudaFree(y));check(cudaFreeHost(hx));check(cudaFreeHost(hy));}
int main(){try{exercise(false);exercise(true);exercise(false,true);exercise(true,true);puts("400 hybrid graph replays including fused expert bias and external event handoff, 12288000 outputs exact; worker failure releases GPU wait and is reported");return 0;}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
