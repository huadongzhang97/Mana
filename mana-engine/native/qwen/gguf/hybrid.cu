#include "demand_route.h"
#include <thread>
#include <mutex>
#include <condition_variable>
#include <xmmintrin.h>
#include "ggml-cuda/common.cuh"
#include "ggml-backend-impl.h"
#include "hybrid.h"
#include <cuda_runtime.h>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#define HC(call) do{cudaError_t e=(call);if(e!=cudaSuccess){fprintf(stderr,"hybrid CUDA: %s\n",cudaGetErrorString(e));abort();}}while(0)
namespace {
// CPU FFN produces the raw down projection. If GGML fuses ADD_ID into
// that projection, merge must add the original expert bias exactly once.
struct fused_bias {const float*data=nullptr;const int*ids=nullptr;int row=0,token=0;};
fused_bias output_bias(const ggml_tensor*y){
 fused_bias b;if(y->op!=GGML_OP_ADD_ID)return b;
 const auto*w=y->src[1];const auto*i=y->src[2];
 if(!w||!i||w->type!=GGML_TYPE_F32||i->type!=GGML_TYPE_I32||w->nb[0]!=4||i->nb[0]!=4)throw std::runtime_error("unsupported fused expert bias");
 b.data=(const float*)w->data;b.ids=(const int*)i->data;b.row=int(w->nb[1]/4);b.token=int(i->nb[1]/4);return b;
}
__device__ float with_bias(float v,int p,int r,fused_bias b){
 if(b.data){int e=b.ids[(p/MANA_ENGINE41_ROUTED_EXPERTS)*b.token+p%MANA_ENGINE41_ROUTED_EXPERTS];v+=b.data[e*b.row+r];}return v;
}
struct bridge{float*mapped_output=nullptr;int*mapped_positions=nullptr;bool early=false,early_captured=false;mana_engine41_hybrid_mailbox*box=nullptr;cudaStream_t worker=nullptr;cudaEvent_t ready=nullptr,done=nullptr;float*device_output=nullptr;int*device_positions=nullptr;mana_engine41_device_selection*device_selection=nullptr;};
std::array<bridge,128> bridges;
std::atomic<int> service_error{0};

void CUDART_CB run(void*);
struct cpu_ticket {volatile unsigned long long issued=0,completed=0;volatile int layer=-1;};
cpu_ticket *cpu_ticket_host=nullptr,*cpu_ticket_device=nullptr;
std::thread cpu_service;
std::atomic<bool> cpu_service_stop{false}, cpu_request_active{false};
std::mutex cpu_request_mutex;
std::condition_variable cpu_request_changed;
void notify_cpu_stop(){
 {std::lock_guard<std::mutex> lock(cpu_request_mutex);cpu_service_stop.store(true,std::memory_order_release);}
 cpu_request_changed.notify_all();
}
struct cpu_service_cleanup {~cpu_service_cleanup(){notify_cpu_stop();if(cpu_service.joinable())cpu_service.join();}} cpu_service_guard;
bool persistent_cpu(){static bool enabled=[](){const char*s=std::getenv("MANA_ENGINE_QWEN_PERSISTENT_CPU");return s&&std::atoi(s)>0;}();return enabled;}
void start_cpu_service(){
 if(cpu_ticket_host||!persistent_cpu())return;
 HC(cudaHostAlloc((void**)&cpu_ticket_host,sizeof(cpu_ticket),cudaHostAllocMapped));new(cpu_ticket_host)cpu_ticket{};
 HC(cudaHostGetDevicePointer((void**)&cpu_ticket_device,cpu_ticket_host,0));cpu_service_stop=false;
 cpu_service=std::thread([]{
  while(!cpu_service_stop.load(std::memory_order_acquire)){
   if(!cpu_request_active.load(std::memory_order_acquire)){
    std::unique_lock<std::mutex> lock(cpu_request_mutex);
    cpu_request_changed.wait(lock,[]{return cpu_request_active.load(std::memory_order_acquire)||cpu_service_stop.load(std::memory_order_acquire);});
    if(cpu_service_stop.load(std::memory_order_acquire))break;
   }
   auto ticket=cpu_ticket_host->issued;
   if(ticket==cpu_ticket_host->completed){_mm_pause();continue;}
   std::atomic_thread_fence(std::memory_order_acquire);int il=cpu_ticket_host->layer;
   if(il<0||il>=int(bridges.size())||!bridges[il].box)std::terminate();
   run(bridges[il].box);std::atomic_thread_fence(std::memory_order_seq_cst);cpu_ticket_host->completed=ticket;
  }
 });
}
void stop_cpu_service(){
 if(!cpu_ticket_host)return;notify_cpu_stop();cpu_service.join();
 HC(cudaFreeHost(cpu_ticket_host));cpu_ticket_host=cpu_ticket_device=nullptr;
}
__global__ void issue_cpu(cpu_ticket*box,int layer){box->layer=layer;__threadfence_system();box->issued=box->issued+1;__threadfence_system();}
__global__ void wait_cpu(cpu_ticket*box){auto ticket=box->issued;while(box->completed!=ticket)__nanosleep(256);__threadfence_system();}
#include "cpu_result.cuh"

bool output_overlap(){static bool flag=[](){const char*s=std::getenv("MANA_ENGINE_QWEN_OUTPUT_OVERLAP");return s&&std::atoi(s)>0;}();return flag;}
void queue_cpu_output(bridge&v,int tokens){
 if(!output_overlap())return;
 int routed=MANA_ENGINE41_ROUTED_EXPERTS*tokens;
 HC(cudaMemcpyAsync(v.device_output,v.box->output,routed*v.box->hidden*sizeof(float),cudaMemcpyHostToDevice,v.worker));
 HC(cudaMemcpyAsync(v.device_positions,v.box->positions,routed*sizeof(int),cudaMemcpyHostToDevice,v.worker));
}
double measured_bandwidth=0;
void calibrate(){
    if(measured_bandwidth>0)return;constexpr size_t n=64*1024*1024;void*host=nullptr,*device=nullptr;
    if(cudaMallocHost(&host,n)!=cudaSuccess){cudaGetLastError();return;}
    if(cudaMalloc(&device,n)!=cudaSuccess){cudaGetLastError();cudaFreeHost(host);return;}
    memset(host,0,n);cudaStream_t s;cudaEvent_t a,b;HC(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));HC(cudaEventCreate(&a));HC(cudaEventCreate(&b));
    HC(cudaMemcpyAsync(device,host,n,cudaMemcpyHostToDevice,s));HC(cudaStreamSynchronize(s));
    double samples[5];for(int i=0;i<5;++i){HC(cudaEventRecord(a,s));HC(cudaMemcpyAsync(device,host,n,cudaMemcpyHostToDevice,s));HC(cudaEventRecord(b,s));HC(cudaEventSynchronize(b));float ms;HC(cudaEventElapsedTime(&ms,a,b));samples[i]=n/(ms*1e6);}
    std::sort(samples,samples+5);measured_bandwidth=samples[2];HC(cudaEventDestroy(a));HC(cudaEventDestroy(b));HC(cudaStreamDestroy(s));HC(cudaFree(device));HC(cudaFreeHost(host));
}
void CUDART_CB run(void*opaque){auto*b=static_cast<mana_engine41_hybrid_mailbox*>(opaque);try{if(service_error)throw 1;
 if(b->demand){auto*r=b->demand;const auto ticket=r->generation;unsigned spins=0;
  unsigned long long ready;
  while(((ready=r->cpu_ready.load(std::memory_order_acquire))&~(1ull<<63))!=ticket){_mm_pause();if(++spins%4096==0)std::this_thread::yield();}
  if(ready&(1ull<<63))throw std::runtime_error("CPU weight supply failed");
 }
 b->compute(b->owner);}catch(...){memset(b->output,0,MANA_ENGINE41_BATCH_POSITIONS*b->hidden*sizeof(float));service_error=1;}mana_engine41_feedback_cpu_done(b);}
bool batch_enabled(){const char*s=std::getenv("MANA_ENGINE41_BATCH_HYBRID");return s&&std::atoi(s)>0;}
bool supports(const bridge&v,int tokens){return v.box&&tokens>=1&&tokens<=MANA_ENGINE41_BATCH_TOKENS&&(tokens==1||(batch_enabled()&&v.box->device_dispatch));}
__global__ void merge(float*dst,const float*src,const int*positions,int hidden,int routed,int rank_stride,int token_stride,fused_bias bias){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=routed*hidden)return;
    int e=i/hidden,r=i%hidden,p=positions[e];
    if(p>=0&&p<routed)dst[(p/MANA_ENGINE41_ROUTED_EXPERTS)*token_stride+(p%MANA_ENGINE41_ROUTED_EXPERTS)*rank_stride+r]=with_bias(src[i],p,r,bias);
}
int layer(const ggml_tensor*t){int il=-1;if(sscanf(t->name,"moe_cache.blk.%d.",&il)!=1||il<0||il>=128)return-1;return il;}
}
extern "C" void mana_engine41_hybrid_register(int il,mana_engine41_hybrid_mailbox*b){auto&v=bridges[il];v.box=b;calibrate();
 HC(cudaHostAlloc((void**)&b->input,MANA_ENGINE41_BATCH_TOKENS*b->hidden*sizeof(float),cudaHostAllocPortable));
 HC(cudaHostAlloc((void**)&b->output,MANA_ENGINE41_BATCH_POSITIONS*b->hidden*sizeof(float),cudaHostAllocPortable));
 HC(cudaHostAlloc((void**)&b->positions,MANA_ENGINE41_BATCH_POSITIONS*sizeof(int),cudaHostAllocPortable));std::fill(b->positions,b->positions+MANA_ENGINE41_BATCH_POSITIONS,-1);
 HC(cudaHostAlloc((void**)&b->selection,sizeof(mana_engine41_device_selection),cudaHostAllocMapped));memset(b->selection,0,sizeof(*b->selection));b->selection->cpu_ns=1200000.0;
 HC(cudaHostGetDevicePointer((void**)&v.device_selection,b->selection,0));
 HC(cudaMalloc((void**)&v.device_output,MANA_ENGINE41_BATCH_POSITIONS*b->hidden*sizeof(float)));HC(cudaMalloc((void**)&v.device_positions,MANA_ENGINE41_BATCH_POSITIONS*sizeof(int)));
 HC(cudaStreamCreateWithFlags(&v.worker,cudaStreamNonBlocking));HC(cudaEventCreateWithFlags(&v.ready,cudaEventDisableTiming));HC(cudaEventCreateWithFlags(&v.done,cudaEventDisableTiming));mana_engine41_feedback_initialize(il,b);
 if(persistent_cpu()){
  HC(cudaHostGetDevicePointer((void**)&v.mapped_output,b->output,0));
  HC(cudaHostGetDevicePointer((void**)&v.mapped_positions,b->positions,0));start_cpu_service();
 }
}
extern "C" void mana_engine41_hybrid_begin(const ggml_tensor*w,const ggml_tensor*x,void*stream_){
 int il=layer(w);if(il<0||!supports(bridges[il],(int)x->ne[2])||!strstr(w->name,"ffn_up_exps"))return;
 auto&v=bridges[il];if(v.early)return;auto s=(cudaStream_t)stream_;
 mana_engine41_feedback_mark(il,MANA_ENGINE41_FB_BEGIN,s);HC(cudaMemcpyAsync(v.box->input,x->data,v.box->hidden*x->ne[2]*sizeof(float),cudaMemcpyDeviceToHost,s));
 HC(cudaEventRecord(v.ready,s));HC(cudaStreamWaitEvent(v.worker,v.ready,0));
 HC(cudaLaunchHostFunc(v.worker,run,v.box));mana_engine41_feedback_mark(il,MANA_ENGINE41_FB_CPU_END,v.worker);queue_cpu_output(v,(int)x->ne[2]);HC(cudaEventRecord(v.done,v.worker));
}
extern "C" void mana_engine41_hybrid_end(const ggml_tensor*w,ggml_tensor*y,void*stream_){
 int il=layer(w);if(il<0||!supports(bridges[il],(int)y->ne[2])||!strstr(w->name,"ffn_down_exps"))return;
 auto&v=bridges[il];const int routed=MANA_ENGINE41_ROUTED_EXPERTS*(int)y->ne[2];auto s=(cudaStream_t)stream_;if(persistent_cpu()){
  mana_engine41_feedback_mark(il,MANA_ENGINE41_FB_GPU_END,s);
  wait_cpu<<<1,1,0,s>>>(cpu_ticket_device);HC(cudaGetLastError());
  if(cpu_result_mode()==1){
   merge_mapped_rows<<<routed,256,0,s>>>((float*)y->data,v.mapped_output,v.mapped_positions,v.box->hidden,routed,y->nb[1]/sizeof(float),y->nb[2]/sizeof(float),output_bias(y));
  }else{
   merge_mapped<<<(routed*v.box->hidden+255)/256,256,0,s>>>((float*)y->data,v.mapped_output,v.mapped_positions,v.box->hidden,routed,y->nb[1]/sizeof(float),y->nb[2]/sizeof(float),output_bias(y));
  }
  HC(cudaGetLastError());
  mana_engine41_feedback_mark(il,MANA_ENGINE41_FB_MERGE_END,s);return;
 }
 cudaStreamCaptureStatus status;HC(cudaStreamIsCapturing(s,&status));mana_engine41_feedback_mark(il,MANA_ENGINE41_FB_GPU_END,s);HC(cudaStreamWaitEvent(s,v.done,v.early&&!v.early_captured&&status!=cudaStreamCaptureStatusNone?cudaEventWaitExternal:0));
 if(!output_overlap()){HC(cudaMemcpyAsync(v.device_output,v.box->output,routed*v.box->hidden*sizeof(float),cudaMemcpyHostToDevice,s));
 HC(cudaMemcpyAsync(v.device_positions,v.box->positions,routed*sizeof(int),cudaMemcpyHostToDevice,s));}
 merge<<<(routed*v.box->hidden+255)/256,256,0,s>>>((float*)y->data,v.device_output,v.device_positions,v.box->hidden,routed,y->nb[1]/sizeof(float),y->nb[2]/sizeof(float),output_bias(y));HC(cudaGetLastError());mana_engine41_feedback_mark(il,MANA_ENGINE41_FB_MERGE_END,s);
}
extern "C" void mana_engine41_hybrid_destroy(){stop_cpu_service();for(auto&v:bridges)if(v.box){HC(cudaStreamSynchronize(v.worker));HC(cudaStreamDestroy(v.worker));HC(cudaEventDestroy(v.ready));HC(cudaEventDestroy(v.done));HC(cudaFree(v.device_output));HC(cudaFree(v.device_positions));HC(cudaFreeHost(v.box->input));HC(cudaFreeHost(v.box->output));HC(cudaFreeHost(v.box->positions));HC(cudaFreeHost(v.box->selection));v.box->input=nullptr;v.box->output=nullptr;v.box->positions=nullptr;v.box->selection=nullptr;v.box->device_dispatch=false;v={};}mana_engine41_feedback_destroy();}

extern "C" void mana_engine41_hybrid_early(ggml_backend_t backend,int il,const ggml_tensor*x){
 auto&v=bridges[il];if(!v.box)return;int tokens=(int)(ggml_nelements(x)/v.box->hidden);if(!supports(v,tokens))throw std::runtime_error("unsupported CPU activation batch");if(!ggml_is_contiguous(x)||x->type!=GGML_TYPE_F32)throw std::runtime_error("noncontiguous CPU activation batch");v.early=true;
 auto*ctx=(ggml_backend_cuda_context*)backend->context;auto s=ctx->stream();
 cudaStreamCaptureStatus status;HC(cudaStreamIsCapturing(s,&status));v.early_captured=status!=cudaStreamCaptureStatusNone;
 mana_engine41_feedback_mark(il,MANA_ENGINE41_FB_BEGIN,s);HC(cudaMemcpyAsync(v.box->input,x->data,tokens*v.box->hidden*sizeof(float),cudaMemcpyDeviceToHost,s));
 if(persistent_cpu()){issue_cpu<<<1,1,0,s>>>(cpu_ticket_device,il);HC(cudaGetLastError());return;}
 HC(cudaEventRecord(v.ready,s));HC(cudaStreamWaitEvent(v.worker,v.ready,0));HC(cudaLaunchHostFunc(v.worker,run,v.box));mana_engine41_feedback_mark(il,MANA_ENGINE41_FB_CPU_END,v.worker);queue_cpu_output(v,tokens);HC(cudaEventRecord(v.done,v.worker));
}

extern "C" double mana_engine41_hybrid_bandwidth(){return measured_bandwidth;}

extern "C" int mana_engine41_hybrid_service_error(){return service_error.load();}

extern "C" mana_engine41_device_selection* mana_engine41_hybrid_device_selection(int layer){return layer>=0&&layer<128?bridges[layer].device_selection:nullptr;}

extern "C" void mana_engine41_hybrid_set_request(int il,mana_engine41_demand_request*r){if(il>=0&&il<128&&bridges[il].box)bridges[il].box->demand=r;}

// Requests are synchronized before the runner parks the service. The mailbox
// remains address-stable for captured graphs, while an idle server does not spin.
extern "C" void mana_engine41_hybrid_request_active(bool active){
 {std::lock_guard<std::mutex> lock(cpu_request_mutex);cpu_request_active.store(active,std::memory_order_release);}
 if(active)cpu_request_changed.notify_one();
}

extern "C" const char* mana_engine41_hybrid_result_delivery(){
 if(!persistent_cpu())return output_overlap()?"async-copy-and-merge":"copy-and-merge";
 return cpu_result_mode()==1?"mapped-expert-rows":"mapped-elements-reference";
}

extern "C" uint64_t mana_engine41_hybrid_selection_abi(){return mana_engine41_selection_abi_signature();}
