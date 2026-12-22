#include "joint_graph.h"
#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "ggml-cuda.h"
#include "prefill_residency.h"
#include <cstdlib>

// With one physical card, use two distinct backend streams and allocations.
// Two visible devices exercise the same assertions across CUDA ordinals.
static void test_lanes(){
 auto &pool=mana_engine_residency::pool;
 pool.finish(); // discard CPU-only transfer counters from the preceding test
 int count=ggml_backend_cuda_get_device_count();
 if(!count)throw std::runtime_error("CUDA device required for lane test");
 ggml_backend_t backends[2]={ggml_backend_cuda_init(0),ggml_backend_cuda_init(count>1?1:0)};
 ggml_context *ctx[2];ggml_backend_buffer_t buf[2];ggml_tensor *data[2];
 pool.distributed=pool.enabled=true;pool.ends={1,2};pool.tokens=128;pool.width=64;pool.chunks=2;pool.group(1);
 for(int i=0;i<2;++i){
  if(!backends[i]||backends[0]==backends[1])throw std::runtime_error("distinct CUDA backends required");
  ctx[i]=ggml_init({1024*1024,nullptr,true});
  data[i]=ggml_new_tensor_1d(ctx[i],GGML_TYPE_I8,256);
  auto *payload=ggml_new_tensor_1d(ctx[i],GGML_TYPE_I8,1024);
  buf[i]=ggml_backend_alloc_ctx_tensors(ctx[i],backends[i]);
  if(!buf[i])throw std::runtime_error("lane allocation failed");
  auto *ptr=static_cast<uint8_t*>(payload->data);
  auto &p=pool.lane(backends[i]);p.begin(backends[i],ptr);
  p.state.push_back({ptr,512});p.weights.push_back({ptr+512,512});p.per_chunk=256;p.leased_bytes=1024;
  std::vector<uint8_t> source(256,17+i);
  bool hit;auto *row=p.lookup(data[i],0,256,hit);
  if(!row||hit)throw std::runtime_error("unexpected first lookup");
  p.stage(data[i],0,256,row,source.data());ggml_backend_synchronize(backends[i]);
  if(p.lookup(data[i],0,256,hit)!=row||!hit)throw std::runtime_error("missing local hit");
  p.checkpoint(i*256,data[i],false);p.wait();
  ggml_backend_tensor_memset(data[i],0,0,256);
 }
 pool.suspended=true;
 if(pool.bound(backends[0])||pool.uses_temporary_banks())throw std::runtime_error("draft acquired target banks");
 pool.suspended=false;pool.group(2);pool.position(64);
 for(int i=1;i>=0;--i){
  auto *p=pool.bound(backends[i]);
  if(!p||!p->final_pass()||!p->index.empty())throw std::runtime_error("stale lane epoch");
  p->checkpoint(i*256,data[i],true);
 }
 pool.wait();
 for(int i=0;i<2;++i){
  std::vector<uint8_t> out(256);ggml_backend_tensor_get(data[i],out.data(),0,256);
  if(out!=std::vector<uint8_t>(256,17+i))throw std::runtime_error("wrong device restored");
 }
 auto stats=pool.finish();
 if(pool.enabled||!pool.lanes.empty())throw std::runtime_error("lane release failed");
 for(int i=0;i<2;++i){ggml_backend_buffer_free(buf[i]);ggml_free(ctx[i]);ggml_backend_free(backends[i]);}
 std::printf("CUDA_LANES_VERIFIED 2 backends, %d physical devices; %s\n",count>1?2:1,stats.c_str());
}
static ggml_backend_t cpu;
int main(){try{
 cpu=ggml_backend_cpu_init();auto*sched=ggml_backend_sched_new(&cpu,nullptr,1,128,false,false);
 auto*ctx=ggml_init({2*1024*1024,nullptr,true});auto*x=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,16);ggml_set_name(x,"input");ggml_set_input(x);
 auto*state=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,16);ggml_set_name(state,"shared_mutable_kv");
 auto*write=ggml_cpy(ctx,x,state);auto*a=ggml_scale(ctx,x,2);ggml_set_name(a,"l_out-0");auto*y=ggml_add(ctx,a,state);ggml_set_name(y,"l_out-1");
 auto*g=ggml_new_graph(ctx);ggml_build_forward_expand(g,write);ggml_build_forward_expand(g,y);
 auto*buffer=ggml_backend_alloc_ctx_tensors(ctx,cpu);if(!buffer)throw std::runtime_error("allocation failed");
 if(!ggml_backend_sched_alloc_graph(sched,g))throw std::runtime_error("scheduler allocation failed");
 std::vector<float> input(16),output(16);mana_engine_joint::begin_request(4096);
 for(int group=0;group<2;++group){mana_engine_joint::select_group(group,group+1,2);
  for(int chunk=0;chunk<3;++chunk){for(int i=0;i<16;++i)input[i]=float(chunk*100+i);ggml_backend_tensor_set(x,input.data(),0,64);mana_engine_joint::select_chunk(chunk*16);
   if(mana_engine_joint::compute(sched,g)!=GGML_STATUS_SUCCESS)throw std::runtime_error("compute failed");
   if(group){ggml_backend_tensor_get(y,output.data(),0,64);for(int i=0;i<16;++i)if(output[i]!=3*input[i])throw std::runtime_error("cross-chunk mutable state was not restored");}
  }
 }
 std::printf("JOINT_STATE_VERIFIED 3 chunks, 2 groups, 48 outputs exact; %s\n",mana_engine_joint::statistics().c_str());mana_engine_joint::finish_request();
 bool capacity_failed=false;mana_engine_joint::begin_request(1);mana_engine_joint::select_group(0,1,2);mana_engine_joint::select_chunk(0);
 try{mana_engine_joint::compute(sched,g);}catch(const mana_engine_joint::capacity_error&){capacity_failed=true;}
 mana_engine_joint::finish_request();if(!capacity_failed)throw std::runtime_error("capacity violation did not fail before checkpoint allocation");
 std::printf("JOINT_CAPACITY_VERIFIED bounded failure and request cleanup\n");
 ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_sched_free(sched);ggml_backend_free(cpu);
 if(std::getenv("MANA_ENGINE_TEST_TINY_CUDA"))test_lanes();
 return 0;
 }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
