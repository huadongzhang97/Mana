#include "prefill_residency.h"
#include "joint_graph.h"
#include "ggml-impl.h"
#include "nlohmann/json.hpp"
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cstring>
#include <stdexcept>
#include <chrono>
#include <fstream>
#include <cstdlib>
#include <memory>
#include <utility>
using json=nlohmann::ordered_json;
namespace mana_engine_residency {
uint8_t *pin_snapshot(size_t);
void unpin_snapshot(uint8_t *);
}
extern "C" ggml_status mana_engine_joint_compute_range(ggml_backend_sched_t,ggml_cgraph*,int,int);
extern "C" ggml_tensor* mana_engine_joint_original_tensor(ggml_backend_sched_t,ggml_tensor*);
namespace mana_engine_joint {
std::string placement(){
 const char *v=std::getenv("MANA_ENGINE_PREFILL_SNAPSHOTS");
 const std::string mode=v?v:"auto";
 if(mode!="auto"&&mode!="pinned"&&mode!="pageable")
  throw std::invalid_argument("invalid MANA_ENGINE_PREFILL_SNAPSHOTS");
 return mode;
}
namespace {
struct saved {size_t bytes=0,offset=0;ggml_backend_t device=nullptr;std::string name;int type;std::vector<int64_t> shape;std::vector<size_t> stride;};
struct HostStats {
 size_t pinned=0,peak=0,allocations=0,reuses=0,fallbacks=0;
 bool unavailable=false;
} host;
// One contiguous slice per live chunk. Reuse only after restoring every
// root and completing the segment. Never retain surplus across a smaller
// cut: host and device bytes share the same live-state limit.
struct HostSlice {
 std::unique_ptr<uint8_t[]> ordinary;
 uint8_t *pinned=nullptr;
 size_t size=0;
 uint8_t *data() const {return pinned?pinned:ordinary.get();}
 void release(){
  if(pinned){
   host.pinned-=size;
   auto *p=pinned;pinned=nullptr;
   mana_engine_residency::unpin_snapshot(p);
  }
  ordinary.reset();size=0;
 }
 ~HostSlice(){try{release();}catch(...){/* explicit release reports CUDA errors */}}
 void resize(size_t n,bool pin){
  if(size==n){if(n)++host.reuses;return;}
  release();
  if(!n)return;
  ++host.allocations;
  if(pin&&!host.unavailable){
   pinned=mana_engine_residency::pin_snapshot(n);
   if(!pinned){host.unavailable=true;++host.fallbacks;}
  }
  if(pinned){host.pinned+=n;host.peak=std::max(host.peak,host.pinned);}
  else ordinary.reset(new uint8_t[n]);
  size=n;
 }
};
struct snapshot {int boundary=0;std::vector<saved> tensors;size_t bytes=0;HostSlice slab;};
std::map<size_t,snapshot> snapshots;
bool enabled=false;int first_layer=0,end_layer=0,n_layers=0;size_t position=0,budget=0,held=0,peak=0,transferred=0,state_transferred=0;size_t passes=0;double copy_ms=0;
ggml_tensor* root(ggml_tensor*t){while(t->view_src)t=t->view_src;return t;}
int boundary(ggml_cgraph*g,int layer){
 if(layer==0)return 0;if(layer==n_layers)return g->n_nodes;
 const std::string name="l_out-"+std::to_string(layer-1);
 for(int i=0;i<g->n_nodes;++i)if(name==g->nodes[i]->name || ("l_last-"+std::to_string(layer-1))==g->nodes[i]->name)return i+1;
 throw std::runtime_error("missing native layer boundary: "+name);
}
std::vector<ggml_tensor*> live(ggml_backend_sched_t sched,ggml_cgraph*g,int cut){
 std::unordered_map<ggml_tensor*,int> made;std::unordered_set<ggml_tensor*> written;
 for(int i=0;i<g->n_nodes;++i){auto*n=g->nodes[i];made[n]=i;
  // A graph cut can cross a mutable cache dependency as well as an activation.
  // In-place producers alias a leaf (e.g. shared compressed KV). Processing
  // later chunks overwrites that leaf before a downstream layer group reads it.
  if(i<cut&&n->view_src&&n->op!=GGML_OP_VIEW&&n->op!=GGML_OP_RESHAPE&&n->op!=GGML_OP_PERMUTE&&n->op!=GGML_OP_TRANSPOSE)
   written.insert(root(mana_engine_joint_original_tensor(sched,root(n))));
 }
 std::unordered_set<ggml_tensor*> seen;std::vector<ggml_tensor*> out;
 for(int i=cut;i<g->n_nodes;++i)for(auto*t:g->nodes[i]->src)if(t){
  t=root(mana_engine_joint_original_tensor(sched,root(t)));auto j=made.find(t);
  const bool activation=j!=made.end()&&j->second<cut&&t->op!=GGML_OP_NONE&&!(t->flags&GGML_TENSOR_FLAG_INPUT);
  if((activation||written.count(t))&&seen.insert(t).second)out.push_back(t);
 }
 return out;
}
}
void begin_request(size_t bytes){if(enabled)throw std::runtime_error("nested joint request");snapshots.clear();host={};enabled=true;budget=bytes;held=peak=transferred=state_transferred=passes=0;copy_ms=0;}
void select_group(int first,int end,int layers){first_layer=first;end_layer=end;n_layers=layers;}
void select_chunk(size_t p){position=p;}
void finish_request(){enabled=false;for(auto &v:snapshots)v.second.slab.release();snapshots.clear();held=0;}
bool active(){return enabled;}
bool layer_in_group(int layer){return !enabled||(layer>=first_layer&&layer<end_layer);}
bool final_group(){return !enabled||end_layer==n_layers;}
ggml_status compute(ggml_backend_sched_t sched,ggml_cgraph*gf){
 const int a=boundary(gf,first_layer),b=boundary(gf,end_layer);
 ggml_backend_sched_synchronize(sched);
 auto start=std::chrono::steady_clock::now();
 if(a){
  auto found=snapshots.find(position);if(found==snapshots.end()||found->second.boundary!=first_layer)throw std::runtime_error("missing layer activation checkpoint");
  auto needed=live(sched,gf,a);auto & snap=found->second;
  if(needed.size()!=snap.tensors.size())throw std::runtime_error("activation dependency count changed");
  for(size_t i=0;i<needed.size();++i){auto*t=needed[i];auto&s=snap.tensors[i];
   if(s.name!=t->name||s.type!=(int)t->type||s.shape!=std::vector<int64_t>(t->ne,t->ne+4)||s.stride!=std::vector<size_t>(t->nb,t->nb+4)||s.bytes!=ggml_nbytes(t))throw std::runtime_error("activation checkpoint geometry changed: "+s.name+" / "+t->name);
   if(s.device){
    auto *bank=mana_engine_residency::pool.bound(s.device);
    if(!bank||ggml_backend_sched_get_tensor_backend(sched,t)!=s.device)
        throw std::runtime_error("checkpoint device changed");
    bank->checkpoint(s.offset,t,true);
   }else ggml_backend_tensor_set(t,snap.slab.data()+s.offset,0,s.bytes);
   transferred+=s.bytes;
  }
 }
 copy_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
 mana_engine_residency::pool.wait();
 // The last graph may have a single-row MoE after output gathering. Its
 // ordinary route kernel can replace any slot. Give all banks back before
 // that graph runs, after every checkpoint dependency has been consumed.
 if(mana_engine_residency::pool.final_pass())mana_engine_residency::pool.give_back();
 auto status=mana_engine_joint_compute_range(sched,gf,a,b);if(status!=GGML_STATUS_SUCCESS)return status;
 ggml_backend_sched_synchronize(sched);++passes;
 start=std::chrono::steady_clock::now();
 auto & snap=snapshots[position];held-=snap.bytes;snap.tensors.clear();snap.bytes=0;snap.boundary=end_layer;
 if(b<gf->n_nodes){
  auto needed=live(sched,gf,b);size_t bytes=0;
  for(auto*t:needed){
   if(ggml_nbytes(t)>budget-held-bytes)throw capacity_error("activation checkpoint exceeds declared budget");
   bytes+=ggml_nbytes(t);
  }
  auto &pool=mana_engine_residency::pool;
  const char *dir=std::getenv("JOINT_DEBUG");
  std::unordered_map<ggml_backend_t,size_t> offsets;
  size_t host_bytes=0;
  bool cuda_source=false;
  for(auto*t:needed){
   saved s;s.name=t->name;s.type=t->type;
   s.shape.assign(t->ne,t->ne+4);s.stride.assign(t->nb,t->nb+4);
   s.bytes=ggml_nbytes(t);
   auto b=ggml_backend_sched_get_tensor_backend(sched,t);
   auto *bank=pool.bound(b);
   auto &used=offsets[b];
   if(bank&&!dir&&s.bytes<=bank->per_chunk-used){
    s.device=b;
    s.offset=(position/pool.width)*bank->per_chunk+used;
    used+=s.bytes;
   }else{
    s.offset=host_bytes;host_bytes+=s.bytes;
    cuda_source|=pool.cuda(b);
   }
   snap.tensors.push_back(std::move(s));
  }
  snap.slab.resize(host_bytes,cuda_source&&placement()!="pageable");
  for(size_t i=0;i<needed.size();++i){
   auto *t=needed[i];auto &s=snap.tensors[i];
   if(s.device)pool.bound(s.device)->checkpoint(s.offset,t,false);
   else{
    auto *data=snap.slab.data()+s.offset;
    ggml_backend_tensor_get(t,data,0,s.bytes);
    pool.spill_bytes+=s.bytes;
    if(dir){
     std::string path=std::string(dir)+"/save-"+std::to_string(end_layer)+"-"+std::to_string(position)+"-"+s.name+".bin";
     std::ofstream f(path,std::ios::binary);f.write((char*)data,s.bytes);
    }
   }
   transferred+=s.bytes;if(t->op==GGML_OP_NONE)state_transferred+=s.bytes;
  }
  pool.wait();
  snap.bytes=bytes;held+=bytes;peak=std::max(peak,held);
 }else snap.slab.release();
 copy_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return status;
}
std::string statistics(){return json{{"mutable_state_checkpoint_bytes",state_transferred},{"activation_peak_bytes",peak},{"activation_transfer_bytes",transferred},{"activation_copy_ms",copy_ms},{"group_chunk_passes",passes},{"activation_budget_bytes",budget},
 {"snapshot_policy",placement()},{"pinned_snapshot_peak_bytes",host.peak},{"pinned_snapshot_live_bytes",host.pinned},
 {"host_slice_allocations",host.allocations},{"host_slice_reuses",host.reuses},{"pin_fallbacks",host.fallbacks}}.dump();}
}
