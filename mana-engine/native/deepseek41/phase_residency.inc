// Canonical capacity planner and survivor lifetime for every native profile.
namespace mana_engine41 {
// Appended inside namespace mana_engine41, where the pager's block geometry is visible.
namespace {
struct joint_owner {int layer;size_t ordinal;};
std::unordered_map<key,joint_owner,hash> joint_owners;
std::unordered_map<const file*,std::shared_ptr<file>> joint_files;
std::vector<uint64_t> joint_weights;
std::vector<key> joint_anchors;
uint64_t joint_anchor_bytes=0,joint_membership_checks=0,joint_violations=0,joint_group_peak=0;
void joint_geometry(int layers){
 joint_owners.clear();joint_files.clear();joint_weights.assign(layers,0);
 std::vector<std::string> names;for(auto&x:current->tensors)if(x.first.find("_exps.weight")!=std::string::npos)names.push_back(x.first);std::sort(names.begin(),names.end());
 size_t ordinal=0;
 for(auto&name:names){int layer=-1;if(std::sscanf(name.c_str(),"blk.%d.",&layer)!=1||layer<0)throw std::runtime_error("invalid expert layer name");
  if(layer>=layers)continue; // MTP-only experts are absent from this target-model graph.
  auto&t=current->tensors.at(name);joint_files[t.source.get()]=t.source;size_t stride=t.bytes/t.count;
  for(size_t e=0;e<t.count;++e){uint64_t pos=t.offset+e*stride,at=pos&~4095ull;key k{t.source.get(),at,size_t(((pos+stride+4095)&~4095ull)-at)};
   if(joint_owners.emplace(k,joint_owner{layer,ordinal++}).second)joint_weights[layer]+=k.bytes;
  }
 }
}
std::vector<int> joint_partition(const std::vector<uint64_t>&w,uint64_t cap){
 std::vector<int> ends;uint64_t used=0;
 for(size_t l=0;l<w.size();++l){if(w[l]>cap)return {};if(w[l]>cap-used){ends.push_back(int(l));used=0;}used+=w[l];}
 ends.push_back(int(w.size()));return ends;
}
}
std::string joint_seed(size_t bytes,int layers){
 if(!current)throw std::runtime_error("joint seed needs managed pager");
 joint_geometry(layers);std::vector<std::vector<key>> buckets(layers);
 for(auto&x:joint_owners)buckets[x.second.layer].push_back(x.first);
 for(auto&b:buckets)std::sort(b.begin(),b.end(),[](const key&a,const key&b){return joint_owners.at(a).ordinal<joint_owners.at(b).ordinal;});
 size_t total=0,blocks=0;bytes=std::min(bytes,current->experts.limit());auto start=std::chrono::steady_clock::now();std::vector<key> selected;
 for(size_t row=0;;++row){bool any=false;for(auto&b:buckets)if(row<b.size()){
   any=true;const auto&k=b[row];if(k.bytes<=bytes-total){selected.push_back(k);total+=k.bytes;}
  }if(!any)break;}
 for(size_t i=0;i<selected.size();i+=8){std::vector<std::future<void>> jobs;for(size_t j=i;j<std::min(i+8,selected.size());++j){auto k=selected[j];jobs.push_back(current->io->submit([k]{current->experts.acquire(joint_files.at(k.source),k.offset,k.bytes,false);}));}for(auto&job:jobs){job.get();++blocks;}}
 return json{{"policy","independent-geometry-round-robin"},{"bytes",total},{"blocks",blocks},{"ms",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()}}.dump();
}
std::string joint_plan(int layers,const std::string&mode,int group_limit){
 reset_phase_seed();
 const bool joint=mode=="joint";
 if(!current)throw std::runtime_error("phase residency requires a managed pager");
 std::lock_guard<std::mutex> ram_guard(current->ram_control);current->residency_active=true;
 joint_geometry(layers);joint_anchors.clear();joint_anchor_bytes=joint_membership_checks=joint_violations=joint_group_peak=0;
 std::unordered_set<key,hash> gpu_keys;
 const char*complement=std::getenv("MANA_ENGINE_EXPERT_PREFILL_COMPLEMENT");
 if(!complement)complement=std::getenv("MANA_ENGINE_QWEN_PREFILL_COMPLEMENT");
 if(complement&&std::atoi(complement)>0){
   // This planner runs only at a synchronized request boundary. Large prefill
   // reads these GPU banks without replacing them, so their host duplicates
   // need no retention guarantee for this phase.
   for(auto&item:current->device_groups){auto&g=*item.second;if(g.weights.empty())continue;
     size_t experts=g.weights.front().front()->ne[2];std::vector<int32_t> map(g.weights.size()*experts);
     mana_engine41_device_export(g.gpu,map.data(),map.size());
     for(size_t l=0;l<g.weights.size();++l)for(size_t e=0;e<experts;++e)if(map[l*experts+e]>=0)
       for(auto*w:g.weights[l]){auto*t=find(w);if(!t)throw std::runtime_error("GPU complement source absent");
         uint64_t pos=t->offset+e*w->nb[2],at=pos&~4095ull;
         gpu_keys.insert(key{t->source.get(),at,size_t(((pos+w->nb[2]+4095)&~4095ull)-at)});}
   }
 }
 uint64_t gpu_duplicate_bytes=0;
 auto&c=current->experts;std::lock_guard<std::mutex> lock(c.mutex);c.clear_protection();c.protected_reads.clear();
 c.protected_rereads=c.protected_outside=c.protected_misses=0;
 auto base=joint_partition(joint_weights,c.capacity);if(base.empty())throw std::runtime_error("one layer exceeds RAM expert budget");
 for(auto&k:gpu_keys){auto it=c.entries.find(k);if(it==c.entries.end())continue;
   gpu_duplicate_bytes+=k.bytes;
   // Do not proactively evict duplicates: decode may reuse them after a
   // device replacement. Only their prefill protection is removed.
 }
 std::vector<key> candidates;for(auto&x:c.entries)if(joint_owners.count(x.first)&&!gpu_keys.count(x.first))candidates.push_back(x.first);
 std::sort(candidates.begin(),candidates.end(),[&](const key&a,const key&b){double aa=c.entries.at(a).uses,bb=c.entries.at(b).uses;return aa!=bb?aa>bb:joint_owners.at(a).ordinal<joint_owners.at(b).ordinal;});
 auto partition=[&](size_t n){auto w=joint_weights;uint64_t held=0;for(size_t i=0;i<n;++i){auto k=candidates[i];held+=k.bytes;w[joint_owners.at(k).layer]-=k.bytes;}return held<=c.capacity?joint_partition(w,c.capacity-held):std::vector<int>{};};
 size_t lo=0;const bool fixed=mode.rfind("fixed-",0)==0;
 uint64_t planner_candidates_bytes=0;for(auto&k:candidates)planner_candidates_bytes+=k.bytes;
 auto planner_start=std::chrono::steady_clock::now();
 if(fixed){
   if(mode!="fixed-none"&&mode!="fixed-safe"&&mode!="fixed-joint")throw std::runtime_error("invalid fixed mode");
   std::vector<fixed_selector::candidate> ranked;for(auto&k:candidates)ranked.push_back({joint_owners.at(k).layer,k.bytes});
   if(mode!="fixed-none")lo=fixed_selector::select(joint_weights,ranked,c.capacity,mode=="fixed-joint").count;
 }else{
   size_t hi=joint?candidates.size():0;size_t allowed=group_limit?group_limit:base.size();
   if(allowed<base.size())throw std::runtime_error("joint group count limit is infeasible");
   while(lo<hi){size_t mid=lo+(hi-lo+1)/2;auto ends=partition(mid);if(!ends.empty()&&ends.size()<=allowed)lo=mid;else hi=mid-1;}
 }
 joint_anchors.assign(candidates.begin(),candidates.begin()+lo);for(auto&k:joint_anchors)joint_anchor_bytes+=k.bytes;
 auto ends=partition(lo);if(fixed||(!joint&&mode!="capacity")){ends.clear();for(int l=1;l<=layers;++l)ends.push_back(l);}
 if(mode=="reuse"){
   auto &loan=mana_engine_residency::pool;
   const size_t largest=*std::max_element(joint_weights.begin(),joint_weights.end());
   const size_t window=std::min<size_t>(c.capacity/2,loan.target);
   ends=joint_partition(joint_weights,std::max(largest,window));
 }
 const double planner_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-planner_start).count();
 return json{{"gpu_complement_keys",gpu_keys.size()},{"gpu_duplicate_bytes",gpu_duplicate_bytes},{"mode",mode},{"group_ends",ends},{"protected_blocks",lo},{"protected_bytes",joint_anchor_bytes},{"potential_layer_bytes",joint_weights},{"capacity_bytes",c.capacity},{"candidate_blocks",candidates.size()},{"candidate_bytes",planner_candidates_bytes},{"selector_ms",planner_ms},{"fixed_group_control",fixed}}.dump();
}
void joint_enter(int first,int end){
 auto&c=current->experts;std::lock_guard<std::mutex> lock(c.mutex);c.clear_protection();c.protected_reads.clear();uint64_t total=0;
 for(auto&k:joint_anchors){if(!c.entries.count(k)){++joint_violations;throw std::runtime_error("protected expert lost at group boundary");}++joint_membership_checks;if(c.protect(k))total+=k.bytes;}
 for(auto&x:joint_owners)if(x.second.layer>=first&&x.second.layer<end)if(c.protect(x.first))total+=x.first.bytes;
 if(total>c.capacity)throw std::runtime_error("protected union exceeds expert capacity");joint_group_peak=std::max(joint_group_peak,total);
}
void joint_leave(){
 std::lock_guard<std::mutex> ram_guard(current->ram_control);current->residency_active=false;auto&c=current->experts;std::lock_guard<std::mutex> lock(c.mutex);for(auto&k:joint_anchors){++joint_membership_checks;if(!c.entries.count(k)){++joint_violations;throw std::runtime_error("terminal anchor missing");}}c.clear_protection();c.protected_reads.clear();}

std::string joint_statistics(){auto&c=current->experts;std::lock_guard<std::mutex> lock(c.mutex);
 if(joint_violations||c.protected_rereads||c.protected_outside)throw std::runtime_error("joint invariant audit failed");
 return json{{"anchor_membership_checks",joint_membership_checks},{"anchor_violations",joint_violations},{"group_union_peak_bytes",joint_group_peak},{"capacity_bytes",c.capacity},{"group_first_reads",c.protected_misses},{"group_repeat_reads",c.protected_rereads},{"outside_group_reads",c.protected_outside}}.dump();}

}

#include "prefill_ahead.inc"
namespace mana_engine41 {
// Once the final chunk has consumed its checkpoint there is no subsequent
// reuse in this group. Keep the RAM resize exclusion until joint_leave().
void release_group_guards(){
    auto &cache=current->experts;
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.clear_protection();
    cache.protected_reads.clear();
}
// Immutable expert bytes can be fetched again after dropping group guards.
// Synchronous set keeps the pager lease until the destination is complete.
void restore_bank(const ggml_tensor *src,size_t expert,ggml_tensor *bank,int slot){
    const auto *t=find(src);
    if(!t||expert>=t->count||src->nb[2]!=bank->nb[2])
        throw std::runtime_error("invalid warm-cache restore source");
    size_t stride=src->nb[2];
    auto b=read(*t,expert*stride,stride);
    ggml_backend_tensor_set(bank,b.data,size_t(slot)*stride,stride);
}
}
