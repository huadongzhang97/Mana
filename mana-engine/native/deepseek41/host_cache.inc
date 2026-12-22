#include "storage_adaptive.h"
// Included after block, file, key and hash in the pager's private namespace.
struct cache {
    std::function<void(const key&,bool)> residency_observer;
    uint64_t residency_updates=0;
    void set_residency_observer(std::function<void(const key&,bool)> observer){
        std::lock_guard<std::mutex> lock(mutex);residency_observer=std::move(observer);
        if(residency_observer)for(const auto&x:entries)residency_observer(x.first,true);
    }
    void notify_residency(const key&k,bool present){if(residency_observer){residency_observer(k,present);++residency_updates;}}
    struct entry {std::shared_ptr<block> value;std::list<key>::iterator order;double uses=1;size_t sample=0;size_t class_slot=SIZE_MAX;bool gpu_backed=false;bool prefetched=false;double prefetched_at=0;};
    std::unordered_map<key,double,hash> route_hint;
    uint64_t route_credits=0;
    std::function<double(size_t)> refill_cost;
    std::function<void(size_t,bool,double)> prefetch_observer;
    void consume_prefetch(entry&e){if(e.prefetched&&!mana_engine_storage::prefetch_task){e.prefetched=false;if(prefetch_observer)prefetch_observer(e.value->size,true,mana_engine_storage::now_ns()-e.prefetched_at);}}

    bool demand_history=[](){const char*s=std::getenv("MANA_ENGINE_EXPERT_DEMAND_HISTORY");if(!s)s=std::getenv("MANA_ENGINE_QWEN_DEMAND_HISTORY");return s&&std::atoi(s)>0;}();
    bool size_reuse=[](){const char*s=std::getenv("MANA_ENGINE_EXPERT_SIZE_REUSE");return s&&std::atoi(s)>0;}();
    uint64_t demand_observations=0;
    bool use_demand_history()const{return demand_history&&phase_policy;}

    bool gpu_duplicate_priority=false;
    uint64_t gpu_duplicate_marks=0,gpu_duplicate_evictions=0;
    void note_gpu_hits(const std::vector<key>& keys){
        if(keys.empty())return;
        std::lock_guard<std::mutex> lock(mutex);gpu_duplicate_priority=true;
        for(const auto&k:keys){auto it=entries.find(k);
            if(it!=entries.end()&&!it->second.gpu_backed){it->second.gpu_backed=true;++gpu_duplicate_marks;}}
    }
    struct evidence {std::weak_ptr<block> live;double frequency=0;bool has_read=false,gpu_evicted=false;};
    std::unordered_set<key,hash> protected_keys, protected_reads;
    size_t protected_rereads=0, protected_outside=0, protected_misses=0;
    size_t capacity=0,used=0,peak=0,reserved=0;
    bool retained=false,register_host=false,phase_policy=false,decode_phase=false;
    std::vector<key> samples;
    uint64_t random_state=0x9e3779b97f4a7c15ULL,phase_changes=0;
    uint64_t random(){random_state^=random_state<<13;random_state^=random_state>>7;random_state^=random_state<<17;return random_state;}
    std::mutex mutex;
    std::list<key> order;
    std::unordered_map<key,entry,hash> entries;
    std::unordered_map<key,evidence,hash> history;
    std::deque<key> history_order;
    std::unordered_map<key,std::shared_future<std::shared_ptr<block>>,hash> pending;
    std::atomic<uint64_t> hits{0},misses{0},read_bytes{0},requests{0},bypasses{0},evictions{0},recycled{0};
    std::atomic<uint64_t> read_ns{0};
    uint64_t arena_recovery_evictions=0;
    uint64_t observed_first_read_bytes=0,observed_reread_bytes=0,gpu_victim_reread_bytes=0,decode_reread_bytes=0,decode_gpu_victim_reread_bytes=0;
    uint64_t shrinks=0,grows=0,pressure_evicted_bytes=0;


    std::unordered_map<size_t,std::vector<key>> reclaim_classes;
    void class_add(const key&k,entry&e){
        if(!size_reuse||e.class_slot!=SIZE_MAX||protected_keys.count(k))return;
        auto&v=reclaim_classes[k.bytes];v.push_back(k);e.class_slot=v.size()-1;
    }
    void class_remove(const key&k,entry&e){
        if(e.class_slot==SIZE_MAX)return;
        auto&v=reclaim_classes.at(k.bytes);size_t at=e.class_slot;
        if(at+1<v.size()){v[at]=v.back();entries.at(v[at]).class_slot=at;}
        v.pop_back();e.class_slot=SIZE_MAX;
    }
    void set_size_reuse(bool enabled){std::lock_guard<std::mutex> lock(mutex);
        if(size_reuse==enabled)return;
        for(auto&item:entries)item.second.class_slot=SIZE_MAX;
        reclaim_classes.clear();size_reuse=enabled;
        if(enabled)for(auto&item:entries)class_add(item.first,item.second);
    }
    bool protect(const key&k){bool added=protected_keys.insert(k).second;
        auto it=entries.find(k);if(it!=entries.end())class_remove(k,it->second);return added;}
    void clear_protection(){auto previous=std::move(protected_keys);protected_keys.clear();
        for(const auto&k:previous){auto it=entries.find(k);if(it!=entries.end())class_add(k,it->second);}}

    // Age retention evidence at request boundaries so old conversations retire.
    // Payloads and leases are unchanged; demand hits retain their existing credit.
    void phase(bool decode){std::lock_guard<std::mutex> lock(mutex);
        decode_phase=decode;++phase_changes;if(!decode)for(auto&v:entries)v.second.gpu_backed=false;if(!decode)route_hint.clear();
        if(phase_policy&&!decode)for(auto&item:entries)item.second.uses*=.5;
        if(use_demand_history()){
            if(!decode)for(auto&item:history)item.second.frequency*=.5;
            else for(auto&item:entries){auto h=history.find(item.first);item.second.uses=h==history.end()?0:h->second.frequency;}
        }
    }
    evidence & observe(const key & k) {
        auto found=history.find(k);
        if(found==history.end()){
            if(history.size()>=131072){history.erase(history_order.front());history_order.pop_front();}
            history_order.push_back(k);found=history.emplace(k,evidence{}).first;
        }
        return found->second;
    }
    double score(const key & k,size_t bytes) {
        // For bandwidth-bound reads, saved read bytes per resident byte reduce
        // to reuse frequency. The legacy policy uses frequency per byte.
        auto it=entries.find(k);return it==entries.end()?0:(gpu_duplicate_priority&&decode_phase&&it->second.gpu_backed?-1.0:it->second.uses*(refill_cost?refill_cost(bytes):1.0)/(phase_policy?1.0:(double)bytes));
    }
    std::list<key>::iterator victim(size_t wanted=0) {
        auto result=order.end();double best=1e100;size_t examined=0;
        if(wanted){auto found=reclaim_classes.find(wanted);
            if(found==reclaim_classes.end()||found->second.empty())return result;
            auto&v=found->second;
            auto consider=[&](const key&k){auto&e=entries.at(k);
                if(e.value.use_count()!=1||protected_keys.count(k))return;
                double value=score(k,e.value->size);if(value<best){best=value;result=e.order;}};
            for(size_t i=0;i<std::min<size_t>(16,v.size());++i)consider(v[i]);
            for(int i=0;i<64;++i)consider(v[random()%v.size()]);
            if(result==order.end())for(const auto&k:v){consider(k);if(result!=order.end())break;}
            return result;
        }
        // Old candidates preserve a recency tie break; bounded global samples
        // let frequent demand blocks survive a sequential prefill scan.
        if(phase_policy&&!samples.empty()){
            auto consider=[&](const key&k){auto&e=entries.at(k);if(e.value.use_count()!=1||protected_keys.count(k)||(wanted&&e.value->size!=wanted))return;
                double s=score(k,e.value->size);if(s<best){best=s;result=e.order;}};
            for(auto it=order.begin();it!=order.end()&&examined<16;++it,++examined)consider(*it);
            for(int i=0;i<64;++i)consider(samples[random()%samples.size()]);
            if(result!=order.end())return result;
        }
        examined=0;
        for(auto it=order.begin();it!=order.end();++it){
            auto & e=entries.at(*it);
            if(e.value.use_count()==1&&!protected_keys.count(*it)&&(!wanted||e.value->size==wanted)){double s=retained?score(*it,e.value->size):0;
                if(s<best){best=s;result=it;if(!retained)break;}}
            if(++examined>=64&&(result!=order.end()||wanted))break;
        }
        return result;
    }
    void remove(std::list<key>::iterator it,std::shared_ptr<block> * reuse=nullptr,size_t wanted=0){
        notify_residency(*it,false);auto e=entries.find(*it);if(e->second.prefetched&&prefetch_observer)prefetch_observer(e->second.value->size,false,0);auto h=history.find(*it);if(h!=history.end())h->second.gpu_evicted=e->second.gpu_backed;if(e->second.gpu_backed)++gpu_duplicate_evictions;class_remove(*it,e->second);used-=e->second.value->size;
        if(reuse&&!*reuse&&e->second.value->size==wanted&&e->second.value.use_count()==1){
            auto h=history.find(*it);if(h!=history.end())h->second.live.reset();
            *reuse=e->second.value;recycled++;
        }
        if(phase_policy){size_t index=e->second.sample;
            if(index+1<samples.size()){samples[index]=samples.back();entries.at(samples[index]).sample=index;}
            samples.pop_back();}
        entries.erase(e);order.erase(it);evictions++;
    }
    std::shared_ptr<block> acquire(const std::shared_ptr<file> & f,uint64_t offset,size_t bytes,bool cuda_allowed=true) {
        key k{f.get(),offset,bytes};std::shared_future<std::shared_ptr<block>> wait;
        std::shared_ptr<std::promise<std::shared_ptr<block>>> promise;
        std::shared_ptr<block> recycled_block;bool reservation=false;
        {
            std::lock_guard<std::mutex> lock(mutex);auto & h=observe(k);
            auto it=entries.find(k);
            if(it!=entries.end()){consume_prefetch(it->second);hits++;it->second.gpu_backed=false;it->second.uses=std::min(128.0,it->second.uses+1.0);order.splice(order.end(),order,it->second.order);return it->second.value;}
            if(auto live=h.live.lock()){hits++;return live;}
            auto p=pending.find(k);
            if(p!=pending.end()){wait=p->second;hits++;}
            else {
                if(!protected_keys.empty()){if(!protected_keys.count(k))++protected_outside;if(!protected_reads.insert(k).second)++protected_rereads;++protected_misses;}
                promise=std::make_shared<std::promise<std::shared_ptr<block>>>();pending.emplace(k,promise->get_future().share());misses++;
                bool admit=bytes<=capacity;
                while(admit&&(reserved>capacity-bytes||used>capacity-bytes-reserved)){
                    auto v=size_reuse?victim(bytes):order.end();if(v==order.end())v=victim();
                    if(v==order.end()){admit=false;break;}
                    remove(v,&recycled_block,bytes);
                }
                if(admit){reserved+=bytes;reservation=true;}else bypasses++;
            }
        }
        if(!promise){auto result=wait.get();if(prefetch_observer){std::lock_guard<std::mutex>lock(mutex);auto it=entries.find(k);if(it!=entries.end())consume_prefetch(it->second);}return result;}
        try {
            std::shared_ptr<block> result;
            try{
                for(;;){
                    try{result=recycled_block?std::move(recycled_block):std::make_shared<block>(bytes,register_host&&cuda_allowed);break;}
#ifdef MANA_ENGINE_QWEN_ARENA_RECOVERY
                    catch(const arena_allocation_error&){
                        std::lock_guard<std::mutex>lock(mutex);
                        // Keep protected and in-use payloads intact. Every
                        // failed retry removes an eligible entry, so retries
                        // terminate even if no contiguous extent can be made.
                        auto v=victim(bytes);if(v==order.end())v=victim();
                        if(v==order.end())throw;
                        remove(v,&recycled_block,bytes);++arena_recovery_evictions;
                    }
#else
                    catch(...){throw;}
#endif
                }
            }
            catch(const std::bad_alloc &){resize(0);result=std::make_shared<block>(bytes,register_host&&cuda_allowed);}
            auto start=std::chrono::steady_clock::now();f->read(offset,result->data,bytes);
            read_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
            read_bytes+=std::min<uint64_t>(bytes,f->size-offset);requests++;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if(reservation){reserved-=bytes;reservation=false;
                    if(bytes<=capacity&&used<=capacity-bytes&&reserved<=capacity-bytes-used){
                        size_t index=samples.size();if(phase_policy)samples.push_back(k);
                        try{order.push_back(k);
                            try{auto inserted=entries.emplace(k,entry{result,std::prev(order.end()),(use_demand_history()&&decode_phase)?observe(k).frequency:(route_hint.count(k)?route_hint.at(k):1.0),index});
                                try{auto&e=inserted.first->second;if(prefetch_observer&&mana_engine_storage::prefetch_task){e.prefetched=true;e.prefetched_at=mana_engine_storage::now_ns();}class_add(k,e);}catch(...){entries.erase(inserted.first);throw;}}
                            catch(...){order.pop_back();throw;}
                        }catch(...){if(phase_policy)samples.pop_back();throw;}
                        used+=bytes;peak=std::max(peak,used);notify_residency(k,true);
                    }else bypasses++;
                }
                auto h=history.find(k);if(h!=history.end()){
                    if(h->second.has_read){observed_reread_bytes+=bytes;if(decode_phase)decode_reread_bytes+=bytes;}
                    else observed_first_read_bytes+=bytes;
                    if(h->second.gpu_evicted){gpu_victim_reread_bytes+=bytes;if(decode_phase)decode_gpu_victim_reread_bytes+=bytes;}
                    h->second.has_read=true;h->second.gpu_evicted=false;h->second.live=result;
                }
                promise->set_value(result);pending.erase(k);
            }
            return result;
        } catch(...) {
            {std::lock_guard<std::mutex> lock(mutex);if(reservation)reserved-=bytes;promise->set_exception(std::current_exception());pending.erase(k);}
            throw;
        }
    }
    // Acquire the lease under the same lock as the hit check. Unlike contains()
    // followed by acquire(), this cannot turn a hit into a synchronous disk read
    // when the pressure monitor evicts the entry between those two operations.
    std::shared_ptr<block> acquire_ready(const key & k,double reuse_credit=1,bool decode_request=false) {
        std::lock_guard<std::mutex> lock(mutex);
        if(use_demand_history()&&decode_phase&&decode_request){auto&h=observe(k);h.frequency=std::min(128.0,h.frequency+1.0);++demand_observations;}
        auto it=entries.find(k);
        if(it!=entries.end()) {
            consume_prefetch(it->second);it->second.gpu_backed=false;hits++;it->second.uses=(use_demand_history()&&decode_phase)?observe(k).frequency:std::min(128.0,it->second.uses+reuse_credit);
            order.splice(order.end(),order,it->second.order);return it->second.value;
        }
        auto h=history.find(k);
        if(h!=history.end())if(auto live=h->second.live.lock()){hits++;return live;}
        return {};
    }
    bool contains(const key & k){std::lock_guard<std::mutex> lock(mutex);
        auto e=entries.find(k);if(e!=entries.end()){e->second.uses=std::min(128.0,e->second.uses+1.0);order.splice(order.end(),order,e->second.order);return true;}
        auto h=history.find(k);return h!=history.end()&&!h->second.live.expired();
    }
    size_t resident(){std::lock_guard<std::mutex> lock(mutex);return used;}
    size_t limit(){std::lock_guard<std::mutex> lock(mutex);return capacity;}
    void resize(size_t target){
        std::lock_guard<std::mutex> lock(mutex);if(target==capacity)return;
        if(!protected_keys.empty())throw std::runtime_error("cannot resize protected expert arena");
        if(target<capacity)shrinks++;else grows++;capacity=target;
        // Detaching a leased entry keeps its payload alive until its readers finish.
        while(used>capacity&&!order.empty()){
            auto v=victim();if(v==order.end())v=order.begin();size_t n=entries.at(*v).value->size;
            remove(v);pressure_evicted_bytes+=n;
        }
    }
    json stats(){std::lock_guard<std::mutex> lock(mutex);return json{{"storage_cost_retention",bool(refill_cost)},{"prefetch_feedback",bool(prefetch_observer)},{"residency_observer_enabled",bool(residency_observer)},{"residency_updates",residency_updates},{"gpu_duplicate_priority",gpu_duplicate_priority},{"gpu_duplicate_marks",gpu_duplicate_marks},{"gpu_duplicate_evictions",gpu_duplicate_evictions},{"observed_first_read_bytes",observed_first_read_bytes},{"observed_reread_bytes",observed_reread_bytes},{"gpu_victim_reread_bytes",gpu_victim_reread_bytes},{"decode_reread_bytes",decode_reread_bytes},{"decode_gpu_victim_reread_bytes",decode_gpu_victim_reread_bytes},{"size_reuse",size_reuse},{"demand_history",use_demand_history()},{"demand_observations",demand_observations},{"demand_history_entries",history.size()},{"prefix_route_credits",route_credits},{"prefix_route_hint_entries",route_hint.size()},{"replacement_policy",!retained?"lru":phase_policy?"sampled-frequency-request-aging":"local-frequency-per-byte"},{"phase_policy",phase_policy},{"decode_phase",decode_phase},{"phase_changes",phase_changes},{"capacity_bytes",capacity},{"resident_bytes",used},{"peak_resident_bytes",peak},
        {"reserved_read_bytes",reserved},{"entries",entries.size()},{"hits",hits.load()},{"misses",misses.load()},
        {"direct_read_bytes",read_bytes.load()},{"direct_read_requests",requests.load()},{"read_service_ms",read_ns.load()/1e6},
        {"admission_bypasses",bypasses.load()},{"evictions",evictions.load()},{"recycled_read_buffers",recycled.load()},
        {"arena_recovery_evictions",arena_recovery_evictions},{"capacity_shrinks",shrinks},{"capacity_grows",grows},{"pressure_evicted_bytes",pressure_evicted_bytes}};}
};
