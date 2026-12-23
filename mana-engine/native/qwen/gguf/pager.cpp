#include "prefill_residency.h"
#include <numeric>
#include "linux_memory.h"
#include "io_policy.h"
#include "storage_pool.h"
#include <map>
#include <set>
#include "fixed_selector.h"
#include "joint_graph.h"
#include <unordered_set>
#include "hybrid.h"
#include "device_route.h"
#include "pinning.h"
#include <cstdio>
#include "pager.h"
#include "ggml-impl.h"
#include "ggml-cuda.h"
#include "ram_target.h"
#include "hash.h"
#include <chrono>
#include "nlohmann/json.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif
using json = nlohmann::ordered_json;
namespace mana_engine41 {
static bool split_layers=false;
void set_layer_split(bool enabled){split_layers=enabled;}
namespace {
using pool = mana_engine_storage::pool;
std::shared_ptr<mana_engine_storage::controller> storage_control;
extern "C" void mana_engine41_profiler_toggle(bool);
std::atomic<size_t> pin_limit{0},pin_ceiling{0},pin_bytes{0};
std::atomic<uint64_t> pin_failures{0},pin_promotions{0},pin_promotion_bytes{0},pin_promotion_ns{0};
std::atomic<size_t> live_read_bytes{0},peak_read_bytes{0};
// CUDA callbacks and I/O workers must never unregister host pages. Retire
// pinned allocations here and reclaim them at synchronized graph boundaries.
struct retired_allocation {void* data;size_t size;};
uint8_t *allocate_aligned(size_t bytes) {
#ifdef _WIN32
    return static_cast<uint8_t *>(_aligned_malloc(bytes, 4096));
#else
    void *p = nullptr;
    return posix_memalign(&p, 4096, bytes) == 0 ? static_cast<uint8_t *>(p) : nullptr;
#endif
}
void free_aligned(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}
std::mutex retired_mutex;
std::vector<retired_allocation> retired_allocations;
std::atomic<size_t> retired_bytes{0};
void drain_retired() {
    std::vector<retired_allocation> items;
    {std::lock_guard<std::mutex> lock(retired_mutex);items.swap(retired_allocations);}
    for(auto v:items){mana_engine41_unpin_host(v.data);pin_bytes-=v.size;live_read_bytes-=v.size;retired_bytes-=v.size;
        free_aligned(v.data);
    }
}

struct arena_allocation_error : std::runtime_error {using std::runtime_error::runtime_error;};
struct expert_arena {
    uint8_t*base=nullptr;const uint8_t*mapped=nullptr;size_t bytes=0,used=0,peak=0;
    std::mutex mutex;std::map<size_t,size_t> free_ranges;
    std::set<std::pair<size_t,size_t>> size_index;
    void add_free(size_t at,size_t n){free_ranges.emplace(at,n);size_index.emplace(n,at);}
    void erase_free(std::map<size_t,size_t>::iterator it){size_index.erase({it->second,it->first});free_ranges.erase(it);}
    explicit expert_arena(size_t n):bytes(n){
        base=allocate_aligned(n);if(!base)throw std::bad_alloc();
        const char *error = nullptr;
        if (!mana_engine41_pin_host(base, n, &error)) {
            free_aligned(base);
            base = nullptr;
            throw std::runtime_error("expert arena registration failed (" + std::to_string(n) +
                                     " bytes): " + (error ? error : "unknown CUDA error"));
        }
        const void*alias=nullptr;
        if(!mana_engine41_device_pointer(base,&alias)){mana_engine41_unpin_host(base);free_aligned(base);base=nullptr;throw std::runtime_error("expert arena mapping failed");}
        mapped=(const uint8_t*)alias;add_free(0,n);
    }
    size_t acquire(size_t n){
        std::lock_guard<std::mutex> lock(mutex);
        auto fit=size_index.lower_bound({n,0});
        if(fit!=size_index.end()){
            size_t at=fit->second,left=fit->first-n;erase_free(free_ranges.find(at));if(left)add_free(at+n,left);
            used+=n;peak=std::max(peak,used);return at;
        }
        size_t total=0,largest=0;for(auto item:free_ranges){total+=item.second;largest=std::max(largest,item.second);}
        throw arena_allocation_error("registered arena allocation: needed="+std::to_string(n)+" used="+std::to_string(used)+" free="+std::to_string(total)+" largest="+std::to_string(largest));
    }
    void release(size_t at,size_t n){
        std::lock_guard<std::mutex> lock(mutex);used-=n;
        auto right=free_ranges.lower_bound(at);
        if(right!=free_ranges.end()&&at+n==right->first){n+=right->second;erase_free(right);}
        auto left=free_ranges.lower_bound(at);
        if(left!=free_ranges.begin()){--left;if(left->first+left->second==at){at=left->first;n+=left->second;erase_free(left);}}
        add_free(at,n);
    }
    ~expert_arena(){mana_engine41_unpin_host(base);free_aligned(base);}
};
std::shared_ptr<expert_arena> registered_expert_arena;

struct block {
    std::shared_ptr<expert_arena> arena;size_t arena_offset=0;
    uint8_t * data=nullptr;
    size_t size=0;
    std::atomic<bool> pinned{false};
    std::atomic<const uint8_t*> mapped{nullptr};
    std::mutex pin_mutex;
    explicit block(size_t n,bool register_host=false):size(n) {
        if(registered_expert_arena){arena=registered_expert_arena;arena_offset=arena->acquire(n);data=arena->base+arena_offset;mapped=arena->mapped+arena_offset;}else data=allocate_aligned(n);
        if(!data)throw std::bad_alloc();
        size_t live=live_read_bytes.fetch_add(n)+n,peak=peak_read_bytes.load();
        while(live>peak&&!peak_read_bytes.compare_exchange_weak(peak,live)){}
        if(register_host)try_pin(false);
    }
    // Safe callers (prefill / host upload) promote a block first brought in by
    // a CUDA callback. Callback/I/O demand reads explicitly disable this path.
    // Once mapped, future GPU misses can borrow it without repeated copies.
    void try_pin(bool promotion) {
        if(arena||pinned.load()||!pin_limit.load())return;
        std::lock_guard<std::mutex> lock(pin_mutex);if(pinned.load())return;
        size_t current=pin_bytes.load(),limit=pin_limit.load(),n=size;
        while(n<=limit&&current<=limit-n){
            if(pin_bytes.compare_exchange_weak(current,current+n)){
                auto start=std::chrono::steady_clock::now();
                if(!mana_engine41_pin_host(data,n)){pin_bytes-=n;pin_failures++;}
                else {
                    const void*alias=nullptr;
                    if(mana_engine41_device_pointer(data,&alias))mapped.store((const uint8_t*)alias);
                    pinned.store(true);
                    if(promotion){++pin_promotions;pin_promotion_bytes+=n;}
                }
                if(promotion)pin_promotion_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
                break;
            }
        }
    }
    ~block(){
        if(arena){live_read_bytes-=size;arena->release(arena_offset,size);return;}
        if(pinned){std::lock_guard<std::mutex> lock(retired_mutex);retired_allocations.push_back({data,size});retired_bytes+=size;return;}
        live_read_bytes-=size;
        free_aligned(data);
    }
};
struct file {
#ifdef _WIN32
    HANDLE handle=INVALID_HANDLE_VALUE;
#else
    int handle=-1;
#endif
    std::shared_ptr<mana_engine_storage::controller> storage=storage_control;
    uint64_t size=0;
    explicit file(const std::string & name) {
#ifdef _WIN32
        int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,name.c_str(),-1,nullptr,0);
        if(n<=0)throw std::runtime_error("invalid model path");
        std::wstring wide(n,L'\0');MultiByteToWideChar(CP_UTF8,0,name.c_str(),-1,&wide[0],n);
        handle=CreateFileW(wide.c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,
            (mana_engine_storage::direct_io()?FILE_FLAG_NO_BUFFERING:0)|FILE_FLAG_OVERLAPPED|FILE_FLAG_RANDOM_ACCESS,nullptr);
        LARGE_INTEGER length;
        if(handle==INVALID_HANDLE_VALUE||!GetFileSizeEx(handle,&length))throw std::runtime_error("cannot open direct model reader: "+name);
        size=length.QuadPart;
#else
        handle=::open(name.c_str(),O_RDONLY|(mana_engine_storage::direct_io()?O_DIRECT:0));if(handle<0)throw std::runtime_error("cannot open direct model reader");
        size=lseek(handle,0,SEEK_END);
#endif
    }
    void read(uint64_t at,void * dst,size_t count) {
        if(at>=size||count>256*1024*1024ull)throw std::runtime_error("invalid direct read range");
        mana_engine_storage::controller::read_scope measured(storage&&storage->enabled()?storage.get():nullptr,count);
#ifdef _WIN32
        OVERLAPPED ov={};ov.Offset=(DWORD)at;ov.OffsetHigh=(DWORD)(at>>32);ov.hEvent=CreateEventW(nullptr,TRUE,FALSE,nullptr);
        if(!ov.hEvent)throw std::runtime_error("cannot create I/O completion event");
        DWORD got=0;BOOL ok=ReadFile(handle,dst,(DWORD)count,&got,&ov);
        if(!ok&&GetLastError()==ERROR_IO_PENDING)ok=GetOverlappedResult(handle,&ov,&got,TRUE);
        DWORD error=ok?0:GetLastError();CloseHandle(ov.hEvent);
        if(!ok||got<std::min<uint64_t>(count,size-at))throw std::runtime_error("direct model read failed: "+std::to_string(error));
#else
        ssize_t got=pread(handle,dst,count,at);
        if(got<0||(uint64_t)got<std::min<uint64_t>(count,size-at))throw std::runtime_error("direct model read failed");
#endif
        measured.success=true;
    }
    ~file(){
#ifdef _WIN32
        if(handle!=INVALID_HANDLE_VALUE)CloseHandle(handle);
#else
        if(handle>=0)::close(handle);
#endif
    }
};
struct tensor {std::shared_ptr<file> source;uint64_t offset=0,bytes=0;size_t count=0;};
struct key {
    const file * source;uint64_t offset;size_t bytes;
    bool operator==(const key & b)const{return source==b.source&&offset==b.offset&&bytes==b.bytes;}
};
struct hash {size_t operator()(const key & k)const{return mana_engine41_cache_hash::value((uintptr_t)k.source,k.offset,k.bytes);}};
#define MANA_ENGINE_QWEN_ARENA_RECOVERY
#include "host_cache.inc"
struct upload_slot {
    std::shared_ptr<block> direct_lease;
    ggml_backend_buffer_t buffer=nullptr;
    ggml_backend_event_t event=nullptr;
    bool pending=false;
    static constexpr size_t capacity=8*1024*1024;
    explicit upload_slot(ggml_backend_t backend) {
        buffer=ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(),capacity);
        if(!buffer)throw std::bad_alloc();
        if(ggml_backend_buffer_get_type(buffer)!=ggml_backend_cuda_host_buffer_type()){
            ggml_backend_buffer_free(buffer);buffer=nullptr;
            throw std::runtime_error("page-locked staging allocation failed; cannot enable asynchronous upload pipeline");
        }
        event=ggml_backend_event_new(ggml_backend_get_device(backend));
        if(!event){ggml_backend_buffer_free(buffer);throw std::runtime_error("CUDA copy events unavailable");}
    }
    void wait(){if(pending){ggml_backend_event_synchronize(event);pending=false;}direct_lease.reset();}
    ~upload_slot(){wait();ggml_backend_event_free(event);ggml_backend_buffer_free(buffer);}
};
struct prefetch_batch {
    std::vector<std::shared_ptr<block>> leases;
    std::vector<std::future<void>> jobs;
};
struct device_resident {
    mana_engine41_device_group* gpu=nullptr;
    std::vector<std::shared_ptr<block>> leases;
    std::vector<std::vector<ggml_tensor*>> weights;
    bool demand=false;
    std::exception_ptr failure;
    ~device_resident(){mana_engine41_device_destroy(gpu);}
};
struct state {
    uint64_t retired_device_stats[4]={},retired_audit_bytes=0;
    uint64_t gpu_map_exports=0,prefill_cache_reused_bytes=0;
    uint64_t unmapped_demand_groups=0,resident_route_promotions=0;
    std::unordered_map<const ggml_tensor*,std::unique_ptr<device_resident>> device_groups;
    std::unordered_map<std::string,tensor> tensors;
    void*storage_presence_host=nullptr;const unsigned*storage_presence_device=nullptr;
    struct storage_binding {std::atomic<unsigned>*mask;unsigned bit;};
    std::unordered_map<key,std::vector<storage_binding>,hash> storage_bindings,presence_bindings;
    cache experts,engram;
    size_t full_expert_bytes=0,full_expert_entries=0;
    void* demand_stage=nullptr;const uint8_t* demand_mapped=nullptr;
    size_t demand_stride=0,demand_stage_bytes=0;
    std::atomic<uint64_t> demand_calls{0},demand_blocks{0},demand_ns{0},demand_staged_bytes{0};
    std::atomic<uint64_t> demand_lookup_ns{0},demand_wait_ns{0},demand_publish_ns{0},demand_copy_ns{0};
    std::atomic<uint64_t> demand_cpu_only_bytes{0},demand_mapped_bytes{0},demand_tasks{0},demand_duplicates{0};
    std::unique_ptr<pool> io;
    std::vector<std::unique_ptr<upload_slot>> upload_ring;
    std::vector<std::shared_ptr<block>> direct_uploads;
    std::atomic<uint64_t> direct_h2d_bytes{0};
    std::shared_ptr<prefetch_batch> prefetch;
    std::atomic<size_t> ram_ceiling{0},ram_headroom{0},ram_available{0};
    std::atomic<bool> adaptive{false},stop_monitor{false};
    std::mutex ram_control; bool residency_active=false;
    std::mutex monitor_mutex;
    std::condition_variable monitor_wake;
    std::thread monitor;
    std::unique_ptr<upload_slot> route_buffer;
    std::atomic<uint64_t> route_wait_ns{0},route_fetches{0},upload_calls{0},stage_copy_ns{0};
    std::atomic<uint64_t> prefetch_requests{0},prefetch_hit_skips{0};
    std::atomic<uint64_t> prefetch_queued_bytes{0},prefetch_window_skipped_bytes{0};
    std::atomic<uint64_t> engram_gather_ns{0},engram_gather_calls{0},engram_gather_rows{0},engram_gather_tasks{0};
    std::atomic<uint64_t> engram_issue_ns{0},engram_wait_ns{0},engram_prepare_ns{0};
    std::atomic<uint64_t> engram_batch_calls{0},engram_batch_unique{0},engram_batch_duplicates{0};
    std::atomic<uint64_t> engram_small_ns{0},engram_small_calls{0},engram_small_rows{0},engram_small_tasks{0};
    ~state(){stop_monitor=true;monitor_wake.notify_all();if(monitor.joinable())monitor.join();experts.set_residency_observer({});mana_engine41_demand_stage_destroy(storage_presence_host);mana_engine41_demand_stage_destroy(demand_stage);}
    std::atomic<uint64_t> upload_read_ns{0},upload_slot_wait_ns{0},upload_submit_ns{0};
    size_t next_upload=0;
    std::atomic<uint64_t> uploaded_bytes{0}, gpu_hits{0}, gpu_misses{0};
};
std::unique_ptr<state> current;
const tensor * find(const ggml_tensor * t) {
    if(!current)return nullptr;
    auto it=current->tensors.find(t->name);return it==current->tensors.end()?nullptr:&it->second;
}
struct range {std::shared_ptr<block> storage;const uint8_t * data;};
range read(const tensor & t,size_t offset,size_t size,bool engram=false,bool cuda_allowed=true) {
    if(offset>t.bytes||size>t.bytes-offset)throw std::runtime_error("expert/Engram range exceeds tensor");
    uint64_t pos=t.offset+offset,begin=pos&~4095ull;size_t amount=(size_t)((pos+size+4095)&~4095ull)-begin;
    auto data=(engram?current->engram:current->experts).acquire(t.source,begin,amount,cuda_allowed);
    if(!engram&&cuda_allowed&&current->experts.register_host)data->try_pin(true);
    return {data,data->data+pos-begin};
}
}
void configure(const std::string & manifest,size_t ram_bytes,size_t engram_bytes,int io_threads,bool retained) {
    if(current)throw std::runtime_error("only one MANA_ENGINE V4.1 session per process");
    if(io_threads<1||io_threads>32)throw std::runtime_error("invalid I/O worker count");
    storage_control=std::make_shared<mana_engine_storage::controller>(io_threads,mana_engine_storage::configured_mode());
    std::ifstream stream(manifest);json m;stream>>m;
    const std::string architecture=m.at("architecture");
    if(m.at("schema")!=1||(architecture!="deepseek41"&&architecture!="deepseek4"&&architecture!="gpt-oss"&&architecture!="minimax-m2"&&architecture!="mimo2"&&architecture!="glm5-next"&&architecture!="qwen4exp"))throw std::runtime_error("invalid runtime manifest");
    auto s=std::make_unique<state>();s->experts.capacity=ram_bytes;s->experts.retained=retained;s->experts.register_host=true;s->engram.capacity=engram_bytes;
    const char*policy=std::getenv("MANA_ENGINE41_PHASE_CACHE");
    s->experts.phase_policy=retained&&policy&&std::atoi(policy)>0;
    if(storage_control->retention_enabled())s->experts.refill_cost=[c=storage_control](size_t n){return c->retention_multiplier(n);};
    if(storage_control->prefetch_enabled())s->experts.prefetch_observer=[c=storage_control](size_t n,bool used,double lead){c->prefetch_outcome(n,used,lead);};
    std::unordered_map<std::string,std::shared_ptr<file>> files;
    for(auto & x:m.at("tensors")){
        std::string name=x.at("name");if(name.find("_exps.weight")==std::string::npos&&name!="per_layer_token_embd.weight")continue;
        std::string path=x.at("file");auto & source=files[path];if(!source)source=std::make_shared<file>(path);
        uint64_t offset=x.at("offset"),bytes=x.at("bytes");if(!bytes||offset>source->size||bytes>source->size-offset)throw std::runtime_error("truncated model tensor");
        if(name.find("_exps.weight")!=std::string::npos){
            size_t count=x.at("shape").at(0).get<size_t>();
            if(!count||bytes%count)throw std::runtime_error("invalid expert geometry");
            size_t stride=bytes/count;s->full_expert_entries+=count;
            for(size_t e=0;e<count;++e){uint64_t pos=offset+e*stride;
                s->full_expert_bytes+=((pos+stride+4095)&~4095ull)-(pos&~4095ull);}
        }
        if(!s->tensors.emplace(name,tensor{source,offset,bytes,name.find("_exps.weight")!=std::string::npos?x.at("shape").at(0).get<size_t>():0}).second)throw std::runtime_error("duplicate runtime tensor");
    }
    s->io=std::make_unique<pool>(io_threads,storage_control->prefetch_enabled());current=std::move(s);
}
bool active(){return !!current;}
static bool metadata_detach_ok=false;
static uint64_t metadata_reserved_bytes=0,metadata_shards=0,metadata_tensors=0;
void record_metadata_reservation(size_t bytes,size_t tensors){metadata_reserved_bytes+=bytes;++metadata_shards;metadata_tensors+=tensors;}
bool metadata_detach_allowed(){return current&&metadata_detach_ok;}
void allow_metadata_detach(bool yes){metadata_detach_ok=yes;}
bool managed_payload(const ggml_tensor*t){auto*d=current?find(t):nullptr;return d&&d->bytes==ggml_nbytes(t);}
#include "../../deepseek41/expert_trace.inc"
#include "storage_presence.inc"
void cache_phase(bool decode){if(current){if(storage_control)storage_control->phase(decode);current->experts.phase(decode);expert_trace_phase(decode);}}
static bool allow_lazy=true;
void lazy_loading(bool enabled){allow_lazy=enabled;}
bool lazy_expert(const std::string & name){return current&&allow_lazy&&name.find("_exps.weight")!=std::string::npos&&mana_engine_lazy_expert_layer(name);}
static size_t available_ram() {
#ifdef _WIN32
    MEMORYSTATUSEX m={};m.dwLength=sizeof(m);
    if(!GlobalMemoryStatusEx(&m))return SIZE_MAX;return (size_t)std::min(m.ullAvailPhys,m.ullAvailPageFile);
#else
    return mana_engine_linux::available_ram();
#endif
}
static void adjust_ram(state * s) {
    std::lock_guard<std::mutex> guard(s->ram_control);if(s->residency_active)return;
    size_t available=available_ram();if(available==SIZE_MAX)return;
    s->ram_available=available;size_t resident=s->experts.resident(),ceiling=s->ram_ceiling.load();
    size_t target=mana_engine41_ram_target::calculate(resident,available,s->ram_headroom.load(),ceiling);
    size_t old=s->experts.limit();size_t hysteresis=std::min<size_t>(64*1024*1024,std::max<size_t>(4096,ceiling/64));
    if(target<old||(target>old&&(target-old>=hysteresis||target==ceiling)))s->experts.resize(target);
    pin_limit=std::min(pin_ceiling.load(),s->experts.limit());
}
void profiler(bool start){mana_engine41_profiler_toggle(start);}
void enable_pinned_ram(size_t ceiling){const char*enabled=std::getenv("MANA_ENGINE_QWEN_PINNED_ARENA");
    if(enabled&&std::atoi(enabled)>0&&!registered_expert_arena&&current&&current->experts.limit()>2ull*1024*1024*1024){
        if(!current||current->adaptive)throw std::runtime_error("expert arena requires fixed managed capacity");
        const char*slack_env=std::getenv("MANA_ENGINE_QWEN_ARENA_SLACK_MIB");const size_t n=current->experts.limit(),slack=size_t(slack_env?std::clamp(std::atoi(slack_env),128,2048):2048)<<20;if(n<=slack)throw std::runtime_error("expert arena too small");
        registered_expert_arena=std::make_shared<expert_arena>(n);current->experts.resize(n-slack);
        const char*reuse=std::getenv("MANA_ENGINE_EXPERT_SIZE_REUSE");current->experts.set_size_reuse(!reuse||std::atoi(reuse)>0);
    }pin_ceiling=ceiling;pin_limit=current?std::min(ceiling,current->experts.limit()):ceiling;}
void enable_adaptive_ram(size_t ceiling,size_t headroom){
    if(!current)return;current->ram_ceiling=ceiling;current->ram_headroom=headroom;current->adaptive=true;
    adjust_ram(current.get());state * s=current.get();
    if(s->monitor.joinable())return;
    s->monitor=std::thread([s]{
        std::unique_lock<std::mutex> lock(s->monitor_mutex);
        while(!s->monitor_wake.wait_for(lock,std::chrono::milliseconds(500),[s]{return s->stop_monitor.load();})){
            lock.unlock();adjust_ram(s);lock.lock();
        }
    });
}
void set_ram_limit(size_t ceiling){
    if(!current)return;current->ram_ceiling=ceiling;
    if(current->adaptive)adjust_ram(current.get());else {current->experts.resize(ceiling);pin_limit=std::min(pin_ceiling.load(),ceiling);}
}
std::string preload_experts(void (*progress)(size_t,size_t)){
    if(!current)return "{}";
    auto start=std::chrono::steady_clock::now();auto * s=current.get();
    if(s->experts.limit()<s->full_expert_bytes)
        return json{{"status","skipped-insufficient-cache-capacity"},{"required_bytes",s->full_expert_bytes},{"capacity_bytes",s->experts.limit()},{"ms",0}}.dump();
    struct request {const tensor * source;size_t offset,bytes;};std::vector<request> requests;
    for(auto & item:s->tensors){if(item.first.find("_exps.weight")==std::string::npos)continue;
        auto & t=item.second;
        // V4.1's registered expert matrices all use the same expert count.
        // Store geometry explicitly rather than inferring it from quantization.
        size_t count=t.count,stride=t.bytes/count;
        for(size_t e=0;e<count;++e)requests.push_back({&t,e*stride,stride});
    }
    std::sort(requests.begin(),requests.end(),[](const request & a,const request & b){
        if(a.source->source.get()!=b.source->source.get())return std::less<const file *>()(a.source->source.get(),b.source->source.get());
        return a.source->offset+a.offset<b.source->offset+b.offset;
    });
    size_t completed=0;auto last=start;
    for(size_t at=0;at<requests.size();at+=32){
        if(s->experts.limit()<s->full_expert_bytes)break;
        std::vector<std::future<void>> jobs;
        for(size_t i=at;i<std::min(at+32,requests.size());++i){auto r=requests[i];
            jobs.push_back(s->io->submit([r]{read(*r.source,r.offset,r.bytes);}));}
        for(auto & job:jobs){job.get();++completed;}
        auto now=std::chrono::steady_clock::now();
        if(progress&&(now-last>=std::chrono::seconds(5)||completed==requests.size())){progress(completed,requests.size());last=now;}
    }
    auto stats=s->experts.stats();bool resident=stats["entries"].get<size_t>()==s->full_expert_entries;
    return json{{"status",resident?"resident":"stopped-memory-pressure"},{"completed_blocks",completed},{"total_blocks",requests.size()},
        {"required_bytes",s->full_expert_bytes},{"resident_bytes",stats["resident_bytes"]},
        {"ms",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()}}.dump();
}
static bool all_experts_mapped(){
    if(!current||pin_bytes.load()<current->full_expert_bytes)return false;
    std::lock_guard<std::mutex> lock(current->experts.mutex);
    if(current->experts.entries.size()!=current->full_expert_entries)return false;
    for(const auto&entry:current->experts.entries)if(!entry.second.value->mapped.load())return false;
    return true;
}
void release_uploads(bool graph_boundary){
    hybrid_release();
    if(!current)return;current->direct_uploads.clear();drain_retired();
    // Per-layer host callbacks can have later graph consumers. Revoke full-model
    // leases only at a synchronized graph boundary, never inside such a callback.
    if(graph_boundary){
        bool full=experts_resident();
        if(!full)hybrid_clear_execution_cache();
        bool has_demand=false;
        if(full)for(const auto&entry:current->device_groups)has_demand|=entry.second&&entry.second->demand;
        bool mapped=has_demand&&all_experts_mapped();
        std::vector<const ggml_tensor*> drop;
        for(auto& entry:current->device_groups){if(!entry.second)continue;auto&group=*entry.second;
            if(group.failure)std::rethrow_exception(group.failure);
            if(group.demand){group.leases.clear();
                if(mapped){drop.push_back(entry.first);++current->resident_route_promotions;}}
            else if(!full)drop.push_back(entry.first);
        }
        for(auto*bank:drop)device_route_drop(bank);
        drain_retired();
    }
    if(!current->prefetch)return;
    auto batch=std::move(current->prefetch);std::exception_ptr failure;
    for(auto & task:batch->jobs){try{task.get();}catch(...){if(!failure)failure=std::current_exception();}}
    if(failure)std::rethrow_exception(failure);
}
void shutdown(){hybrid_shutdown();if(current){release_uploads(true);current->stop_monitor=true;current->monitor_wake.notify_all();
    if(current->monitor.joinable())current->monitor.join();current->device_groups.clear();current->io.reset();current.reset();drain_retired();registered_expert_arena.reset();}}
static bool verify_gpu_enabled=false;
void device_route_drop(const ggml_tensor*bank){
    if(current){auto it=current->device_groups.find(bank);if(it!=current->device_groups.end()){
        if(it->second){
            uint64_t audit[2];mana_engine41_device_audit_stats(it->second->gpu,audit);
            if(audit[1])throw std::runtime_error("captured expert byte audit failed");
            current->retired_audit_bytes+=audit[0];
            uint64_t counters[4];mana_engine41_device_stats(it->second->gpu,counters);
            for(int i=0;i<4;++i)current->retired_device_stats[i]+=counters[i];
        }
        current->device_groups.erase(it);
    }}
}
// The caller has synchronized the backend before reading this mirror. Large
// prefill batches only read banks; a decode route invalidates their host mirror.
bool device_route_export(const ggml_tensor*bank,const std::vector<int32_t>&layers,const std::vector<int32_t*>&maps,int experts){
    if(!current)return false;auto it=current->device_groups.find(bank);
    if(it==current->device_groups.end()||!it->second)return false;
    std::vector<int32_t> values(layers.size()*experts);
    mana_engine41_device_export(it->second->gpu,values.data(),values.size());
    for(size_t i=0;i<layers.size();++i){int il=layers[i];
        if(il<0||size_t(il)>=maps.size()||!maps[il])throw std::runtime_error("invalid host cache mirror layer");
        std::copy_n(values.data()+i*experts,experts,maps[il]);
    }
    ++current->gpu_map_exports;return true;
}
void record_prefill_cache(size_t bytes){if(current)current->prefill_cache_reused_bytes+=bytes;}
void verify_prefill_cache(ggml_backend_t backend,const ggml_tensor*source,ggml_tensor*bank,int64_t expert,int64_t count,const int32_t*slots){
    if(!verify_gpu_enabled)return;std::vector<int32_t> ids(count);
    for(int64_t i=0;i<count;++i)ids[i]=(int32_t)(expert+i);
    verify_selected(backend,{const_cast<ggml_tensor*>(source)},{bank},ids,slots);
}
// Runs as a CUDA graph host node. All calls below are CPU/I/O only. Existing
// mapped cache blocks are borrowed directly; pageable faults use a fixed bank.
static void demand_service(void* owner,mana_engine41_demand_request* request){
    auto& group=*static_cast<device_resident*>(owner);
    const auto started=std::chrono::steady_clock::now();
    auto elapsed=[](auto begin,auto end){return std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count();};
    try {
        if(group.failure)std::rethrow_exception(group.failure);
        if(request->layer<0||size_t(request->layer)>=group.weights.size()||request->count<1||request->count>MANA_ENGINE41_BATCH_POSITIONS)
            throw std::runtime_error("invalid partial route request");
        const auto&weights=group.weights[request->layer];
        update_storage_layer(request->global_layer,weights);
        const bool tracing=expert_trace_stream()!=nullptr;
        const uint64_t trace_before=tracing?current->experts.read_bytes.load():0;
        static const bool duplicate_priority=[](){const char*x=std::getenv("MANA_ENGINE41_HOST_GPU_DUPLICATE_PRIORITY");return x&&std::atoi(x)>0;}();
        if(duplicate_priority){
            std::vector<key> gpu_hits;gpu_hits.reserve(size_t(request->count)*3);
            for(int i=0;i<request->count;++i)if(request->need[i]==0){
                int e=request->ids[i];if(e<0||e>=weights[0]->ne[2])throw std::runtime_error("invalid duplicate-priority route");
                for(int p=0;p<3;++p){const auto*w=weights[p];const auto*t=find(w);if(!t)throw std::runtime_error("missing duplicate-priority descriptor");
                    uint64_t pos=t->offset+e*w->nb[2],begin=pos&~4095ull;
                    size_t amount=((pos+w->nb[2]+4095)&~4095ull)-begin;
                    gpu_hits.push_back({t->source.get(),begin,amount});}
            }
            current->experts.note_gpu_hits(gpu_hits);
        }

        group.leases.clear();group.leases.reserve(size_t(request->count)*3);
        std::vector<range> spans(size_t(request->count)*3);
        std::vector<std::future<void>> jobs;jobs.reserve(spans.size());
        int canonical[MANA_ENGINE41_BATCH_POSITIONS],needs[MANA_ENGINE41_BATCH_POSITIONS]={};
        for(int i=0;i<request->count;++i){
            int e=request->ids[i];if(e<0||e>=weights[0]->ne[2])throw std::runtime_error("invalid partial expert ID");
            canonical[i]=i;
            for(int j=0;j<i;++j)if(request->ids[j]==e){canonical[i]=canonical[j];++current->demand_duplicates;break;}
            needs[canonical[i]]|=request->need[i];
        }
        int supply_index[MANA_ENGINE41_BATCH_POSITIONS];for(int i=0;i<request->count;++i)supply_index[i]=i;
        if(storage_control&&storage_control->placement_enabled())std::stable_sort(supply_index,supply_index+request->count,[&](int a,int b){return bool(needs[a]&MANA_ENGINE41_DEMAND_CPU)>bool(needs[b]&MANA_ENGINE41_DEMAND_CPU);});
        const char*early_env=std::getenv("MANA_ENGINE_QWEN_EARLY_CPU");
        bool early_cpu=early_env&&std::atoi(early_env)>0;
        int cpu_blocks=0;for(int i=0;i<request->count;++i)if(canonical[i]==i&&(needs[i]&MANA_ENGINE41_DEMAND_CPU))cpu_blocks+=3;
        std::atomic<int> cpu_pending{cpu_blocks};
        if(early_cpu&&!cpu_blocks)request->cpu_ready.store(request->generation,std::memory_order_release);
        // Each worker owns a distinct span and staging slot. It can copy a RAM
        // hit while other workers read SSD misses; there is no read-all barrier
        // before copying. No CUDA calls are made by this host node or its team.
        auto publish=[&](size_t at){
            auto&a=spans[at];const size_t bytes=weights[at%3]->nb[2];
            if(early_cpu&&(needs[at/3]&MANA_ENGINE41_DEMAND_CPU)){
                hybrid_set_device_weight(request->global_layer,request->ids[at/3],int(at%3),a.data);
                // Each payload remains leased in spans, then group.leases,
                // until the serialized model stream has consumed both branches.
                if(cpu_pending.fetch_sub(1,std::memory_order_acq_rel)==1)
                    request->cpu_ready.store(request->generation,std::memory_order_release);
            }
            if(!(needs[at/3]&MANA_ENGINE41_DEMAND_GPU)){current->demand_cpu_only_bytes+=bytes;return;}
            if(a.storage->mapped){request->pointers[at]=a.storage->mapped.load()+(a.data-a.storage->data);current->demand_mapped_bytes+=bytes;return;}
            const size_t offset=at*current->demand_stride;auto begin=std::chrono::steady_clock::now();
            std::memcpy((uint8_t*)current->demand_stage+offset,a.data,bytes);
            current->demand_copy_ns+=elapsed(begin,std::chrono::steady_clock::now());
            request->pointers[at]=current->demand_mapped+offset;current->demand_staged_bytes+=bytes;
        };
        const char*batch_env=std::getenv("MANA_ENGINE_QWEN_BATCH_IO");
        bool batch_io=batch_env&&std::atoi(batch_env)>0;
        std::vector<std::function<void()>> pending_jobs;pending_jobs.reserve(spans.size());
        auto enqueue=[&](std::function<void()> fn){
            if(batch_io)pending_jobs.emplace_back(std::move(fn));
            else jobs.emplace_back(current->io->submit(std::move(fn)));
        };
        std::exception_ptr error;
        try {for(int position=0;position<request->count;++position)if(int i=supply_index[position];canonical[i]==i&&needs[i]){
            int e=request->ids[i];
            for(int p=0;p<3;++p){const auto*w=weights[p];const auto*t=find(w);
                if(!t)throw std::runtime_error("missing partial expert descriptor");
                const size_t at=size_t(i)*3+p;uint64_t pos=t->offset+e*w->nb[2],begin=pos&~4095ull;
                size_t amount=((pos+w->nb[2]+4095)&~4095ull)-begin;
                // Preserve the previous peek+acquire retention credit while
                // combining its two locks into one atomic lease acquisition.
                auto ready=current->experts.acquire_ready({t->source.get(),begin,amount},2,true);
                if(ready){spans[at]={ready,ready->data+pos-begin};
                    if(ready->mapped||!(needs[i]&MANA_ENGINE41_DEMAND_GPU)){publish(at);continue;}}
                enqueue([&,at,t,w,e]{
                    if(!spans[at].storage)spans[at]=read(*t,e*w->nb[2],w->nb[2],false,false);
                    publish(at);
                });++current->demand_tasks;
            }
        }}catch(...){error=std::current_exception();}
        if(batch_io&&!error)jobs=current->io->submit_batch(std::move(pending_jobs));
        auto submitted=std::chrono::steady_clock::now();
        current->demand_lookup_ns+=elapsed(started,submitted);
        // Drain every submitted task even on error: its captures refer to this
        // stack. Reserved futures and leases also make allocation failure safe.
        for(auto&job:jobs)try{job.get();}catch(...){if(!error)error=std::current_exception();}
        auto fetched=std::chrono::steady_clock::now();current->demand_wait_ns+=elapsed(submitted,fetched);
        if(error)std::rethrow_exception(error);
        for(int i=0;i<request->count;++i){int first=canonical[i];
            if(first!=i){for(int p=0;p<3;++p)request->pointers[i*3+p]=request->pointers[first*3+p];continue;}
            if(!needs[i])continue;
            for(int p=0;p<3;++p){auto&a=spans[size_t(i)*3+p];
                if(!a.storage)throw std::runtime_error("missing partial expert payload");
                if(!early_cpu&&(needs[i]&MANA_ENGINE41_DEMAND_CPU)&&request->global_layer>=0)
                    hybrid_set_device_weight(request->global_layer,request->ids[i],p,a.data);
                group.leases.push_back(std::move(a.storage));++current->demand_blocks;
            }
        }
        auto finished=std::chrono::steady_clock::now();current->demand_publish_ns+=elapsed(fetched,finished);
        ++current->demand_calls;current->demand_ns+=elapsed(started,finished);
        if(tracing)expert_trace_demand(weights,request,trace_before,elapsed(started,finished));
    }catch(...){group.failure=std::current_exception();request->error=1;request->cpu_ready.store(request->generation|(1ull<<63),std::memory_order_release);}
}
static mana_engine41_device_group* prepare_device_group(const std::vector<std::vector<ggml_tensor*>>&weights,
 const std::vector<ggml_tensor*>&banks,int slots){
    auto & group=current->device_groups[banks[0]];
    if(!group){
        auto candidate=std::make_unique<device_resident>();candidate->weights=weights;
        int experts=(int)weights[0][0]->ne[2];std::vector<const void*> pointers(weights.size()*experts*3,nullptr);
        std::vector<std::vector<const void*>> host_pointers(weights.size(),std::vector<const void*>(experts*3,nullptr));
        candidate->demand=!experts_resident();
        const char*mode=std::getenv("MANA_ENGINE41_PARTIAL_ROUTE");
        if(candidate->demand&&mode&&std::atoi(mode)==0)return nullptr;
        if(!candidate->demand){
            bool mapped=true;
            for(size_t l=0;l<weights.size()&&mapped;++l)for(int e=0;e<experts&&mapped;++e)for(int p=0;p<3;++p){
                const auto*w=weights[l][p];const auto*t=find(w);if(!t)return nullptr;
                uint64_t pos=t->offset+e*w->nb[2],begin=pos&~4095ull;
                size_t bytes=((pos+w->nb[2]+4095)&~4095ull)-begin;
                auto a=current->experts.acquire_ready({t->source.get(),begin,bytes});
                // Pressure may change residency after the initial check. Never
                // read the whole model here or expose an unmapped GPU pointer.
                if(!a||!a->mapped.load()){mapped=false;break;}
                host_pointers[l][e*3+p]=a->data+pos-begin;
                pointers[(l*experts+e)*3+p]=a->mapped.load()+pos-begin;candidate->leases.push_back(a);
            }
            if(!mapped){
                if(mode&&std::atoi(mode)==0)return nullptr;
                candidate->demand=true;candidate->leases.clear();
                std::fill(pointers.begin(),pointers.end(),nullptr);
                for(auto&row:host_pointers)std::fill(row.begin(),row.end(),nullptr);
                ++current->unmapped_demand_groups;
            }
        }
        if(candidate->demand&&!current->demand_stage){
            size_t stride=0;for(auto&item:current->tensors)if(item.second.count)stride=std::max(stride,item.second.bytes/item.second.count);
            current->demand_stride=(stride+4095)&~size_t(4095);
            current->demand_stage_bytes=current->demand_stride*MANA_ENGINE41_BATCH_POSITIONS*3;
            const void*mapped=nullptr;current->demand_stage=mana_engine41_demand_stage_create(current->demand_stage_bytes,&mapped);
            current->demand_mapped=(const uint8_t*)mapped;
        }
        void*dest[3];size_t stride[3];for(int p=0;p<3;++p){dest[p]=banks[p]->data;stride[p]=banks[p]->nb[2];}
        candidate->gpu=mana_engine41_device_create(pointers.data(),(int)weights.size(),experts,slots,dest,stride);
        if(candidate->demand)mana_engine41_device_enable_demand(candidate->gpu,demand_service,candidate.get(),verify_gpu_enabled);
        if(hybrid_quota())for(size_t l=0;l<weights.size();++l){int il=-1;
            if(std::sscanf(weights[l][0]->name,"blk.%d.",&il)!=1)throw std::runtime_error("invalid device split layer");
            hybrid_bind_device(il,host_pointers[l]);
        }
        group=std::move(candidate);
        initialize_storage_presence();
        for(auto&w:weights){int il=-1;if(std::sscanf(w[0]->name,"blk.%d.",&il)==1)update_storage_layer(il,w);}
    }
    return group->gpu;
}
bool device_route(ggml_backend_t backend,const std::vector<std::vector<ggml_tensor*>>& weights,
 const std::vector<ggml_tensor*>& banks,int slots,int layer,const ggml_tensor*ids,ggml_tensor*dst,const ggml_tensor*activation) {
    const char*mode=std::getenv("MANA_ENGINE41_DEVICE_ROUTE");
    if(split_layers||!current||!backend||!ids||!dst||!mode||std::strcmp(mode,"1")||banks.size()!=3)return false;
    if(!experts_resident()&&ggml_nelements(ids)>MANA_ENGINE41_BATCH_POSITIONS)return false;
    int global_layer=-1;
    if(hybrid_quota()){
        if(!activation||ggml_nelements(ids)<MANA_ENGINE41_ROUTED_EXPERTS||ggml_nelements(ids)%MANA_ENGINE41_ROUTED_EXPERTS||ggml_nelements(ids)>(hybrid_batch_enabled()?MANA_ENGINE41_BATCH_POSITIONS:MANA_ENGINE41_ROUTED_EXPERTS)||std::sscanf(weights[layer][0]->name,"blk.%d.",&global_layer)!=1)return false;
    }
    auto*group=prepare_device_group(weights,banks,slots);if(!group)return false;
    if(current->device_groups.at(banks[0])->demand&&ggml_nelements(ids)>MANA_ENGINE41_BATCH_POSITIONS)return false;
    if(hybrid_quota())hybrid_bind_device(global_layer,{});
    mana_engine41_device_route(group,backend,ids,dst,layer,activation,global_layer,
        hybrid_cpu_cost(global_layer),hybrid_quota(),hybrid_automatic());
    if(verify_gpu_enabled){
        std::vector<int32_t> selected(ggml_nelements(ids)),slots_of(weights[layer][0]->ne[2]);
        ggml_backend_tensor_get_async(backend,ids,selected.data(),0,selected.size()*sizeof(int32_t));
        ggml_backend_tensor_get_async(backend,dst,slots_of.data(),0,slots_of.size()*sizeof(int32_t));
        ggml_backend_synchronize(backend);
        selected.erase(std::remove_if(selected.begin(),selected.end(),[&](int e){return slots_of[e]==slots;}),selected.end());
        try{verify_selected(backend,weights[layer],banks,selected,slots_of.data());}catch(const std::exception&e){throw std::runtime_error(std::string("device-route audit: ")+e.what());}
    }
    return true;
}
bool graph_route_enabled(){const char*m=std::getenv("MANA_ENGINE41_GRAPH_ROUTE");return !split_layers&&current&&m&&std::atoi(m)>0;}
uint64_t graph_route_epoch(){return graph_route_enabled()?(mana_engine41_device_epoch()<<2)|(experts_resident()?1:0)|(verify_gpu_enabled?2:0):0;}
bool prepare_graph_route(mana_engine41_graph_route&route,ggml_backend_t backend,
 const std::vector<std::vector<ggml_tensor*>>&weights,const std::vector<ggml_tensor*>&banks,int slots,int layer){
    if(!graph_route_enabled()||banks.size()!=3)return false;
    int il=-1;if(std::sscanf(weights[layer][0]->name,"blk.%d.",&il)!=1)return false;
    auto*g=prepare_device_group(weights,banks,slots);if(!g)return false;
    route.group=g;route.backend=backend;route.layer=layer;route.global_layer=il;
    route.quota=hybrid_quota();route.automatic=hybrid_automatic();route.cpu_ns=hybrid_cpu_cost(il);route.audit=verify_gpu_enabled;
    if(route.quota)hybrid_bind_device(il,{});
    return true;
}
void fetch_ids(ggml_backend_t backend,const ggml_tensor * source,int32_t * output,size_t count){
    if(!current||split_layers){ggml_backend_tensor_get_async(backend,source,output,0,count*sizeof(int32_t));ggml_backend_synchronize(backend);return;}
    if(count>upload_slot::capacity/sizeof(int32_t))throw std::runtime_error("route readback exceeds buffer");
    if(!current->route_buffer)current->route_buffer.reset(new upload_slot(backend));
    auto & slot=*current->route_buffer;slot.wait();void * pinned=ggml_backend_buffer_get_base(slot.buffer);
    auto start=std::chrono::steady_clock::now();ggml_backend_tensor_get_async(backend,source,pinned,0,count*sizeof(int32_t));
    ggml_backend_event_record(slot.event,backend);slot.pending=true;slot.wait();
    current->route_wait_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
    current->route_fetches++;std::memcpy(output,pinned,count*sizeof(int32_t));
}
static upload_slot & next_upload_slot(ggml_backend_t backend){
    size_t index=current->next_upload++%8;
    if(index>=current->upload_ring.size())current->upload_ring.emplace_back(new upload_slot(backend));
    auto & slot=*current->upload_ring[index];auto started=std::chrono::steady_clock::now();slot.wait();
    current->upload_slot_wait_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count();return slot;
}
static void submit_upload(ggml_backend_t backend,ggml_tensor * dst,upload_slot & slot,size_t offset,size_t bytes){
    ggml_backend_tensor_set_async(backend,dst,ggml_backend_buffer_get_base(slot.buffer),offset,bytes);
    ggml_backend_event_record(slot.event,backend);slot.pending=true;current->uploaded_bytes+=bytes;current->upload_calls++;
}
void upload_selected(ggml_backend_t backend,const ggml_tensor * src,ggml_tensor * dst,
                     const std::vector<std::pair<int32_t,int32_t>> & selections){
    const tensor * t=find(src);if(!t)throw std::runtime_error("unregistered selected experts");
    size_t stride=src->nb[2];
    for(const auto & selection:selections){int32_t e=selection.first,slot=selection.second;
        if(e<0||e>=src->ne[2]||slot<0||slot>=dst->ne[2])throw std::runtime_error("invalid expert upload selection");
        auto data=read(*t,e*stride,stride);
        if(split_layers){
            // Complete the copy on the layer's own stream before releasing the host lease.
            ggml_backend_tensor_set_async(backend,dst,data.data,slot*stride,stride);
            ggml_backend_synchronize(backend);
            current->uploaded_bytes+=stride;++current->upload_calls;
        }else if(data.storage->arena){
            auto&hold=next_upload_slot(backend);hold.direct_lease=data.storage;
            ggml_backend_tensor_set_async(backend,dst,data.data,slot*stride,stride);
            ggml_backend_event_record(hold.event,backend);hold.pending=true;
            current->direct_h2d_bytes+=stride;current->uploaded_bytes+=stride;current->upload_calls++;
        }else if(data.storage->pinned){
            current->direct_uploads.push_back(data.storage);current->direct_h2d_bytes+=stride;
            ggml_backend_tensor_set_async(backend,dst,data.data,slot*stride,stride);
            current->uploaded_bytes+=stride;current->upload_calls++;
        }else{
            if(stride>upload_slot::capacity)throw std::runtime_error("expert exceeds pinned staging slot");
            auto & staging=next_upload_slot(backend);auto start=std::chrono::steady_clock::now();
            std::memcpy(ggml_backend_buffer_get_base(staging.buffer),data.data,stride);
            current->stage_copy_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
            submit_upload(backend,dst,staging,slot*stride,stride);
        }
    }
}
static size_t verified_gpu_bytes=0,verified_gpu_spans=0;

void verify_gpu_experts(bool enabled){
    if(verify_gpu_enabled!=enabled){
        mana_engine41_device_invalidate();
        // Audit demand includes GPU hits as well. Rebuild its host-node payload
        // at this synchronized request boundary when the audit mode changes.
        std::vector<const ggml_tensor*> drop;
        if(current)for(auto&entry:current->device_groups)if(entry.second&&entry.second->demand)drop.push_back(entry.first);
        for(auto*bank:drop)device_route_drop(bank);
    }
    verify_gpu_enabled=enabled;
}
void verify_selected(ggml_backend_t backend,const std::vector<ggml_tensor*>& source,
                     const std::vector<ggml_tensor*>& banks,const std::vector<int32_t>& ids,const int32_t* slots){
    if(!verify_gpu_enabled)return;
    std::vector<char> actual;
    for(size_t i=0;i<source.size();++i){
        const auto*w=source[i];const auto*t=find(w);if(!t)throw std::runtime_error("audit source missing");
        size_t stride=w->nb[2];actual.resize(stride);
        for(int e:ids){int slot=slots[e];if(slot<0||slot>=banks[i]->ne[2])throw std::runtime_error("audit slot invalid");
            auto expected=read(*t,e*stride,stride);
            ggml_backend_tensor_get_async(backend,banks[i],actual.data(),slot*stride,stride);ggml_backend_synchronize(backend);
            if(std::memcmp(actual.data(),expected.data,stride)){
                if(const char* dump=std::getenv("MANA_ENGINE41_AUDIT_DUMP")){
                    std::ofstream out(std::string(dump)+".actual",std::ios::binary);out.write(actual.data(),std::min<size_t>(4096,stride));
                    std::ofstream ref(std::string(dump)+".expected",std::ios::binary);ref.write((const char*)expected.data,std::min<size_t>(4096,stride));
                    std::ofstream info(std::string(dump)+".json");info<<json{{"tensor",w->name},{"expert",e},{"slot",slot},{"offset",t->offset+e*stride},{"stride",stride}};
                }
                size_t first=0;while(first<stride&&actual[first]==((const char*)expected.data)[first])++first;
                throw std::runtime_error(std::string("GPU expert bytes differ: ")+w->name+" expert="+std::to_string(e)+" slot="+std::to_string(slot)+" first="+std::to_string(first)+" actual="+std::to_string((unsigned char)actual[first])+" expected="+std::to_string(((const unsigned char*)expected.data)[first])+" stride="+std::to_string(stride));
            }
            verified_gpu_bytes+=stride;++verified_gpu_spans;
        }
    }
}
void upload(ggml_backend_t backend,const ggml_tensor * src,ggml_tensor * dst,size_t offset,size_t size,size_t dst_offset) {

    const tensor * t=find(src);

    if(!t){ggml_backend_tensor_set_async(backend,dst,(const uint8_t*)src->data+offset,dst_offset,size);return;}

    size_t stride=src->nb[2];

    if(!stride||offset%stride)throw std::runtime_error("misaligned expert upload");

    while(size>=stride){
        auto *owner=mana_engine_residency::pool.bound(backend);
        bool hit=false;
        auto *gpu=owner?owner->lookup(src,offset,stride,hit):nullptr;
        if(hit){
            owner->copy(dst,dst_offset,stride,gpu,true);
            size-=stride;offset+=stride;dst_offset+=stride;
            continue;
        }

        auto begin=std::chrono::steady_clock::now();auto b=read(*t,offset,stride);
        auto acquired=std::chrono::steady_clock::now();
        current->upload_read_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(acquired-begin).count();

        if(split_layers){
            if(gpu)owner->stage(dst,dst_offset,stride,gpu,b.data);
            else ggml_backend_tensor_set_async(backend,dst,b.data,dst_offset,stride);
            ggml_backend_synchronize(backend);
            current->uploaded_bytes+=stride;++current->upload_calls;
        }else if(b.storage->arena){
            auto&slot=next_upload_slot(backend);slot.direct_lease=b.storage;
            if(gpu)owner->stage(dst,dst_offset,stride,gpu,b.data);
            else ggml_backend_tensor_set_async(backend,dst,b.data,dst_offset,stride);
            ggml_backend_event_record(slot.event,backend);slot.pending=true;
            current->direct_h2d_bytes+=stride;current->uploaded_bytes+=stride;current->upload_calls++;
        }else if(b.storage->pinned){

            current->direct_uploads.push_back(b.storage);current->direct_h2d_bytes+=stride;

            if(gpu)owner->stage(dst,dst_offset,stride,gpu,b.data);
            else ggml_backend_tensor_set_async(backend,dst,b.data,dst_offset,stride);current->uploaded_bytes+=stride;current->upload_calls++;

        }else{

            auto & slot=next_upload_slot(backend);

            if(stride>upload_slot::capacity)throw std::runtime_error("expert exceeds pinned staging slot");

            void * staging=ggml_backend_buffer_get_base(slot.buffer);auto start=std::chrono::steady_clock::now();std::memcpy(staging,b.data,stride);

            current->stage_copy_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();

            submit_upload(backend,dst,slot,dst_offset,stride);
            if(gpu)owner->copy(dst,dst_offset,stride,gpu,false);

        }

        current->upload_submit_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-acquired).count();
        size-=stride;offset+=stride;dst_offset+=stride;

    }

    if(size){static const uint8_t padding[512]={};if(size>sizeof(padding))throw std::runtime_error("invalid expert padding");ggml_backend_tensor_set_async(backend,dst,padding,dst_offset,size);}

}

void prefetch_experts(const std::vector<ggml_tensor *> & weights,const std::vector<int32_t> & experts){
    if(!mana_engine_storage::expert_prefetch())return;
    if(!current)return;
    size_t capacity=current->experts.limit(),largest=0;for(auto * w:weights)largest=std::max(largest,w->nb[2]+4096);
    if(!largest||capacity<4*largest)return;
    const char*window=std::getenv("MANA_ENGINE_EXPERT_READAHEAD_MIB");if(!window)window=std::getenv("MANA_ENGINE_QWEN_READAHEAD_MIB");size_t requested=window?size_t(std::clamp(std::atoi(window),1,4096))*1024*1024:512*1024*1024;
    size_t limit=std::min<size_t>(requested,capacity/4),planned=0;
    if(storage_control){size_t bytes=0;for(auto*w:weights)bytes+=w->nb[2]+4096;limit=storage_control->window(limit,bytes);}
    struct request {const tensor * t;size_t offset,size;};std::vector<request> reads;
    for(auto * w:weights){const tensor * t=find(w);if(!t)continue;
        for(int32_t e:experts){if(e<0||e>=w->ne[2])throw std::runtime_error("expert index out of bounds");
            uint64_t pos=t->offset+e*w->nb[2],begin=pos&~4095ull;size_t amount=(size_t)((pos+w->nb[2]+4095)&~4095ull)-begin;
            if(current->experts.contains(key{t->source.get(),begin,amount})){current->prefetch_hit_skips++;continue;}
            if(planned+amount>limit){current->prefetch_window_skipped_bytes+=amount;continue;}
            reads.push_back({t,(size_t)e*w->nb[2],w->nb[2]});planned+=amount;
        }
    }
    current->prefetch_queued_bytes+=planned;
    auto batch=std::make_shared<prefetch_batch>();batch->leases.resize(reads.size());current->prefetch=batch;
    for(size_t i=0;i<reads.size();++i){auto r=reads[i];current->prefetch_requests++;
        std::weak_ptr<prefetch_batch> weak=batch;
        batch->jobs.push_back(current->io->submit([weak,i,r]{auto hold=weak.lock();if(hold)hold->leases[i]=read(*r.t,r.offset,r.size).storage;},true));
    }
}
#include "paged_rows.inc"
const void * cpu_acquire(const ggml_tensor * t,int64_t e,void ** handle){
    const tensor * info=find(t);if(!info)return (const uint8_t*)t->data+e*t->nb[2];
    if(e<0||e>=t->ne[2])throw std::runtime_error("CPU expert index out of bounds");
    auto b=read(*info,e*t->nb[2],t->nb[2]);*handle=new std::shared_ptr<block>(b.storage);return b.data;
}
void cpu_release(void * h){delete static_cast<std::shared_ptr<block>*>(h);}
bool experts_resident(){if(!current)return false;std::lock_guard<std::mutex>lock(current->experts.mutex);return current->experts.entries.size()==current->full_expert_entries;}
void record_gpu(size_t hits,size_t misses,size_t){if(current){current->gpu_hits+=hits;current->gpu_misses+=misses;}}
static json storage_statistics(){
 if(!storage_control)return json::object();auto x=storage_control->snapshot();json phases=json::array();
 for(const auto&p:x.phases)phases.push_back({{"limit",p.limit},{"probe_stage",p.stage},{"probes",p.probes},{"accepted",p.accepted},{"rejected",p.rejected}});
 return json{{"mode",x.mode},{"active",x.active},{"peak_inflight",x.peak},{"limit",x.limit},{"reads",x.reads},{"bytes",x.bytes},{"failures",x.failures},
 {"admission_waits",x.waits},{"admission_ms",x.admission_ns/1e6},{"service_ms",x.service_ns/1e6},{"busy_ms",x.busy_ns/1e6},{"observed_bytes_per_ns",x.rate},
 {"depth_changes",x.changes},{"prefetch_useful_bytes",x.prefetch_used},{"prefetch_evicted_unused_bytes",x.prefetch_wasted},{"phase_controllers",phases}};
}
std::string statistics(){
    uint64_t ga[2]={};mana_engine41_graph_route_stats(ga);
    uint64_t audited=current?current->retired_audit_bytes:0;
    if(current)for(auto&entry:current->device_groups)if(entry.second){uint64_t v[2];mana_engine41_device_audit_stats(entry.second->gpu,v);if(v[1])throw std::runtime_error("captured expert byte audit failed");audited+=v[0];}
    uint64_t dr[4]={};if(current)std::copy(current->retired_device_stats,current->retired_device_stats+4,dr);
    if(current)for(auto&entry:current->device_groups)if(entry.second){uint64_t v[4];mana_engine41_device_stats(entry.second->gpu,v);for(int i=0;i<4;++i)dr[i]+=v[i];}
    uint64_t demand[8]={};bool demand_enabled=false;
    if(current)for(auto&entry:current->device_groups)if(entry.second){uint64_t v[8];
        if(mana_engine41_device_demand_stats(entry.second->gpu,v)){demand_enabled=true;for(int i=0;i<8;++i)demand[i]+=v[i];}}
    if(!current)return "{}";
    auto expert=current->experts.stats();
    std::string mode=expert["capacity_bytes"].get<size_t>()==0?"ssd-streaming":
        expert["entries"].get<size_t>()==current->full_expert_entries?"resident":
        expert["capacity_bytes"].get<size_t>()>=current->full_expert_bytes?"demand-resident-capable":"ssd-cache";
    return json{{"managed_metadata_reservations",{{"shards",metadata_shards},{"tensor_count",metadata_tensors},{"virtual_bytes",metadata_reserved_bytes},{"payload_committed_bytes",0}}},{"device_route",{{"layers",dr[0]},{"hits",dr[1]},{"misses",dr[2]},{"pcie_read_bytes",dr[3]}}},{"hybrid",json::parse(hybrid_statistics())},{"storage_adaptation",storage_statistics()},{"expert_ram",expert},{"engram_ram",current->engram.stats()},
        {"device_demand_audit",{{"enabled",demand_enabled},{"scope","live groups since creation; unique experts per route"},{"requests",demand[0]},{"cpu_requests",demand[1]},{"cpu_distinct",demand[2]},{"cpu_repeats",demand[3]},{"never_gpu_cpu_distinct",demand[4]},{"never_gpu_cpu_requests",demand[5]},{"gpu_fills",demand[6]},{"distinct",demand[7]}}},
        {"engram_gather",{{"issue_worker_ms",current->engram_issue_ns.load()/1e6},{"wait_worker_ms",current->engram_wait_ns.load()/1e6},{"prepare_worker_ms",current->engram_prepare_ns.load()/1e6},{"batch_calls",current->engram_batch_calls.load()},{"batch_unique_rows",current->engram_batch_unique.load()},{"batch_duplicate_rows",current->engram_batch_duplicates.load()},{"io_workers",current->io->threads.size()},{"wall_ms",current->engram_gather_ns.load()/1e6},{"calls",current->engram_gather_calls.load()},{"rows",current->engram_gather_rows.load()},{"tasks",current->engram_gather_tasks.load()},
            {"small_wall_ms",current->engram_small_ns.load()/1e6},{"small_calls",current->engram_small_calls.load()},{"small_rows",current->engram_small_rows.load()},{"small_tasks",current->engram_small_tasks.load()},{"small_max_rows",96}}},
        {"expert_storage_mode",mode},{"full_expert_ram_bytes",current->full_expert_bytes},
        {"full_expert_ram_entries",current->full_expert_entries},
        {"partial_route",{{"calls",current->demand_calls.load()},{"blocks",current->demand_blocks.load()},
            {"service_ms",current->demand_ns.load()/1e6},{"staged_bytes",current->demand_staged_bytes.load()},
            {"lookup_submit_ms",current->demand_lookup_ns.load()/1e6},{"io_wait_ms",current->demand_wait_ns.load()/1e6},
            {"publish_ms",current->demand_publish_ns.load()/1e6},{"copy_work_ms",current->demand_copy_ns.load()/1e6},
            {"cpu_only_bytes",current->demand_cpu_only_bytes.load()},{"mapped_bytes",current->demand_mapped_bytes.load()},
            {"tasks",current->demand_tasks.load()},{"duplicate_requests",current->demand_duplicates.load()},
            {"staging_capacity_bytes",current->demand_stage_bytes},{"retired_pinned_bytes",retired_bytes.load()}}},
        {"gpu_map_exports",current->gpu_map_exports},{"prefill_cache_reused_bytes",current->prefill_cache_reused_bytes},
        {"prefill_upload_read_ms",current->upload_read_ns.load()/1e6},{"prefill_upload_slot_wait_ms",current->upload_slot_wait_ns.load()/1e6},{"prefill_upload_submit_ms",current->upload_submit_ns.load()/1e6},{"expert_h2d_bytes",current->uploaded_bytes.load()},{"expert_h2d_calls",current->upload_calls.load()},
        {"gpu_copy_audit_enabled",verify_gpu_enabled},{"verified_gpu_bytes",verified_gpu_bytes+audited},{"graph_verified_gpu_bytes",audited},{"graph_route_enqueues",ga[0]},{"graph_route_captured_enqueues",ga[1]},{"verified_gpu_spans",verified_gpu_spans},{"gpu_counters_include_device",true},{"gpu_expert_hits",current->gpu_hits.load()+dr[1]},{"gpu_expert_misses",current->gpu_misses.load()+dr[2]},
        {"live_read_buffer_bytes",live_read_bytes.load()},{"peak_read_buffer_bytes",peak_read_bytes.load()},
        {"pinned_staging_bytes",current->upload_ring.size()*upload_slot::capacity},
        {"pinned_route_bytes",current->route_buffer?upload_slot::capacity:0},
        {"registered_arena_bytes",registered_expert_arena?registered_expert_arena->bytes:0},{"registered_arena_peak_used_bytes",registered_expert_arena?registered_expert_arena->peak:0},{"transfer_pipeline",!current->upload_ring.empty()||current->direct_h2d_bytes.load()>0},{"registered_ram_bytes",pin_bytes.load()},{"registered_ram_limit_bytes",pin_limit.load()},{"registration_failures",pin_failures.load()},{"pin_promotions",pin_promotions.load()},{"pin_promotion_bytes",pin_promotion_bytes.load()},{"pin_promotion_ms",pin_promotion_ns.load()/1e6},{"direct_h2d_bytes",current->direct_h2d_bytes.load()},{"io_mode",mana_engine_storage::direct_io()?"direct-unbuffered":"buffered"},
        {"unmapped_demand_groups",current->unmapped_demand_groups},{"resident_route_promotions",current->resident_route_promotions},
        {"policy",current->experts.retained?"retained":"lru"},
        {"ram_adaptive",current->adaptive.load()},{"ram_ceiling_bytes",current->ram_ceiling.load()},
        {"ram_headroom_bytes",current->ram_headroom.load()},{"observed_available_ram_bytes",current->ram_available.load()},
        {"route_fetches",current->route_fetches.load()},{"route_ready_wait_ms",current->route_wait_ns.load()/1e6},
        {"staging_copy_ms",current->stage_copy_ns.load()/1e6},{"prefetch_requests",current->prefetch_requests.load()},{"prefetch_queued_bytes",current->prefetch_queued_bytes.load()},{"prefetch_window_skipped_bytes",current->prefetch_window_skipped_bytes.load()},
        {"prefetch_hit_skips",current->prefetch_hit_skips.load()}}.dump();
}
}

#include "../../deepseek41/phase_residency.inc"

namespace mana_engine41 {
void prefill_credit(const ggml_tensor*source,const int32_t*counts,size_t tokens){
    const char*enabled=std::getenv("MANA_ENGINE_QWEN_ROUTE_CREDIT");
    if(enabled&&std::atoi(enabled)==0)return;
    const auto*t=find(source);if(!current||!t||!tokens)return;
    auto&c=current->experts;std::lock_guard<std::mutex>lock(c.mutex);
    for(int e=0;e<source->ne[2];++e)if(counts[e]>0){
        uint64_t pos=t->offset+e*source->nb[2],begin=pos&~4095ull;
        size_t bytes=((pos+source->nb[2]+4095)&~4095ull)-begin;
        key k{t->source.get(),begin,bytes};
        double score=std::min(128.0,2.0+256.0*double(counts[e])/tokens);
        c.route_hint[k]=score;
        auto found=c.entries.find(k);
        if(found!=c.entries.end())found->second.uses=std::max(found->second.uses,score);
        ++c.route_credits;
    }
}
}

namespace mana_engine41 {
bool device_route_import(const ggml_tensor*bank,const std::vector<int32_t>&layers,const std::vector<int32_t*>&maps,int experts){
    if(!current)return false;auto found=current->device_groups.find(bank);
    if(found==current->device_groups.end()||!found->second)return false;
    std::vector<int32_t> values(layers.size()*experts);
    for(size_t i=0;i<layers.size();++i){int il=layers[i];
        if(il<0||size_t(il)>=maps.size()||!maps[il])throw std::runtime_error("invalid prefill cache import layer");
        std::copy_n(maps[il],experts,values.data()+i*experts);
    }
    mana_engine41_device_import(found->second->gpu,values.data(),values.size());return true;
}
}

namespace mana_engine41 {
#include "../../deepseek41/phase_seed.inc"

}

namespace mana_engine41 {
bool phase_residency_supported(int layers){
 if(!current)return false;joint_geometry(layers);
 return !joint_weights.empty()&&*std::max_element(joint_weights.begin(),joint_weights.end())<=current->experts.limit();
}
}

// Shared runner ABI; workspace borrowing is not yet qualified for Qwen.
namespace mana_engine41 {
size_t phase_victim_cache(size_t bytes){
    if(bytes)throw std::runtime_error("elastic victim cache is not qualified for the Qwen profile");
    return 0;
}
}
