#include "prefill_residency.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "nlohmann/json.hpp"
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <algorithm>

namespace mana_engine_residency {
Loan pool;

static void check(cudaError_t rc) {
    if(rc!=cudaSuccess)throw std::runtime_error(std::string("prefill loan: ")+cudaGetErrorString(rc));
}
bool Loan::cuda(ggml_backend_t b) const { return b && ggml_backend_is_cuda(b); }

// Only this translation unit depends on the CUDA runtime headers. Portable
// pages can serve every local CUDA lane, even on a split model.
uint8_t *pin_snapshot(size_t bytes) {
    void *ptr=nullptr;
    auto rc=cudaHostAlloc(&ptr,bytes,cudaHostAllocPortable);
    if(rc==cudaErrorMemoryAllocation){
        auto pending=cudaGetLastError();
        if(pending!=cudaErrorMemoryAllocation)check(pending);
        return nullptr;
    }
    check(rc);
    return static_cast<uint8_t *>(ptr);
}
void unpin_snapshot(uint8_t *ptr) { check(cudaFreeHost(ptr)); }
namespace {
struct DeviceScope {
    int saved=-1;
    explicit DeviceScope(int wanted) {
        int current;
        if(wanted>=0){
            check(cudaGetDevice(&current));
            if(current!=wanted){check(cudaSetDevice(wanted));saved=current;}
        }
    }
    ~DeviceScope(){if(saved>=0)cudaSetDevice(saved);}
};
}
Loan &Loan::lane(ggml_backend_t b) {
    if(!distributed)return *this;
    auto &ptr=lanes[b];
    if(!ptr){
        ptr=std::make_unique<Loan>();
        auto &p=*ptr;
        p.enabled=enabled;p.width=width;p.tokens=tokens;p.chunks=chunks;
        p.streaming=streaming;p.ends=ends;p.pos=pos;p.group(end);
        p.state_limit=remaining_state;
    }
    return *ptr;
}
Loan *Loan::bound(ggml_backend_t b) {
    if(!enabled||suspended||!b)return nullptr;
    if(!distributed)return backend==b?this:nullptr;
    auto it=lanes.find(b);
    return it!=lanes.end() && it->second->backend==b ? it->second.get():nullptr;
}
void Loan::position(size_t offset){
    pos=offset;
    for(auto &entry:lanes)entry.second->pos=pos;
}
void Loan::begin(ggml_backend_t b,void *payload) {
    cudaPointerAttributes attrs{};
    check(cudaPointerGetAttributes(&attrs,payload));
    device=attrs.device;
    DeviceScope scope(device);
    ggml_backend_synchronize(b);
    cudaStream_t s=nullptr;
    cudaEvent_t e=nullptr;
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    auto rc=cudaEventCreateWithFlags(&e,cudaEventDisableTiming);
    if(rc!=cudaSuccess){cudaStreamDestroy(s);check(rc);}
    backend=b; stream=s; ready=e;
}
void Loan::group(int limit) {
    for(auto &entry:lanes)entry.second->group(limit);
    end=limit;
    section=local=used=mask=0;
    index.clear();
    refresh=true;
}
void Loan::wait() {
    for(auto &entry:lanes)entry.second->wait();
    DeviceScope scope(device);
    if(stream)check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}
void Loan::checkpoint(size_t offset,ggml_tensor *t,bool restore) {
    DeviceScope scope(device);
    auto *p=static_cast<uint8_t*>(t->data);
    size_t n=ggml_nbytes(t);
    for(auto s:state){
        if(offset>=s.bytes){offset-=s.bytes;continue;}
        size_t len=std::min(n,s.bytes-offset);
        check(cudaMemcpyAsync(restore?p:s.ptr+offset,restore?s.ptr+offset:p,len,
                              cudaMemcpyDeviceToDevice,static_cast<cudaStream_t>(stream)));
        device_bytes+=len;
        p+=len; n-=len; offset=0;
        if(!n)return;
    }
    throw std::runtime_error("checkpoint exceeds leased capacity");
}
uint8_t *Loan::lookup(const ggml_tensor *src,size_t off,size_t stride,bool &hit) {
    hit=false;
    if(!backend || off/stride>=size_t(src->ne[2]))return nullptr;
    auto &entries=index[src];
    if(entries.empty())entries.resize(src->ne[2]);
    auto &p=entries.at(off/stride);
    if(p){hit=true; ++hits; saved+=stride; return p;}
    const size_t bytes=(stride+255)&~size_t(255);
    while(section<weights.size() && bytes>weights[section].bytes-local){++section;local=0;}
    if(section==weights.size())return nullptr;
    p=weights[section].ptr+local;
    local+=bytes;used+=bytes;peak_weights=std::max(peak_weights,used);
    return p;
}
// Keep the pager lease until the compute stream has crossed the event.
// Both the initial copy and all subsequent hits are ordered on that stream.
void Loan::stage(ggml_tensor *dst,size_t off,size_t bytes,uint8_t *gpu,const void *src) {
    DeviceScope scope(device);
    auto s=static_cast<cudaStream_t>(stream);
    auto e=static_cast<cudaEvent_t>(ready);
    check(cudaMemcpyAsync(gpu,src,bytes,cudaMemcpyHostToDevice,s));
    check(cudaEventRecord(e,s));
    ggml_backend_event fence{ggml_backend_get_device(backend),ready};
    ggml_backend_event_wait(backend,&fence);
    copy(dst,off,bytes,gpu,true);
    staged+=bytes;
}
void Loan::copy(ggml_tensor *dst,size_t off,size_t bytes,uint8_t *gpu,bool restore) {
    DeviceScope scope(device);
    if(off>ggml_nbytes(dst)||bytes>ggml_nbytes(dst)-off)throw std::runtime_error("bad expert extent");
    ggml_tensor a=*dst;
    a.type=GGML_TYPE_I8;a.ne[0]=bytes;a.nb[0]=1;
    for(int i=1;i<4;++i){a.ne[i]=1;a.nb[i]=bytes;}
    a.data=static_cast<uint8_t*>(dst->data)+off;
    ggml_tensor b=a; b.data=gpu;
    ggml_backend_tensor_copy_async(backend,backend,restore?&b:&a,restore?&a:&b);
}
void Loan::give_back() {
    enabled=false;
    for(auto &entry:lanes)entry.second->give_back();
    if(backend){
        DeviceScope scope(device);
        wait();
        ggml_backend_synchronize(backend);
        if(!evicted.empty()&&!streaming)mana_engine41::release_group_guards();
        for(auto &slot:evicted){
            for(size_t i=0;i<slot.banks.size();++i){
                mana_engine41::restore_bank(slot.sources[i],slot.expert,slot.banks[i],slot.slot);
                restored+=slot.banks[i]->nb[2];
            }
        }
        ggml_backend_synchronize(backend);
        for(auto &slot:evicted)*slot.mirror=slot.slot;
        check(cudaEventDestroy(static_cast<cudaEvent_t>(ready)));
        check(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
        backend=nullptr;stream=nullptr;ready=nullptr;
        index.clear();state.clear();weights.clear();
    }
}
std::string Loan::finish() {
    give_back();
    size_t capacity=per_chunk*chunks, slots=evicted.size();
    auto devices=nlohmann::ordered_json::array();
    auto collect=[&](const Loan &p){
        if(p.leased_bytes)devices.push_back({{"cuda_device",p.device},{"loan_bytes",p.leased_bytes},
            {"weight_hits",p.hits},{"state_capacity_bytes",p.per_chunk*p.chunks},
            {"device_checkpoint_bytes",p.device_bytes},{"restored_slots",p.evicted.size()}});
    };
    collect(*this);
    for(auto &entry:lanes){
        const auto &p=*entry.second;collect(p);
        leased_bytes+=p.leased_bytes;peak_weights+=p.peak_weights;
        hits+=p.hits;saved+=p.saved;device_bytes+=p.device_bytes;
        capacity+=p.per_chunk*p.chunks;slots+=p.evicted.size();
        staged+=p.staged;restored+=p.restored;hot|=p.hot;
    }
    auto stats=nlohmann::ordered_json{
        {"devices",devices},{"streaming",streaming},
        {"ownership",!leased_bytes?"none":hot?"restore":sliding?"progressive":"bulk"},
        {"loan_bytes",leased_bytes},{"state_capacity_bytes",capacity},
        {"weight_peak_bytes",peak_weights},{"weight_hits",hits},{"avoided_upload_bytes",saved},
        {"device_checkpoint_bytes",device_bytes},{"host_checkpoint_saved_bytes",spill_bytes},
        {"stream_upload_bytes",staged},{"bundles",bundles},
        {"restored_slots",slots},{"restored_bytes",restored}}.dump();
    *this=Loan{};
    return stats;
}
}
