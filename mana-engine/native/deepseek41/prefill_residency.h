#pragma once
#include "ggml-backend.h"
#include <vector>
#include <memory>
#include <map>
#include <string>
#include <unordered_map>

// One native executor owns a context, its pager and a single in-flight request.
// The graph, expert pager and cache must see the same loan, including on cancel.
namespace mana_engine_residency {
struct Loan {
    struct Span { uint8_t *ptr; size_t bytes; };
    struct Evicted {
        int32_t *mirror;
        int32_t slot;
        size_t expert;
        std::vector<ggml_tensor *> banks, sources;
    };
    // One owner per CUDA backend. Tensor addresses, lookup tables and
    // stream/event handles never migrate to a different card.
    std::map<ggml_backend_t,std::unique_ptr<Loan>> lanes;
    bool distributed=false, streaming=false, suspended=false;
    int device=-1;
    size_t remaining_state=0;
    Loan &lane(ggml_backend_t b);
    Loan *bound(ggml_backend_t b);
    void position(size_t offset);
    ggml_backend_t backend = nullptr;
    void *stream = nullptr, *ready = nullptr;
    std::vector<Evicted> evicted;
    std::vector<Span> state, weights;
    std::unordered_map<const ggml_tensor *,std::vector<uint8_t *>> index;
    std::vector<int> ends;
    int end = 0, last_layer = -1;
    unsigned mask = 0;
    std::vector<int32_t> selected;
    size_t width=0, tokens=0, chunks=0, pos=0, state_limit=0, per_chunk=0;
    size_t section=0, local=0, target=0, leased_bytes=0, peak_weights=0, used=0;
    size_t hits=0, saved=0, staged=0, restored=0, bundles=0, device_bytes=0, spill_bytes=0;
    bool enabled=false, bundle=false, sliding=false, hot=false, refresh=false, ahead=false;
    bool final_pass() const {
        return enabled && !ends.empty() && end==ends.back() && pos+width>=tokens;
    }
    bool uses_temporary_banks() const { return enabled && !suspended && !final_pass(); }
    void give_back();
    bool blocked(ggml_backend_t b) {
        if(suspended)return false;
        auto *p=bound(b);
        return p && (p->hot || !p->sliding || (end==ends.back() && pos+width<tokens));
    }
    bool cuda(ggml_backend_t b) const;
    void begin(ggml_backend_t b,void *payload);
    void group(int limit);
    void checkpoint(size_t offset,ggml_tensor *tensor,bool restore);
    void wait();
    void stage(ggml_tensor *dst,size_t offset,size_t bytes,uint8_t *gpu,const void *src);
    uint8_t *lookup(const ggml_tensor *src,size_t offset,size_t stride,bool &hit);
    void copy(ggml_tensor *dst,size_t offset,size_t bytes,uint8_t *gpu,bool restore);
    std::string finish();
};
extern Loan pool;
}
namespace mana_engine41 {
void release_group_guards();
void restore_bank(const ggml_tensor *src,size_t expert,ggml_tensor *bank,int slot);
void start_ahead();
void finish_ahead();
void read_ahead(int layer);
std::string ahead_stats();
}
