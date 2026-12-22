// Bounded batched loading for large paged embedding gathers.
// Quantized bytes and dequantization are unchanged. Large scans bypass the
// small row cache; duplicates within this gather share one decode. Decode
// gathers keep the ordinary cache path.
namespace {
struct row_disk_span { uint64_t offset; void* data; size_t bytes; };
#ifdef _WIN32
struct row_read_events {
    OVERLAPPED slots[128]{};
    row_read_events() {
        for(auto&slot:slots) {
            slot.hEvent=CreateEventW(nullptr,TRUE,FALSE,nullptr);
            if(!slot.hEvent){for(auto&s:slots)if(s.hEvent)CloseHandle(s.hEvent);throw std::runtime_error("row read event allocation failed");}
        }
    }
    ~row_read_events(){for(auto&slot:slots)CloseHandle(slot.hEvent);}
};
#endif
void read_row_batch(file&source,const std::vector<row_disk_span>&spans) {
#ifdef _WIN32
    if(spans.size()>128)throw std::runtime_error("row read batch exceeds staging bound");
    // Validate every span before issuing asynchronous requests.
    for(const auto&r:spans)if(r.offset>=source.size || !r.bytes || r.bytes>8192 ||
       (r.offset&4095) || (r.bytes&4095))throw std::runtime_error("invalid paged row read");
    thread_local row_read_events events;
    size_t submitted=0;DWORD failure=0;
    const auto issue_start=std::chrono::steady_clock::now();
    for(size_t i=0;i<spans.size();++i) {
        const auto&r=spans[i];auto&ov=events.slots[i];HANDLE event=ov.hEvent;
        ov={};ov.hEvent=event;ResetEvent(event);ov.Offset=DWORD(r.offset);ov.OffsetHigh=DWORD(r.offset>>32);
        DWORD got=0;BOOL ok=ReadFile(source.handle,r.data,DWORD(r.bytes),&got,&ov);
        if(!ok&&GetLastError()!=ERROR_IO_PENDING){failure=GetLastError();break;}
        ++submitted;
    }
    const auto issue_end=std::chrono::steady_clock::now();
    current->engram_issue_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(issue_end-issue_start).count();
    // Even a partial submission failure drains every earlier request before
    // the caller can release any buffer.
    for(size_t i=0;i<submitted;++i) {
        DWORD got=0;BOOL ok=GetOverlappedResult(source.handle,&events.slots[i],&got,TRUE);
        if(!ok){if(!failure)failure=GetLastError();}
        else if(got<std::min<uint64_t>(spans[i].bytes,source.size-spans[i].offset)&&!failure)failure=ERROR_HANDLE_EOF;
    }
    current->engram_wait_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-issue_end).count();
    if(failure)throw std::runtime_error("batched paged row read failed: "+std::to_string(failure));
#else
    for(const auto&r:spans)source.read(r.offset,r.data,r.bytes);
#endif
}
}
bool gather_rows(const ggml_tensor * tab,const int32_t * ids,int64_t count,float * out){
    const tensor * t=find(tab);if(!t||std::string(tab->name)!="per_layer_token_embd.weight")return false;
    auto to_float=ggml_get_type_traits(tab->type)->to_float;if(!to_float)throw std::runtime_error("unsupported Engram quantization");
    const auto gather_start=std::chrono::steady_clock::now();
    if(count<0)throw std::runtime_error("invalid Engram row count");
    for(int64_t i=0;i<count;++i)if(ids[i]<0||ids[i]>=tab->ne[1] ||
       uint64_t(ids[i])*tab->nb[1]+tab->nb[1]>t->bytes)throw std::runtime_error("Engram row out of bounds");
    const char*mode=std::getenv("MANA_ENGINE_PREFILL_PAGED_ROWS");
#ifdef _WIN32
    const bool batched=mode&&std::atoi(mode)>0&&count>96&&count<=1048576&&tab->nb[1]<=4096;
#else
    const bool batched=false; // Keep the existing POSIX cache path until separately qualified.
#endif
    std::vector<uint32_t> order,groups;
    if(batched) {
        order.resize(size_t(count));for(uint32_t i=0;i<uint32_t(count);++i)order[i]=i;
        std::sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b){return ids[a]<ids[b] || (ids[a]==ids[b]&&a<b);});
        for(uint32_t i=0;i<uint32_t(count);++i)if(!i||ids[order[i]]!=ids[order[i-1]])groups.push_back(i);
        groups.push_back(uint32_t(count));
    }
    const int64_t work=batched?int64_t(groups.size()-1):count;
    const int64_t grain=batched&&count>4096?128:32;
    const bool use_scratch=batched; // Bounded reusable buffers: at most 1 MiB per I/O worker.
    std::vector<std::future<void>> tasks;tasks.reserve(size_t((work+grain-1)/grain));
    std::exception_ptr failure;
    try {
        for(int64_t start=0;start<work;start+=grain){int64_t end=std::min(work,start+grain);
            tasks.push_back(current->io->submit([&,start,end]{
                if(!batched) {
                    for(int64_t i=start;i<end;++i){auto b=read(*t,size_t(ids[i])*tab->nb[1],tab->nb[1],true);to_float(b.data,out+i*tab->ne[0],tab->ne[0]);}
                    return;
                }
                const auto prepare_start=std::chrono::steady_clock::now();
                thread_local std::shared_ptr<block> scratch;
                if(use_scratch&&(!scratch||scratch->size<size_t(grain)*8192))scratch=std::make_shared<block>(size_t(grain)*8192,false);
                std::vector<range> rows(size_t(end-start));
                std::vector<row_disk_span> reads;reads.reserve(size_t(end-start));uint64_t bytes=0;
                for(int64_t j=start;j<end;++j) {
                    const uint32_t first=order[groups[j]];const uint64_t pos=t->offset+uint64_t(ids[first])*tab->nb[1],begin=pos&~4095ull;
                    const size_t n=size_t(((pos+tab->nb[1]+4095)&~4095ull)-begin);
                    auto block_=current->engram.acquire_ready({t->source.get(),begin,n});
                    if(!block_) {
                        block_=use_scratch?scratch:std::make_shared<block>(n,false);
                        uint8_t*data=block_->data+(use_scratch?size_t(j-start)*8192:0);
                        reads.push_back({begin,data,n});bytes+=std::min<uint64_t>(n,t->source->size-begin);
                        rows[size_t(j-start)]={block_,data+pos-begin};continue;
                    }
                    rows[size_t(j-start)]={block_,block_->data+pos-begin};
                }
                current->engram_prepare_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-prepare_start).count();
                auto io_start=std::chrono::steady_clock::now();read_row_batch(*t->source,reads);
                current->engram.read_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-io_start).count();
                current->engram.read_bytes+=bytes;current->engram.requests+=reads.size();current->engram.misses+=reads.size();current->engram.bypasses+=reads.size();
                for(int64_t j=start;j<end;++j) {
                    uint32_t first=order[groups[j]];float*dst=out+size_t(first)*tab->ne[0];
                    to_float(rows[size_t(j-start)].data,dst,tab->ne[0]);
                    for(uint32_t k=groups[j]+1;k<groups[j+1];++k)std::memcpy(out+size_t(order[k])*tab->ne[0],dst,size_t(tab->ne[0])*sizeof(float));
                }
            }));
        }
    }catch(...){failure=std::current_exception();}
    for(auto&task:tasks)try{task.get();}catch(...){if(!failure)failure=std::current_exception();}
    if(failure)std::rethrow_exception(failure);
    const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-gather_start).count();
    current->engram_gather_ns+=elapsed;current->engram_gather_calls++;current->engram_gather_rows+=count;current->engram_gather_tasks+=tasks.size();
    if(batched){current->engram_batch_calls++;current->engram_batch_unique+=work;current->engram_batch_duplicates+=count-work;}
    if(count<=96){current->engram_small_ns+=elapsed;current->engram_small_calls++;current->engram_small_rows+=count;current->engram_small_tasks+=tasks.size();}
    return true;
}
