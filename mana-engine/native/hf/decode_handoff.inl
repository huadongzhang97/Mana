Handoff::Handoff(Context* value,std::vector<int64_t> f):owner(value),functions(std::move(f)){
    if(const char* setting=std::getenv("MANA_ENGINE_HF_SUPPLY"))supply_optimized=std::string(setting)!="0";
    auto& c=*owner;TORCH_CHECK(functions.size()==3||functions.size()==4,"invalid handoff functions");
    for(auto p:functions)TORCH_CHECK(p,"missing device dispatch kernel");
    c10::cuda::CUDAGuard guard(c.device);
    cudaDriverEntryPointQueryResult query;
    ck(cudaGetDriverEntryPointByVersion("cuStreamWriteValue32",reinterpret_cast<void**>(&write_value),
        12000,cudaEnableDefault,&query));
    TORCH_CHECK(query==cudaDriverEntryPointSuccess&&write_value,"stream write32 unavailable");
    ck(cudaGetDriverEntryPointByVersion("cuStreamWaitValue32",reinterpret_cast<void**>(&wait_value),
        12000,cudaEnableDefault,&query));
    TORCH_CHECK(query==cudaDriverEntryPointSuccess&&wait_value,"stream wait32 unavailable");
    auto options=c.activated.options();
    table=at::empty({c.layers,c.experts,20},options.dtype(at::kLong));
    for(int l=0;l<c.layers;l++){
        Job j;
        j.x=at::empty({1,c.hidden},options);j.ids=at::empty({c.topk},options.dtype(at::kLong));
        j.weights=at::empty({c.topk},options.dtype(at::kFloat));
        auto host=options.device(at::kCPU).pinned_memory(true);
        j.host_x=at::empty({1,c.hidden},host);j.host_ids=at::empty({c.topk},host.dtype(at::kLong));
        j.host_out=at::empty({c.topk,c.hidden},host);
        ck(cudaHostGetDevicePointer(&j.mapped_output,j.host_out.data_ptr(),0));
        j.mid=at::empty({c.topk,c.middle},options);j.projected=at::empty({c.topk,c.hidden},options);
        j.weighted=at::empty({1,c.topk,c.hidden},options);j.out=at::empty({1,c.hidden},options);
        j.gate=at::empty({c.topk,6},options.dtype(at::kLong));j.down=at::empty({c.topk,3},options.dtype(at::kLong));
        j.bases=at::empty({c.topk},options.dtype(at::kLong));
        j.copy_sources=at::empty_like(j.bases);
        j.order=at::empty({c.topk},options.dtype(at::kInt));j.cpu_rows=at::empty_like(j.order);
        j.route_order.resize(c.topk);j.cpu_pointers.reserve(size_t(c.topk)*9);
        jobs.push_back(std::move(j));
    }
    ck(cudaHostAlloc(reinterpret_cast<void**>(&signals),size_t(c.layers)*128,cudaHostAllocMapped));
    std::memset(signals,0,size_t(c.layers)*128);ck(cudaHostGetDevicePointer(&device_signals,signals,0));
    ck(cudaStreamCreateWithFlags(&copy_stream,cudaStreamNonBlocking));
    refresh();
    thread=std::thread([this]{
        while(!stop.load(std::memory_order_relaxed)){
            if(!enabled.load(std::memory_order_acquire)||!owner->active.load(std::memory_order_acquire)){
                std::this_thread::sleep_for(std::chrono::milliseconds(1));continue;
            }
            bool found=false;
            for(int l=0;l<owner->layers;l++){
                auto signal=reinterpret_cast<volatile uint32_t*>(signals)+l*32;
                if(*signal!=1)continue;
                std::atomic_thread_fence(std::memory_order_acquire);found=true;
                try{
                    if(!error)cpu_job(l);
                    else if(dma)signal[1]=0;
                }catch(...){
                    error=std::current_exception();
                    // A failed host submission must not leave the device waiting.
                    if(dma){cudaStreamSynchronize(copy_stream);signal[1]=0;}
                }
                ++calls;
                std::atomic_thread_fence(std::memory_order_release);*signal=0;
            }
            if(!found)_mm_pause();
        }
    });
}
Handoff::~Handoff(){
    stop.store(true);if(thread.joinable())thread.join();
    if(copy_stream){cudaStreamSynchronize(copy_stream);cudaStreamDestroy(copy_stream);}
    for(auto& j:jobs)if(j.graph)cudaGraphExecDestroy(j.graph);
    if(signals)cudaFreeHost(signals);
}
void Handoff::refresh(){
    std::vector<int64_t> selected(owner->layers);std::iota(selected.begin(),selected.end(),0);
    refresh_layers(selected);
}
void Handoff::refresh_layers(const std::vector<int64_t>& selected){
    auto& c=*owner;
    resident.resize(c.layers);eligible.resize(c.layers);
    for(auto l:selected){resident[l]=true;eligible[l]=true;}
    auto host=at::zeros({int64_t(selected.size()),c.experts,20},at::TensorOptions().dtype(at::kLong));
    auto data=host.data_ptr<int64_t>();
    for(size_t row=0;row<selected.size();row++)for(int e=0;e<c.experts;e++){
        const int l=int(selected[row]);
        const size_t target=(row*c.experts+e)*20;
        size_t i=(size_t(l)*c.experts+e)*10;
        std::copy(c.gpu.begin()+i,c.gpu.begin()+i+10,data+target);
        if(c.gpu[i])continue;
        if(!c.cpu[i]){resident[l]=false;continue;}
        // A registered prefix may end in the middle of a payload. Never allow
        // the GPU to read any byte outside registered/mapped host storage.
        auto base=c.cpu[i+9],end=base+c.sizes[l],covered=base;
        if(!c.registered_starts.empty()){
            for(size_t k=0;k<c.registered_starts.size()&&covered<end;k++)
                if(c.registered_starts[k]<=covered&&c.registered_ends[k]>covered)covered=c.registered_ends[k];
        }else{
            cudaPointerAttributes attributes{};
            auto status=cudaPointerGetAttributes(&attributes,reinterpret_cast<void*>(base));
            if(status==cudaSuccess&&attributes.type==cudaMemoryTypeHost)covered=end;
            else if(status!=cudaSuccess)cudaGetLastError();
        }
        void* mapped=nullptr;
        if(covered>=end){
            auto status=cudaHostGetDevicePointer(&mapped,reinterpret_cast<void*>(base),0);
            if(status!=cudaSuccess){cudaGetLastError();mapped=nullptr;}
        }
        if(!mapped){if(c.quota<c.topk)eligible[l]=false;continue;}
        for(int k=0;k<9;k++)data[target+10+k]=c.cpu[i+k]?reinterpret_cast<int64_t>(mapped)+c.cpu[i+k]-base:0;
        data[target+19]=reinterpret_cast<int64_t>(mapped);
    }
    // Addresses and table allocation stay stable for captured device graphs.
    if(selected.size()==size_t(c.layers))table.copy_(host);
    else {
        auto ids=at::tensor(selected,at::TensorOptions().dtype(at::kLong)).to(table.device());
        table.index_copy_(0,ids,host.to(table.device()));
    }
}
void Handoff::cpu_job(int layer){
    auto& c=*owner;auto& j=jobs[layer];
    auto release_copy=[&]{
        if(dma){std::atomic_thread_fence(std::memory_order_release);
            reinterpret_cast<volatile uint32_t*>(signals)[layer*32+1]=0;}
    };
    if(c.fault_layer>=0){std::memset(j.host_out.data_ptr(),0,j.host_out.nbytes());release_copy();return;}
    auto ids=j.host_ids.data_ptr<int64_t>();
    std::vector<int> temporary_order;
    if(!supply_optimized)temporary_order.resize(c.topk);
    auto& order=supply_optimized?j.route_order:temporary_order;
    std::iota(order.begin(),order.end(),0);
    for(int k=0;k<c.topk;k++){
        TORCH_CHECK(ids[k]>=0&&ids[k]<c.experts,"invalid persistent route");
        for(int q=0;q<k;q++)TORCH_CHECK(ids[q]!=ids[k],"duplicate persistent route");
        size_t at=(size_t(layer)*c.experts+ids[k])*10;
        if(!c.cpu[at]&&!c.gpu[at]){
            c.fault_layer=layer;c.fault_ids.assign(ids,ids+c.topk);
            std::memset(j.host_out.data_ptr(),0,j.host_out.nbytes());release_copy();return;
        }
    }
    if(c.family)std::sort(order.begin(),order.end(),[&](int a,int b){return ids[a]<ids[b];});
    std::vector<int64_t> temporary_cpu;
    auto& cpu=supply_optimized?j.cpu_pointers:temporary_cpu;cpu.clear();
    if(dma)ck(cudaSetDevice(c.device));
    int count=0,copy_count=0;
    for(int row=0;row<c.topk;row++){
        int rank=order[row];
        size_t at=(size_t(layer)*c.experts+ids[rank])*10;
        if(!c.gpu[at]&&count<c.quota){
            if(c.family)cpu.insert(cpu.end(),c.cpu.begin()+at,c.cpu.begin()+at+9);
            else cpu.push_back(c.cpu[at]);
            ++count;
        }else if(!c.gpu[at]){
            mapped_bytes+=c.sizes[layer];c.upload_bytes+=c.sizes[layer];
            if(dma){
                ++copy_count;
                int64_t offset=0,base=c.cpu[at+9];
                while(offset<c.sizes[layer]){
                    auto pointer=base+offset,take=c.sizes[layer]-offset;
                    // cudaMemcpyAsync cannot span separate registered allocations.
                    if(!c.registered_starts.empty()){
                        auto next=std::upper_bound(c.registered_starts.begin(),c.registered_starts.end(),pointer);
                        TORCH_CHECK(next!=c.registered_starts.begin(),"unregistered DMA source");
                        auto k=size_t(next-c.registered_starts.begin()-1);
                        TORCH_CHECK(pointer<c.registered_ends[k],"unregistered DMA source");
                        take=std::min(take,c.registered_ends[k]-pointer);
                    }
                    ck(cudaMemcpyAsync(static_cast<uint8_t*>(c.staging.data_ptr())+row*c.stride+offset,
                        reinterpret_cast<void*>(pointer),size_t(take),cudaMemcpyHostToDevice,copy_stream));
                    offset+=take;
                }
            }
        }
    }
    // With no GPU-bound misses, no DMA owns the staging buffer. Release the
    // existing semaphore directly instead of queueing an empty host callback.
    // The previous layer's GPU join already consumed its copy completion.
    if(dma&&supply_optimized&&copy_count==0){release_copy();++empty_dma;}
    else if(dma)ck(cudaLaunchHostFunc(copy_stream,[](void* pointer){
        std::atomic_thread_fence(std::memory_order_release);
        *static_cast<volatile uint32_t*>(pointer)=0;
    },signals+layer*32+1));
    if(count){
        auto start=Clock::now();
        if(c.family){
            using F=int(*)(const void*,const void*,void*,int,int,int,int,int,float,int);
            call(fn<F>(c.functions[0])(cpu.data(),j.host_x.data_ptr(),j.host_out.data_ptr(),
                count,c.hidden,c.middle,c.bits,c.family,c.limit,c.threads));
        }else{
            using F=int(*)(const void*,const float*,float*,int,int,int,int,int);
            call(fn<F>(c.functions[0])(cpu.data(),j.host_x.data_ptr<float>(),j.host_out.data_ptr<float>(),
                count,c.hidden,c.middle,int(c.down_types[layer]),c.threads));
        }
        c.cpu_ns+=ns(start);
    }
    c.cpu_count+=count;c.gpu_count+=c.topk-count;++c.jobs;
    c.trace.push_back(layer);c.trace.insert(c.trace.end(),ids,ids+c.topk);
}
void Handoff::submit(int layer,T x,T ids,T weights,int64_t shared,cudaStream_t st,bool capturing){
    auto& c=*owner;auto& j=jobs[layer];
    ck(cudaMemcpyAsync(j.x.data_ptr(),x.data_ptr(),j.x.nbytes(),cudaMemcpyDeviceToDevice,st));
    ck(cudaMemcpyAsync(j.ids.data_ptr(),ids.data_ptr(),j.ids.nbytes(),cudaMemcpyDeviceToDevice,st));
    ck(cudaMemcpyAsync(j.weights.data_ptr(),weights.data_ptr(),j.weights.nbytes(),cudaMemcpyDeviceToDevice,st));
    ck(cudaMemcpyAsync(j.host_x.data_ptr(),j.x.data_ptr(),j.x.nbytes(),cudaMemcpyDeviceToHost,st));
    ck(cudaMemcpyAsync(j.host_ids.data_ptr(),j.ids.data_ptr(),j.ids.nbytes(),cudaMemcpyDeviceToHost,st));
    auto signal=reinterpret_cast<unsigned long long>(device_signals)+size_t(layer)*128;
    if(dma)TORCH_CHECK(write_value(st,signal+4,1,0)==0,"DMA request publish failed");
    TORCH_CHECK(write_value(st,signal,1,0)==0,"persistent publish failed");
    using Select=int(*)(const void*,const void*,void*,void*,void*,void*,void*,void*,void*,int64_t,int64_t,int,int,int,int,void*);
    call(fn<Select>(functions[dma?3:1])(table[layer].data_ptr(),j.ids.data_ptr(),j.gate.data_ptr(),j.down.data_ptr(),
        j.bases.data_ptr(),j.order.data_ptr(),j.cpu_rows.data_ptr(),j.copy_sources.data_ptr(),c.staging.data_ptr(),
        c.stride,c.sizes[layer],c.topk,c.experts,c.family,c.quota,st));
    if(dma)TORCH_CHECK(wait_value(st,signal+4,0,CU_STREAM_WAIT_VALUE_EQ)==0,"DMA completion wait failed");
    if(c.family){
        using F=int(*)(const void*,const void*,const void*,void*,void*,int,int,int,int,float,void*);
        call(fn<F>(functions[0])(j.gate.data_ptr(),j.down.data_ptr(),j.x.data_ptr(),j.mid.data_ptr(),
            j.projected.data_ptr(),c.topk,c.hidden,c.middle,c.family,c.limit,st));
    }else{
        using F=int(*)(const int64_t*,const float*,float*,float*,int,int,int,int,int,int,void*);
        call(fn<F>(functions[0])(j.bases.data_ptr<int64_t>(),j.x.data_ptr<float>(),j.mid.data_ptr<float>(),
            j.projected.data_ptr<float>(),c.hidden,c.middle,c.topk,int(c.down_types[layer]),
            int(c.offsets[layer*9+3]),int(c.offsets[layer*9+6]),st));
    }
    T shared_result;if(shared){
        auto segment=get<Segment>(shared);
        shared_result=(capturing?segment->capture({j.x}):segment->run({j.x}))[0];
    }
    TORCH_CHECK(wait_value(st,signal,0,CU_STREAM_WAIT_VALUE_EQ)==0,"persistent completion wait failed");
    using Join=int(*)(void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*);
    call(fn<Join>(functions[2])(j.projected.data_ptr(),j.mapped_output,j.cpu_rows.data_ptr(),
        j.order.data_ptr(),j.weights.data_ptr(),j.out.data_ptr(),c.topk,c.hidden,c.reduction_family,st));
    if(!c.family){
        at::mul_out(j.weighted,j.projected.unsqueeze(0),j.weights.reshape({1,c.topk,1}));
        at::sum_out(j.out,j.weighted,{1},false);
    }
    if(shared_result.defined())at::add_out(j.out,j.out,shared_result);
}
T Handoff::run(int layer,T x,T ids,T weights,int64_t shared){
    auto& c=*owner;
    TORCH_CHECK(c.active&&!c.cancelled&&layer>=0&&layer<c.layers,"inactive persistent decoder");
    TORCH_CHECK(x.is_cuda()&&x.is_contiguous()&&x.numel()==c.hidden&&x.scalar_type()==(c.family?at::kBFloat16:at::kFloat)
        &&ids.is_cuda()&&ids.is_contiguous()&&ids.numel()==c.topk&&ids.scalar_type()==at::kLong
        &&weights.is_cuda()&&weights.is_contiguous()&&weights.numel()==c.topk&&weights.scalar_type()==at::kFloat,
        "invalid persistent inputs");
    if(!eligible[layer]){
        if(c.deferred_faults){
            ck(cudaStreamSynchronize(stream()));++fences;
            if(error)std::rethrow_exception(error);
            if(c.fault_layer>=0)return at::empty({0},x.options());
        }
        auto result=c.run(layer,x,ids,weights,shared);
        return result;
    }
    auto& j=jobs[layer];auto st=stream();
    if(graphs){
        std::vector<int64_t> sources{reinterpret_cast<int64_t>(x.data_ptr()),reinterpret_cast<int64_t>(ids.data_ptr()),
            reinterpret_cast<int64_t>(weights.data_ptr()),shared};
        if(!j.graph||j.sources!=sources){
            // Cold graph creation can enter CUDA while the previous graph is
            // waiting for the host service to submit DMA. Drain that work
            // before capture/instantiate acquires driver locks. Replays keep
            // the existing asynchronous per-layer overlap.
            ck(cudaStreamSynchronize(st));
            if(dma)ck(cudaStreamSynchronize(copy_stream));
            if(error)std::rethrow_exception(error);
            ++capture_drains;
            if(j.graph){ck(cudaGraphExecDestroy(j.graph));j.graph=nullptr;}
            auto capture=c10::cuda::getStreamFromPool(false,c.device);
            c10::cuda::CUDAStreamGuard scope(capture);
            ck(cudaStreamBeginCapture(capture,cudaStreamCaptureModeThreadLocal));
            cudaGraph_t raw=nullptr;
            try{submit(layer,x,ids,weights,shared,capture,true);ck(cudaStreamEndCapture(capture,&raw));}
            catch(...){cudaStreamEndCapture(capture,&raw);if(raw)cudaGraphDestroy(raw);throw;}
            auto status=cudaGraphInstantiateWithFlags(&j.graph,raw,0);cudaGraphDestroy(raw);ck(status);j.sources=std::move(sources);
        }
        ck(cudaGraphLaunch(j.graph,st));++replays;
    }else submit(layer,x,ids,weights,shared,st);
    if(!resident[layer]&&!c.deferred_faults){
        ck(cudaStreamSynchronize(st));++fences;
        if(error)std::rethrow_exception(error);
        if(c.fault_layer>=0)return at::empty({0},x.options());
    }
    return j.out;
}
