// Included inside Context. Missing experts drain the disposable graph suffix
// and retry the same uncommitted window through bounded native demand loading.
    void worker_loop() noexcept {
        for(;;){
            int n;unsigned mxcsr;
            {std::unique_lock<std::mutex> lock(worker_mutex);
             worker_wake.wait(lock,[&]{return worker_stop||worker_pending;});
             if(worker_stop)return;
             n=worker_rows;mxcsr=worker_mxcsr;worker_pending=false;}
            const unsigned previous=_mm_getcsr();_mm_setcsr(mxcsr);
            worker_report={};worker_error=0;
            for(int layer=0;layer<c.layers;layer++){
                unsigned spins=0;
                while(ready_signal->load(cuda::memory_order_acquire)!=uint32_t(layer+1)){
                    if(worker_abort.load(std::memory_order_acquire))break;
                    _mm_pause();if(++spins==4096){std::this_thread::yield();spins=0;}
                }
                if(worker_abort.load(std::memory_order_acquire))break;
                if(!worker_error&&!cancel.load()){
                    try{
                        for(int row=0;row<n;row++)std::memcpy(routes.data()+(size_t(row)*c.layers+layer)*c.topk,
                            host_ids.as<int64_t>()+row*c.topk,size_t(c.topk)*8);
                        uint64_t counts[3]{};const auto started=Clock::now();
                        int code=cpu_run(cpu,cpu_table.data()+size_t(layer)*c.experts*9,
                            gpu_table.data()+size_t(layer)*c.experts*9,c.experts,
                            host_ids.as<int64_t>(),host_x.as<uint16_t>(),n,host_cpu.as<uint16_t>(),counts);
                        worker_report.cpu_ns+=elapsed(started);
                        if(!code){worker_report.cpu_rows+=counts[0];worker_report.gpu_rows+=counts[1];
                            worker_report.cpu_groups+=counts[2];}
                        if(code)worker_error=code;
                    }catch(...){worker_error=-1;}
                }
                if(worker_error||cancel.load())std::memset(host_cpu.p,0,size_t(n)*c.topk*c.hidden*2);
                ++worker_report.window_poll_jobs;
                // Always release the GPU wait, including errors/cancellation.
                done_signal->store(uint32_t(layer+1),cuda::memory_order_release);
            }
            _mm_setcsr(previous);
            {std::lock_guard<std::mutex> lock(worker_mutex);worker_finished=true;}
            worker_done.notify_all();
        }
    }
    void wait_worker(){
        std::unique_lock<std::mutex> lock(worker_mutex);
        worker_done.wait(lock,[&]{return worker_finished;});
    }
    void window_body(int n){
        const size_t hbytes=size_t(c.hidden)*2;
        void* current=x.p;
        for(int layer=0;layer<c.layers;layer++){
            auto& region=graph(0,n,layer);
            copy(region.p[0],current,n*hbytes);copy(region.p[1],states.p,size_t(n)*16);
            region.launch(stream);
            copy(host_ids.p,region.p[4],size_t(n)*c.topk*8,cudaMemcpyDeviceToHost);
            copy(host_x.p,region.p[3],n*hbytes,cudaMemcpyDeviceToHost);
            copy(host_status.as<int32_t>()+layer*c.max_rows,region.p[6],size_t(n)*4,cudaMemcpyDeviceToHost);
            check(write_value(reinterpret_cast<CUstream>(stream),reinterpret_cast<CUdeviceptr>(signals_device),
                uint32_t(layer+1),CU_STREAM_WRITE_VALUE_DEFAULT)==CUDA_SUCCESS,"window ready signal failed");
            check(gpu_run(table.as<uint64_t>(),static_cast<int64_t*>(region.p[4]),region.p[3],
                activation.p,gpu_output.p,n,layer,c.experts,c.hidden,c.intermediate,c.topk,c.limit,stream)==0,
                "window GPU experts failed");
            check(wait_value(reinterpret_cast<CUstream>(stream),reinterpret_cast<CUdeviceptr>(signals_device)+64,
                uint32_t(layer+1),CU_STREAM_WAIT_VALUE_EQ)==CUDA_SUCCESS,"window CPU wait failed");
            copy(cpu_output.p,host_cpu.p,size_t(n)*c.topk*hbytes,cudaMemcpyHostToDevice);
            check(gpu_merge(table.as<uint64_t>(),static_cast<int64_t*>(region.p[4]),gpu_output.p,
                cpu_output.p,merged.p,n,layer,c.experts,c.hidden,c.topk,stream)==0,"window merge failed");
            auto& combine=graph(1,n);
            copy(combine.p[0],region.p[2],n*hbytes);
            copy(combine.p[1],region.p[5],size_t(n)*c.topk*2);
            copy(combine.p[2],merged.p,size_t(n)*c.topk*hbytes);
            combine.launch(stream);current=combine.p[3];
            for(int a=0;a<3;a++)if(layer==c.aux_layers[a])
                cu(cudaMemcpy2DAsync(aux.as<uint16_t>()+a*c.hidden,3*hbytes,current,hbytes,
                    hbytes,n,cudaMemcpyDeviceToDevice,stream));
        }
        auto& head=graph(2,n);copy(head.p[0],current,n*hbytes);head.launch(stream);
        copy(host_selected.p,head.p[2],size_t(n)*8,cudaMemcpyDeviceToHost);
    }
    void prepare_windows(){
        if(!windows.empty()){window_enabled=true;return;}
        static_assert(sizeof(Signal)==4,"unexpected system signal representation");
        cudaDriverEntryPointQueryResult query;
        cu(cudaGetDriverEntryPointByVersion("cuStreamWriteValue32",reinterpret_cast<void**>(&write_value),
             12000,cudaEnableDefault,&query));
        check(query==cudaDriverEntryPointSuccess&&write_value,"stream write32 unavailable");
        cu(cudaGetDriverEntryPointByVersion("cuStreamWaitValue32",reinterpret_cast<void**>(&wait_value),
             12000,cudaEnableDefault,&query));
        check(query==cudaDriverEntryPointSuccess&&wait_value,"stream wait32 unavailable");
        cu(cudaHostAlloc(&signals_host,128,cudaHostAllocMapped));
        cu(cudaHostGetDevicePointer(&signals_device,signals_host,0));
        ready_signal=new(signals_host) Signal(0);
        done_signal=new(static_cast<unsigned char*>(signals_host)+64) Signal(0);
        const cudaStream_t caller=stream;cudaStream_t capture=nullptr;
        cu(cudaStreamCreateWithFlags(&capture,cudaStreamNonBlocking));
        stream=capture;
        try{
            for(int n=1;n<=c.max_rows;n++){
                auto window=std::make_unique<Graph>();
                cu(cudaStreamBeginCapture(capture,cudaStreamCaptureModeThreadLocal));
                try{window_body(n);}
                catch(...){cudaGraph_t invalid=nullptr;cudaStreamEndCapture(capture,&invalid);
                    if(invalid)cudaGraphDestroy(invalid);throw;}
                cu(cudaStreamEndCapture(capture,&window->source));window->owns_source=true;
                cu(cudaGraphInstantiate(&window->exec,window->source,nullptr,nullptr,0));
                windows[n]=std::move(window);
            }
            stream=caller;cu(cudaStreamDestroy(capture));capture=nullptr;
            worker=std::thread([this]{worker_loop();});window_enabled=true;
        }catch(...){stream=caller;if(capture)cudaStreamDestroy(capture);windows.clear();throw;}
    }
    Graph* run_window(int n,EagleReport& report){
        check(windows.count(n)&&worker.joinable(),"window executor not prepared");
        ready_signal->store(0,cuda::memory_order_relaxed);
        done_signal->store(0,cuda::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        {std::lock_guard<std::mutex> lock(worker_mutex);
         check(worker_finished&&!worker_pending,"window worker busy");
         worker_finished=false;worker_pending=true;worker_rows=n;worker_mxcsr=_mm_getcsr();
         worker_abort.store(false,std::memory_order_release);}
        worker_wake.notify_one();
        try{
            windows.at(n)->launch(stream);
            cu(cudaStreamSynchronize(stream));
        }catch(...){worker_abort.store(true,std::memory_order_release);wait_worker();throw;}
        wait_worker();
        report.cpu_rows+=worker_report.cpu_rows;report.gpu_rows+=worker_report.gpu_rows;
        report.cpu_groups+=worker_report.cpu_groups;report.cpu_ns+=worker_report.cpu_ns;
        report.window_poll_jobs+=worker_report.window_poll_jobs;++report.window_graphs;
        check(!cancel.load(),"Eagle generation cancelled");
        if(worker_error==4){
            // CPU workers acknowledged every later wait without dereferencing
            // absent weights. No tentative KV/logits/routes are committed.
            // Recompute from unchanged embeddings and prefix KV through the
            // native layer path, which loads/resumes each fault in place.
            ++report.window_faults;return nullptr;
        }
        check(!worker_error,"persistent window CPU experts failed");
        for(int layer=0;layer<c.layers;layer++)for(int row=0;row<n;row++)
            check(host_status.as<int32_t>()[layer*c.max_rows+row]==0,"invalid window attention state");
        return &graph(2,n);
    }
