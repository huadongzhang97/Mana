// Included inside mana_engine_decode. Optional DMA is submitted by the native service.
struct Context;
struct Handoff {
    using StreamValue=int(CUDAAPI *)(void*,unsigned long long,unsigned int,unsigned int);
    struct Job {
        T x,ids,weights,host_x,host_ids,host_out,mid,projected,weighted,out;
        T gate,down,bases,order,cpu_rows,copy_sources;
        void* mapped_output=nullptr;
        cudaGraphExec_t graph=nullptr;
        std::vector<int64_t> sources,cpu_pointers;
        std::vector<int> route_order;
        int64_t shared=0;
    };
    Context* owner;
    std::vector<Job> jobs;
    std::vector<bool> resident,eligible;
    std::vector<int64_t> functions;
    T table;
    uint32_t* signals=nullptr;void* device_signals=nullptr;
    StreamValue write_value=nullptr,wait_value=nullptr;
    std::thread thread;
    std::atomic<bool> stop{false};
    std::exception_ptr error;
    std::atomic<bool> enabled{false};
    bool graphs=false,dma=false,incremental=false;
    bool supply_optimized=true;
    cudaStream_t copy_stream=nullptr;
    uint64_t calls=0,fences=0,replays=0,mapped_bytes=0,capture_drains=0,empty_dma=0;
    Handoff(Context* value,std::vector<int64_t> f);
    ~Handoff();
    void refresh();
    void refresh_layers(const std::vector<int64_t>& selected);
    void cpu_job(int layer);
    T run(int layer,T x,T ids,T weights,int64_t shared);
    void submit(int layer,T x,T ids,T weights,int64_t shared,cudaStream_t st,bool capturing=false);
};
