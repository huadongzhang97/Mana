#include "gpt_eagle.h"
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda/atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <xmmintrin.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
uint64_t elapsed(Clock::time_point t){return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();}
thread_local std::string error;
void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
void cu(cudaError_t code){if(code!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(code));}
struct Buffer {
    void* p=nullptr;bool host=false;
    ~Buffer(){if(p){if(host)cudaFreeHost(p);else cudaFree(p);}}
    void alloc(size_t bytes,bool pinned=false){host=pinned;if(host)cu(cudaHostAlloc(&p,bytes,cudaHostAllocDefault));else cu(cudaMalloc(&p,bytes));}
    template<class T>T* as(){return static_cast<T*>(p);}
};
struct Graph {
    cudaGraphExec_t exec=nullptr;cudaGraph_t source=nullptr;bool owns_source=false;std::vector<void*> p;
    ~Graph(){if(exec)cudaGraphExecDestroy(exec);if(owns_source&&source)cudaGraphDestroy(source);}
    void launch(cudaStream_t stream){
        cudaStreamCaptureStatus status;cu(cudaStreamIsCapturing(stream,&status));
        if(status==cudaStreamCaptureStatusActive){
            cudaGraph_t parent=nullptr;const cudaGraphNode_t* deps=nullptr;size_t count=0;
            unsigned long long id=0;cudaGraphNode_t child=nullptr;
            cu(cudaStreamGetCaptureInfo_v2(stream,&status,&id,&parent,&deps,&count));
            check(source!=nullptr,"missing child graph source");
            cu(cudaGraphAddChildGraphNode(&child,parent,deps,count,source));
            cu(cudaStreamUpdateCaptureDependencies(stream,&child,1,cudaStreamSetCaptureDependencies));
        }else cu(cudaGraphLaunch(exec,stream));
    }
};
using CpuCreate=void*(*)(int,int,int,int,float);
using CpuRun=int(*)(void*,const uint64_t*,const uint64_t*,int,const int64_t*,const uint16_t*,int,uint16_t*,uint64_t*);
using CpuDestroy=void(*)(void*);
using GpuRun=int(*)(const uint64_t*,const int64_t*,const void*,void*,void*,int,int,int,int,int,int,float,void*);
using GpuMerge=int(*)(const uint64_t*,const int64_t*,const void*,const void*,void*,int,int,int,int,int,void*);
using Argmax=int(*)(const void*,int64_t*,int,int,void*);
struct Context {
    EagleConfig c;cudaStream_t stream;const uint16_t* embedding;
    CpuRun cpu_run;CpuDestroy cpu_destroy;GpuRun gpu_run;GpuMerge gpu_merge;Argmax argmax;
    void* cpu=nullptr;cudaEvent_t ready=nullptr,submitted=nullptr;
    std::atomic<bool> active{false},cancel{false};
    std::map<std::tuple<int,int,int>,std::unique_ptr<Graph>> graphs;
    std::vector<uint64_t> cpu_table,gpu_table;
    Buffer table,x,states,aux,activation,gpu_output,cpu_output,merged,draft_hidden,selected;
    Buffer host_states,host_ids,host_x,host_cpu,host_selected,host_status;
    std::vector<int64_t> routes;
    bool tables_ready=false,window_enabled=false;
    using Signal=cuda::atomic<uint32_t,cuda::thread_scope_system>;
    using MemOp=CUresult(CUDAAPI*)(CUstream,CUdeviceptr,cuuint32_t,unsigned int);
    MemOp write_value=nullptr,wait_value=nullptr;
    void* signals_host=nullptr;void* signals_device=nullptr;
    Signal* ready_signal=nullptr;Signal* done_signal=nullptr;
    std::map<int,std::unique_ptr<Graph>> windows;
    std::thread worker;
    std::mutex worker_mutex;std::condition_variable worker_wake,worker_done;
    bool worker_stop=false,worker_pending=false,worker_finished=true;
    int worker_rows=0,worker_error=0;unsigned worker_mxcsr=0x1f80;
    std::atomic<bool> worker_abort{false};
    EagleReport worker_report{};

    Context(const EagleConfig& config,const uint64_t* f,const void* emb,void* cs):
        c(config),stream(static_cast<cudaStream_t>(cs)),embedding(static_cast<const uint16_t*>(emb)) {
        check(c.layers>0&&c.experts>0&&c.hidden>0&&c.intermediate>0&&c.hidden%32==0&&
              c.intermediate%32==0&&c.topk>0&&c.topk<=16&&c.topk<=c.experts&&
              c.vocab>0&&c.context>0&&c.max_rows>=2&&c.max_rows<=8,"invalid Eagle geometry");
        check(c.aux_layers[0]>=0&&c.aux_layers[0]<c.aux_layers[1]&&
              c.aux_layers[1]<c.aux_layers[2]&&c.aux_layers[2]<c.layers,"invalid auxiliary layers");
        for(int i=0;i<6;i++)check(f[i]!=0,"missing Eagle function");
        cpu_run=reinterpret_cast<CpuRun>(f[1]);cpu_destroy=reinterpret_cast<CpuDestroy>(f[2]);
        gpu_run=reinterpret_cast<GpuRun>(f[3]);gpu_merge=reinterpret_cast<GpuMerge>(f[4]);argmax=reinterpret_cast<Argmax>(f[5]);
        const size_t n=c.max_rows,h=c.hidden,k=c.topk;
        cpu_table.resize(size_t(c.layers)*c.experts*9);gpu_table.resize(cpu_table.size());
        table.alloc(cpu_table.size()*8);x.alloc(n*h*2);states.alloc(n*2*8);aux.alloc(n*3*h*2);
        activation.alloc(n*k*c.intermediate*2);gpu_output.alloc(n*k*h*2);
        cpu_output.alloc(n*k*h*2);merged.alloc(n*k*h*2);draft_hidden.alloc(h*2);selected.alloc(n*8);
        host_states.alloc(n*2*8,true);host_ids.alloc(n*k*8,true);host_x.alloc(n*h*2,true);
        host_cpu.alloc(n*k*h*2,true);host_selected.alloc(n*8,true);host_status.alloc((size_t(c.layers)*n+1)*4,true);
        routes.resize(n*c.layers*k);
        try {
            cu(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
            cu(cudaEventCreateWithFlags(&submitted,cudaEventDisableTiming));
            cpu=reinterpret_cast<CpuCreate>(f[0])(c.threads,c.hidden,c.intermediate,c.topk,c.limit);
            check(cpu!=nullptr,"CPU batch pool creation failed");
        }catch(...){if(ready)cudaEventDestroy(ready);if(submitted)cudaEventDestroy(submitted);throw;}
    }
    ~Context(){
        {std::lock_guard<std::mutex> lock(worker_mutex);worker_stop=true;worker_abort.store(true);}
        worker_wake.notify_all();if(worker.joinable())worker.join();
        windows.clear();graphs.clear();
        if(signals_host){if(ready_signal)ready_signal->~Signal();if(done_signal)done_signal->~Signal();cudaFreeHost(signals_host);}
        if(cpu)cpu_destroy(cpu);if(ready)cudaEventDestroy(ready);if(submitted)cudaEventDestroy(submitted);
    }
    Graph& graph(int kind,int n,int layer=0){
        auto it=graphs.find({kind,n,layer});check(it!=graphs.end(),"missing native Eagle graph");return *it->second;
    }
    void copy(void* dst,const void* src,size_t bytes,cudaMemcpyKind kind=cudaMemcpyDeviceToDevice) {
        if(dst!=src)cu(cudaMemcpyAsync(dst,src,bytes,kind,stream));
    }
    void upload_tables(){
        copy(table.p,gpu_table.data(),gpu_table.size()*8,cudaMemcpyHostToDevice);
        cu(cudaStreamSynchronize(stream));tables_ready=true;
    }
    void demand_rows(int layer,int n,EagleDemand demand,void* user){
        std::vector<int64_t> missing;
        for(int i=0;i<n*c.topk;i++){
            const int64_t e=host_ids.as<int64_t>()[i];
            check(e>=0&&e<c.experts,"invalid native Eagle route");
            const size_t offset=(size_t(layer)*c.experts+e)*9;
            if(!cpu_table[offset]&&!gpu_table[offset]&&std::find(missing.begin(),missing.end(),e)==missing.end())
                missing.push_back(e);
        }
        if(missing.empty())return;
        check(demand!=nullptr,"Eagle expert absent from RAM/GPU and no demand loader");
        cu(cudaStreamSynchronize(stream)); // old addresses are quiescent before republishing
        std::vector<int64_t> needed;
        for(int i=0;i<n*c.topk;i++){
            const int64_t e=host_ids.as<int64_t>()[i];
            if(!gpu_table[(size_t(layer)*c.experts+e)*9]&&std::find(needed.begin(),needed.end(),e)==needed.end())
                needed.push_back(e);
        }
        check(demand(layer,needed.data(),int(needed.size()),cpu_table.data(),gpu_table.data(),user)==0,
              "Eagle demand load failed");
        upload_tables();
        for(auto e:missing)check(cpu_table[(size_t(layer)*c.experts+e)*9]||gpu_table[(size_t(layer)*c.experts+e)*9],
                                 "demand loader did not publish a requested expert");
    }
    Graph& verify(const int64_t* ids,int n,int pos,EagleReport& report,EagleDemand demand,void* user){
        check(tables_ready&&ids&&n>=1&&n<=c.max_rows&&pos>=0&&pos<=c.context-n,"invalid verify state");
        auto* hs=host_states.as<int64_t>();
        const size_t hbytes=size_t(c.hidden)*2;
        for(int i=0;i<n;i++){
            check(ids[i]>=0&&ids[i]<c.vocab,"invalid verify token");
            hs[2*i]=ids[i];hs[2*i+1]=pos+i;
            copy(x.as<uint16_t>()+size_t(i)*c.hidden,embedding+size_t(ids[i])*c.hidden,hbytes);
        }
        copy(states.p,hs,size_t(n)*16,cudaMemcpyHostToDevice);
        if(window_enabled){if(auto* completed=run_window(n,report))return *completed;}
        void* current=x.p;
        for(int layer=0;layer<c.layers;layer++){
            check(!cancel.load(),"Eagle generation cancelled");
            auto& region=graph(0,n,layer);
            copy(region.p[0],current,n*hbytes);copy(region.p[1],states.p,size_t(n)*16);
            region.launch(stream);
            copy(host_ids.p,region.p[4],size_t(n)*c.topk*8,cudaMemcpyDeviceToHost);
            copy(host_x.p,region.p[3],n*hbytes,cudaMemcpyDeviceToHost);
            copy(host_status.as<int32_t>()+layer*c.max_rows,region.p[6],size_t(n)*4,cudaMemcpyDeviceToHost);
            cu(cudaEventRecord(ready,stream));
            check(gpu_run(table.as<uint64_t>(),static_cast<int64_t*>(region.p[4]),region.p[3],
                  activation.p,gpu_output.p,n,layer,c.experts,c.hidden,c.intermediate,c.topk,c.limit,stream)==0,
                  "GPU batch expert launch failed");
            cu(cudaEventRecord(submitted,stream));
            const auto flush=cudaEventQuery(submitted);
            check(flush==cudaSuccess||flush==cudaErrorNotReady,"GPU batch submission failed");
            cu(cudaEventSynchronize(ready));
            // Only the fault path drains/reloads. Normal resident execution does
            // not call Python, inspect cache objects or rebuild descriptor tables.
            bool absent=false;
            for(int i=0;i<n*c.topk;i++){
                const int64_t e=host_ids.as<int64_t>()[i];check(e>=0&&e<c.experts,"invalid route");
                const size_t slot=(size_t(layer)*c.experts+e)*9;
                absent|=!cpu_table[slot]&&!gpu_table[slot];
            }
            if(absent){
                demand_rows(layer,n,demand,user);
                check(gpu_run(table.as<uint64_t>(),static_cast<int64_t*>(region.p[4]),region.p[3],
                      activation.p,gpu_output.p,n,layer,c.experts,c.hidden,c.intermediate,c.topk,c.limit,stream)==0,
                      "GPU batch expert relaunch failed");
            }
            for(int row=0;row<n;row++)std::memcpy(routes.data()+(size_t(row)*c.layers+layer)*c.topk,
                host_ids.as<int64_t>()+row*c.topk,size_t(c.topk)*8);
            uint64_t counts[3]{};const auto cpu_started=Clock::now();
            check(cpu_run(cpu,cpu_table.data()+size_t(layer)*c.experts*9,
                  gpu_table.data()+size_t(layer)*c.experts*9,c.experts,host_ids.as<int64_t>(),
                  host_x.as<uint16_t>(),n,host_cpu.as<uint16_t>(),counts)==0,"CPU batch experts failed");
            report.cpu_ns+=elapsed(cpu_started);report.cpu_rows+=counts[0];
            report.gpu_rows+=counts[1];report.cpu_groups+=counts[2];
            if(counts[0])copy(cpu_output.p,host_cpu.p,size_t(n)*c.topk*hbytes,cudaMemcpyHostToDevice);
            check(gpu_merge(table.as<uint64_t>(),static_cast<int64_t*>(region.p[4]),gpu_output.p,
                  cpu_output.p,merged.p,n,layer,c.experts,c.hidden,c.topk,stream)==0,"GPU merge failed");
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
        cu(cudaStreamSynchronize(stream));
        for(int layer=0;layer<c.layers;layer++)for(int row=0;row<n;row++)
            check(host_status.as<int32_t>()[layer*c.max_rows+row]==0,"invalid verifier attention state");
        return head;
    }
#include "gpt_eagle_window.inl"
    int64_t draft(const void* features,int kind,int64_t token,int pos){
        check(pos>=0&&pos<c.context&&token>=0&&token<c.vocab,"invalid draft state");
        auto& g=graph(kind,1);
        auto* hs=host_states.as<int64_t>();hs[0]=token;hs[1]=pos;
        copy(g.p[0],features,size_t(c.hidden)*(kind==3?3:1)*2);
        copy(g.p[1],hs,16,cudaMemcpyHostToDevice);g.launch(stream);
        copy(draft_hidden.p,g.p[2],size_t(c.hidden)*2);
        copy(host_selected.p,g.p[3],8,cudaMemcpyDeviceToHost);
        copy(host_status.p,g.p[4],4,cudaMemcpyDeviceToHost);cu(cudaStreamSynchronize(stream));
        check(*host_status.as<int32_t>()==0,"invalid draft attention state");
        const int64_t next=*host_selected.as<int64_t>();check(next>=0&&next<c.vocab,"invalid draft output");
        return next;
    }
};
struct Busy {
    Context& c;
    explicit Busy(Context& v):c(v){check(!c.active.exchange(true),"Eagle context busy");c.cancel.store(false);}
    ~Busy(){cudaStreamSynchronize(c.stream);c.active.store(false);}
};
Context& context(void* p){check(p!=nullptr,"null Eagle context");return *static_cast<Context*>(p);}
}
EAGLE_API int eagle_abi(){return 4;}
EAGLE_API const char* eagle_last_error(){return error.c_str();}
EAGLE_API void* eagle_create(const EagleConfig* c,const uint64_t* f,const void* embedding,void* stream){
    try{check(c&&f&&embedding,"invalid create arguments");auto* p=new Context(*c,f,embedding,stream);error.clear();return p;}
    catch(const std::exception& e){error=e.what();return nullptr;}
}
EAGLE_API int eagle_set_graph(void* opaque,int kind,int n,int layer,uint64_t raw,const uint64_t* ptrs,int count){
    try{
        auto& d=context(opaque);check(!d.active&&raw&&ptrs,"invalid graph registration");
        const int expected=kind==0?7:kind==1?4:kind==2?3:5;
        check(kind>=0&&kind<=4&&count==expected&&n>=1&&n<=d.c.max_rows&&
              layer>=0&&layer<(kind==0?d.c.layers:1)&&(kind<3||n==1),"invalid graph geometry");
        auto g=std::make_unique<Graph>();
        for(int i=0;i<count;i++){check(ptrs[i]!=0,"null graph buffer");g->p.push_back(reinterpret_cast<void*>(ptrs[i]));}
        check(d.windows.empty(),"graphs locked after window preparation");
        g->source=reinterpret_cast<cudaGraph_t>(raw);
        cu(cudaGraphInstantiate(&g->exec,g->source,nullptr,nullptr,0));
        d.graphs[{kind,n,layer}]=std::move(g);error.clear();return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
EAGLE_API int eagle_prepare_windows(void* opaque){
    try{auto& d=context(opaque);check(!d.active,"active context");d.prepare_windows();error.clear();return 0;}
    catch(const std::exception& e){error=e.what();return -1;}
}
EAGLE_API int eagle_set_window_graph(void* opaque,int enabled){
    try{auto& d=context(opaque);check(!d.active&&(enabled==0||enabled==1),"invalid window mode");
        check(!enabled||!d.windows.empty(),"window graphs not prepared");d.window_enabled=enabled!=0;return 0;}
    catch(const std::exception& e){error=e.what();return -1;}
}
EAGLE_API int eagle_set_tables(void* opaque,const uint64_t* cpu,const uint64_t* gpu){
    try{auto& d=context(opaque);check(!d.active&&cpu&&gpu,"invalid table registration");
        std::memcpy(d.cpu_table.data(),cpu,d.cpu_table.size()*8);std::memcpy(d.gpu_table.data(),gpu,d.gpu_table.size()*8);
        d.upload_tables();error.clear();return 0;}catch(const std::exception& e){error=e.what();return -1;}
}
EAGLE_API int eagle_verify(void* opaque,const int64_t* ids,int rows,int position,
        void* logits,void* aux,EagleReport* report,EagleDemand demand,void* user){
    try{auto& d=context(opaque);check(report,"missing report");Busy busy(d);*report={};report->position=position;
        const auto start=Clock::now();auto& head=d.verify(ids,rows,position,*report,demand,user);
        if(logits)d.copy(logits,head.p[1],size_t(rows)*d.c.vocab*2);
        if(aux)d.copy(aux,d.aux.p,size_t(rows)*3*d.c.hidden*2);
        cu(cudaStreamSynchronize(d.stream));report->position=position+rows;
        report->verify_ns=report->elapsed_ns=elapsed(start);error.clear();return 0;
    }catch(const std::exception& e){error=e.what();if(report)report->status=-1;return -1;}
}
EAGLE_API int eagle_generate(void* opaque,const void* initial_logits,const void* initial_aux,
    int position,int max_tokens,int depth,const int64_t* eos,int eos_count,
    int64_t* output,uint64_t* times,int64_t* committed_routes,int force_reject,
    void* final_logits,void* committed_aux,EagleReport* report,EagleEmit emit,void* emit_user,EagleDemand demand,void* demand_user){
    try{
        auto& d=context(opaque);check(report&&initial_logits&&initial_aux&&output&&times&&committed_routes,
                                    "missing generation buffers");
        check(final_logits&&committed_aux,"missing committed output buffers");
        check(position>=1&&max_tokens>=1&&position+max_tokens<=d.c.context&&
              depth>=1&&depth<d.c.max_rows&&eos_count>=0&&(!eos_count||eos),"invalid generation budget");
        Busy busy(d);*report={};report->position=position;
        const auto started=Clock::now();
        d.copy(final_logits,initial_logits,size_t(d.c.vocab)*2);
        const auto deliver=[&](int64_t token){
            const int ordinal=report->emitted;output[ordinal]=token;times[ordinal]=elapsed(started);++report->emitted;
            bool stop=false;
            if(emit&&emit(token,ordinal,times[ordinal],emit_user))stop=true;
            for(int i=0;i<eos_count;i++)if(token==eos[i])stop=true;
            return stop||d.cancel.load()||report->emitted>=max_tokens;
        };
        check(d.argmax(initial_logits,d.selected.as<int64_t>(),1,d.c.vocab,d.stream)==0,"initial argmax failed");
        d.copy(d.host_selected.p,d.selected.p,8,cudaMemcpyDeviceToHost);cu(cudaStreamSynchronize(d.stream));
        int64_t root=*d.host_selected.as<int64_t>();
        bool stop=deliver(root);
        if(!stop){
            auto t=Clock::now();int64_t next=d.draft(initial_aux,3,root,position-1);
            report->draft_ns+=elapsed(t);
            while(!stop){
                const int remaining=max_tokens-report->emitted;
                const int k=std::min({depth,remaining,d.c.context-report->position-1});
                check(k>=1,"insufficient speculative KV capacity");
                std::array<int64_t,8> input{},pred{},newly{};
                input[0]=root;input[1]=next;t=Clock::now();
                for(int j=1;j<k;j++)input[j+1]=d.draft(d.draft_hidden.p,4,input[j],report->position+j-1);
                if(force_reject)input[1]=(input[1]+1)%d.c.vocab;
                report->draft_ns+=elapsed(t);report->proposed+=k;
                const int base=report->position;
                t=Clock::now();auto& verified=d.verify(input.data(),k+1,base,*report,demand,demand_user);
                std::memcpy(pred.data(),d.host_selected.p,size_t(k+1)*8);
                report->verify_ns+=elapsed(t);++report->rounds;
                int accepted=0;while(accepted<k&&input[accepted+1]==pred[accepted])++accepted;
                report->accepted+=accepted;
                const int count=std::min(accepted+1,remaining);
                for(int i=0;i<count;i++)newly[i]=i<accepted?input[i+1]:pred[accepted];
                t=Clock::now();int committed=0;
                for(int i=0;i<count;i++){
                    d.copy(static_cast<uint16_t*>(committed_aux)+size_t(report->emitted-1)*3*d.c.hidden,
                        d.aux.as<uint16_t>()+size_t(i)*3*d.c.hidden,size_t(3)*d.c.hidden*2);
                    d.copy(final_logits,static_cast<uint16_t*>(verified.p[1])+size_t(i)*d.c.vocab,
                        size_t(d.c.vocab)*2);
                    std::memcpy(committed_routes+size_t(report->emitted-1)*d.c.layers*d.c.topk,
                        d.routes.data()+size_t(i)*d.c.layers*d.c.topk,size_t(d.c.layers)*d.c.topk*8);
                    ++committed;report->position=base+committed;root=newly[i];stop=deliver(root);
                    if(stop)break;
                }
                if(!stop)for(int i=0;i<committed;i++)
                    next=d.draft(d.aux.as<uint16_t>()+size_t(i)*3*d.c.hidden,3,newly[i],base+i);
                report->commit_ns+=elapsed(t);
            }
        }
        cu(cudaStreamSynchronize(d.stream));report->elapsed_ns=elapsed(started);error.clear();return 0;
    }catch(const std::exception& e){error=e.what();if(report)report->status=-1;return -1;}
}
EAGLE_API int eagle_cancel(void* opaque){if(!opaque)return -1;static_cast<Context*>(opaque)->cancel.store(true);return 0;}
EAGLE_API int eagle_destroy(void* opaque){
    try{if(!opaque)return 0;auto& d=context(opaque);check(!d.active,"destroying active Eagle context");
        cu(cudaStreamSynchronize(d.stream));delete &d;return 0;}
    catch(const std::exception& e){error=e.what();return -1;}
}
