// Native operators for compiled decoder programs. No Python model callbacks.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mana_engine_decode {
using T=at::Tensor;
using Clock=std::chrono::steady_clock;
void ck(cudaError_t v){TORCH_CHECK(v==cudaSuccess,cudaGetErrorString(v));}
void call(int v){TORCH_CHECK(v==0,"native expert kernel failed: ",v);}
template<class F> F fn(int64_t p){TORCH_CHECK(p,"missing native function");return reinterpret_cast<F>(p);}
cudaStream_t stream(){return c10::cuda::getCurrentCUDAStream();}
uint64_t ns(Clock::time_point p){return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-p).count();}
struct Object {virtual ~Object()=default;};
std::mutex registry_mutex;
std::unordered_map<int64_t,std::shared_ptr<Object>> registry;
int64_t next_id=1;
template<class V> std::shared_ptr<V> get(int64_t id){
    std::lock_guard<std::mutex> lock(registry_mutex);
    auto it=registry.find(id);TORCH_CHECK(it!=registry.end(),"closed native decoder object");
    auto value=std::dynamic_pointer_cast<V>(it->second);TORCH_CHECK(value,"wrong native decoder object type");
    return value;
}
int64_t put(std::shared_ptr<Object> value){
    std::lock_guard<std::mutex> lock(registry_mutex);auto id=next_id++;registry[id]=std::move(value);return id;
}
struct Segment:Object {
    cudaGraphExec_t graph=nullptr;
    cudaGraph_t source=nullptr;
    std::vector<T> inputs,outputs;
    int device;
    ~Segment(){c10::cuda::CUDAGuard guard(device);if(graph)cudaGraphExecDestroy(graph);if(source)cudaGraphDestroy(source);}
    void copy_inputs(const std::vector<T>& values){
        TORCH_CHECK(values.size()==inputs.size(),"native graph input count");
        c10::cuda::CUDAGuard guard(device);
        for(size_t i=0;i<values.size();i++){
            TORCH_CHECK(values[i].device()==inputs[i].device() &&
                values[i].sizes()==inputs[i].sizes() && values[i].scalar_type()==inputs[i].scalar_type(),
                "native graph input geometry");
            inputs[i].copy_(values[i],true);
        }
    }
    std::vector<T> run(const std::vector<T>& values){
        c10::cuda::CUDAGuard guard(device);copy_inputs(values);
        ck(cudaGraphLaunch(graph,stream()));return outputs;
    }
    std::vector<T> capture(const std::vector<T>& values){
        c10::cuda::CUDAGuard guard(device);copy_inputs(values);
        cudaStreamCaptureStatus status;cudaGraph_t parent=nullptr;
        const cudaGraphNode_t* dependencies=nullptr;size_t count=0;
        ck(cudaStreamGetCaptureInfo_v2(stream(),&status,nullptr,&parent,&dependencies,&count));
        TORCH_CHECK(status==cudaStreamCaptureStatusActive&&parent,"child graph needs active capture");
        cudaGraphNode_t node;
        ck(cudaGraphAddChildGraphNode(&node,parent,dependencies,count,source));
        ck(cudaStreamUpdateCaptureDependencies(stream(),&node,1,cudaStreamSetCaptureDependencies));
        return outputs;
    }
};
int64_t graph_create(int64_t raw,std::vector<T> inputs,std::vector<T> outputs){
    TORCH_CHECK(raw && !inputs.empty() && !outputs.empty(),"empty graph");
    auto s=std::make_shared<Segment>();s->inputs=std::move(inputs);s->outputs=std::move(outputs);
    s->device=s->inputs[0].get_device();
    c10::cuda::CUDAGuard guard(s->device);
    ck(cudaGraphClone(&s->source,reinterpret_cast<cudaGraph_t>(raw)));
    ck(cudaGraphInstantiateWithFlags(&s->graph,s->source,0));
    return put(s);
}
std::vector<T> graph(int64_t id,std::vector<T> values){return get<Segment>(id)->run(values);}

// One persistent coordinator invokes the existing native CPU worker team.
struct Worker {
    std::mutex mutex;std::condition_variable cv;std::thread thread;
    std::function<void()> job;std::exception_ptr error;bool ready=false,done=true,stop=false;
    Worker():thread([this]{
        std::unique_lock<std::mutex> lock(mutex);
        for(;;){
            cv.wait(lock,[&]{return ready||stop;});if(stop)return;
            auto work=std::move(job);ready=false;lock.unlock();
            std::exception_ptr failure;try{work();}catch(...){failure=std::current_exception();}
            lock.lock();error=failure;done=true;cv.notify_all();
        }
    }){}
    void submit(std::function<void()> work){
        std::lock_guard<std::mutex> lock(mutex);TORCH_CHECK(done&&!stop,"CPU worker busy");
        job=std::move(work);done=false;ready=true;error=nullptr;cv.notify_one();
    }
    void wait(){std::unique_lock<std::mutex> lock(mutex);cv.wait(lock,[&]{return done;});if(error)std::rethrow_exception(error);}
    ~Worker(){try{wait();}catch(...){} {std::lock_guard<std::mutex> lock(mutex);stop=true;cv.notify_all();}thread.join();}
};

#include "decode_handoff.h"
struct Context:Object {
    // Math family and expert storage encoding are independent.
    int family,layers,experts,hidden,middle,topk,quota,threads,device,bits,reduction_family;
    float limit;
    int64_t stride;
    std::vector<int64_t> cpu,gpu,offsets,sizes,down_types,functions;
    std::vector<int64_t> registered_starts,registered_ends;
    T staging,input_host,ids_host,output_host,activated,gpu_output,projected,fallback_host;
    Worker worker;
    std::unique_ptr<Handoff> handoff;
    std::vector<int64_t> handoff_functions;
    int fault_layer=-1;
    std::vector<int64_t> fault_ids,trace;
    uint64_t cpu_count=0,gpu_count=0,upload_bytes=0,cpu_ns=0,wait_ns=0,jobs=0,emitted=0;
    int64_t emit_address=0;
    std::atomic<bool> active{false};
    bool cancelled=false;
    bool deferred_faults=false;
    size_t trace_checkpoint=0;
    uint64_t token_rollbacks=0;
    uint64_t route_fences=0,token_fences=0;
    Context(std::vector<int64_t> c,std::vector<int64_t> f,T off,T len,T down)
        :family(c.at(0)),layers(c.at(1)),experts(c.at(2)),hidden(c.at(3)),middle(c.at(4)),
         topk(c.at(5)),quota(c.at(6)),threads(c.at(7)),device(c.at(8)),stride(c.at(9)),
         bits(c.size()>11?int(c.at(11)):(family==2?8:4)),
         reduction_family(c.size()>12?int(c.at(12)):family),
         limit(float(c.at(10))/1000000.f),functions(std::move(f)){
        TORCH_CHECK(family>=0&&family<=2&&layers>0&&experts>0&&hidden>0&&middle>0&&topk>0
            &&topk<=(family?16:8)&&quota>=0&&quota<=topk&&threads>0&&stride>0&&functions.size()==5
            &&(!family||limit>0)&&(bits==4||bits==8)&&reduction_family>=0&&reduction_family<=2,
            "invalid native expert geometry");
        TORCH_CHECK(off.device().is_cpu()&&len.device().is_cpu()&&down.device().is_cpu()
            &&off.scalar_type()==at::kLong&&len.scalar_type()==at::kLong&&down.scalar_type()==at::kLong
            &&off.is_contiguous()&&len.is_contiguous()&&down.is_contiguous()
            &&off.numel()==layers*9&&len.numel()==layers&&down.numel()==layers,"invalid descriptor metadata");
        offsets.assign(off.data_ptr<int64_t>(),off.data_ptr<int64_t>()+off.numel());
        sizes.assign(len.data_ptr<int64_t>(),len.data_ptr<int64_t>()+len.numel());
        down_types.assign(down.data_ptr<int64_t>(),down.data_ptr<int64_t>()+down.numel());
        for(auto bytes:sizes)TORCH_CHECK(bytes>=0&&bytes<=stride,"expert exceeds reserved staging");
        c10::cuda::CUDAGuard guard(device);
        auto dtype=family?at::kBFloat16:at::kFloat;
        auto cuda=at::TensorOptions().device(at::kCUDA,device).dtype(dtype);
        auto host=at::TensorOptions().device(at::kCPU).dtype(dtype).pinned_memory(true);
        staging=at::empty({topk,stride},cuda.dtype(at::kByte));
        input_host=at::empty({1,hidden},host);ids_host=at::empty({topk},host.dtype(at::kLong));
        output_host=at::empty({topk,hidden},host);
        // At most one encoded block, within the existing 128 MiB host
        // workspace alongside the store's 64 MiB I/O staging allocation.
        fallback_host=at::empty({stride},host.dtype(at::kByte));
        activated=at::empty({topk,middle},cuda);gpu_output=at::empty({topk,hidden},cuda);
        projected=at::empty_like(gpu_output);
        cpu.resize(size_t(layers)*experts*10);gpu.resize(cpu.size());
    }
    void publish(T h,T g){
        TORCH_CHECK(!active,"cannot change live native tables");
        for(auto t:{h,g})TORCH_CHECK(t.device().is_cpu()&&t.scalar_type()==at::kLong&&t.is_contiguous()
            &&t.numel()==int64_t(cpu.size()),"invalid native pointer table");
        cpu.assign(h.data_ptr<int64_t>(),h.data_ptr<int64_t>()+h.numel());
        gpu.assign(g.data_ptr<int64_t>(),g.data_ptr<int64_t>()+g.numel());
        fault_layer=-1;fault_ids.clear();
        if(handoff&&handoff->enabled)handoff->refresh();
    }
    T run(int layer,T x,T ids,T weights,int64_t shared_id){
        TORCH_CHECK(active&&!cancelled&&layer>=0&&layer<layers,"inactive/cancelled native executor");
        TORCH_CHECK(x.is_cuda()&&x.get_device()==device&&x.is_contiguous()&&x.numel()==hidden
            &&x.scalar_type()==(family?at::kBFloat16:at::kFloat)
            &&ids.is_cuda()&&ids.get_device()==device&&ids.scalar_type()==at::kLong&&ids.numel()==topk
            &&weights.is_cuda()&&weights.get_device()==device&&weights.scalar_type()==at::kFloat
            &&weights.numel()==topk&&weights.is_contiguous(),"invalid native expert inputs");
        c10::cuda::CUDAGuard guard(device);auto st=stream();
        // This same stream fence protects the preceding pinned output DMA.
        input_host.copy_(x,true);ids_host.copy_(ids.reshape({topk}),true);ck(cudaStreamSynchronize(st));
        ++route_fences;
        const auto* routes=ids_host.data_ptr<int64_t>();
        for(int j=0;j<topk;j++){
            TORCH_CHECK(routes[j]>=0&&routes[j]<experts,"invalid native route");
            for(int k=0;k<j;k++)TORCH_CHECK(routes[j]!=routes[k],"duplicate native route");
            size_t at=(size_t(layer)*experts+routes[j])*10;
            if(!gpu[at]&&!cpu[at]){
                fault_layer=layer;fault_ids.assign(routes,routes+topk);
                return at::empty({0},x.options());
            }
        }
        std::vector<int> order(topk);std::iota(order.begin(),order.end(),0);
        if(family)std::sort(order.begin(),order.end(),[&](int a,int b){return routes[a]<routes[b];});
        std::vector<int> cpu_rows,gpu_rows;
        std::vector<int64_t> cpu_table,gpu_table;
        for(int row=0;row<topk;row++){
            int rank=order[row];size_t at=(size_t(layer)*experts+routes[rank])*10;
            if(!gpu[at]&&int(cpu_rows.size())<quota){
                cpu_rows.push_back(row);
                if(family)cpu_table.insert(cpu_table.end(),cpu.begin()+at,cpu.begin()+at+9);
                else cpu_table.push_back(cpu[at]);
            }else{
                gpu_rows.push_back(row);
                if(gpu[at])gpu_table.insert(gpu_table.end(),gpu.begin()+at,gpu.begin()+at+9);
                else{
                    auto* target=staging.data_ptr<uint8_t>()+size_t(gpu_rows.size()-1)*stride;
                    auto source=reinterpret_cast<void*>(cpu[at+9]);
                    auto status=cudaSuccess;
                    int64_t copied=0,address=cpu[at+9];
                    while(copied<sizes[layer]){
                        int64_t pointer=address+copied,take=sizes[layer]-copied;
                        auto next=std::upper_bound(registered_starts.begin(),registered_starts.end(),pointer);
                        if(next!=registered_starts.begin()){
                            auto index=size_t(next-registered_starts.begin()-1);
                            if(pointer<registered_ends[index])take=std::min(take,registered_ends[index]-pointer);
                            else if(next!=registered_starts.end())take=std::min(take,*next-pointer);
                        }else if(next!=registered_starts.end())take=std::min(take,*next-pointer);
                        status=cudaMemcpyAsync(target+copied,reinterpret_cast<void*>(pointer),take,cudaMemcpyHostToDevice,st);
                        if(status!=cudaSuccess)break;
                        copied+=take;
                    }
                    if(status==cudaErrorInvalidValue){
                        // A host arena payload may straddle the registered
                        // prefix boundary. CUDA rejects a partly registered
                        // range; stage its original bytes in one pinned block.
                        cudaGetLastError();
                        ck(cudaStreamSynchronize(st));
                        std::memcpy(fallback_host.data_ptr(),source,sizes[layer]);
                        status=cudaMemcpyAsync(target,fallback_host.data_ptr(),sizes[layer],cudaMemcpyHostToDevice,st);
                    }
                    TORCH_CHECK(status==cudaSuccess,"expert upload failed at layer ",layer,
                        ", expert ",routes[rank],", bytes ",sizes[layer],": ",cudaGetErrorString(status));
                    upload_bytes+=sizes[layer];
                    for(int j=0;j<9;j++)gpu_table.push_back(offsets[layer*9+j]<0?0:
                        reinterpret_cast<int64_t>(target)+offsets[layer*9+j]);
                }
            }
        }
        bool submitted=false;
        try{
            if(!cpu_rows.empty()){
                worker.submit([this,layer,&cpu_table,&cpu_rows]{
                    auto start=Clock::now();
                    if(family){
                        using F=int(*)(const void*,const void*,void*,int,int,int,int,int,float,int);
                        call(fn<F>(functions[0])(cpu_table.data(),input_host.data_ptr(),output_host.data_ptr(),
                            int(cpu_rows.size()),hidden,middle,bits,family,limit,threads));
                    }else{
                        using F=int(*)(const void*,const float*,float*,int,int,int,int,int);
                        call(fn<F>(functions[0])(cpu_table.data(),input_host.data_ptr<float>(),output_host.data_ptr<float>(),
                            int(cpu_rows.size()),hidden,middle,int(down_types[layer]),threads));
                    }
                    cpu_ns+=ns(start);
                });submitted=true;
            }
            T shared;
            if(shared_id)shared=get<Segment>(shared_id)->run({x})[0];
            if(!gpu_rows.empty()){
                int count=int(gpu_rows.size());
                if(family){
                    std::vector<int64_t> gate,down;
                    for(int i=0;i<count;i++){
                        gate.insert(gate.end(),gpu_table.begin()+i*9,gpu_table.begin()+i*9+6);
                        down.insert(down.end(),gpu_table.begin()+i*9+6,gpu_table.begin()+i*9+9);
                    }
                    using G=int(*)(const void*,const void*,void*,int,int,int,int,int,float,void*);
                    using D=int(*)(const void*,const void*,void*,int,int,int,int,int,void*);
                    call(fn<G>(functions[1])(gate.data(),x.data_ptr(),activated.data_ptr(),count,middle,hidden,
                        bits,family,limit,st));
                    call(fn<D>(functions[2])(down.data(),activated.data_ptr(),gpu_output.data_ptr(),count,hidden,middle,
                        bits,middle,st));
                }else{
                    std::vector<int64_t> bases;for(int i=0;i<count;i++)bases.push_back(gpu_table[i*9]);
                    using F=int(*)(const int64_t*,const float*,float*,float*,int,int,int,int,int,int,void*);
                    call(fn<F>(functions[4])(bases.data(),x.data_ptr<float>(),activated.data_ptr<float>(),
                        gpu_output.data_ptr<float>(),hidden,middle,count,int(down_types[layer]),
                        int(offsets[layer*9+3]),int(offsets[layer*9+6]),st));
                }
                for(size_t i=0;i<gpu_rows.size();i++)projected[gpu_rows[i]].copy_(gpu_output[i]);
            }
            if(submitted){
                auto start=Clock::now();worker.wait();wait_ns+=ns(start);submitted=false;
                for(size_t i=0;i<cpu_rows.size();i++)projected[cpu_rows[i]].copy_(output_host[i],true);
            }
            cpu_count+=cpu_rows.size();gpu_count+=gpu_rows.size();++jobs;
            trace.push_back(layer);trace.insert(trace.end(),routes,routes+topk);
            T result;
            if(family){
                result=at::empty({1,hidden},x.options());
                using F=int(*)(const void*,const void*,const void*,void*,int,int,int,void*);
                call(fn<F>(functions[3])(projected.data_ptr(),weights.data_ptr(),order.data(),result.data_ptr(),
                    topk,hidden,reduction_family==2,st));
            }else result=(projected.unsqueeze(0)*weights.unsqueeze(-1)).sum(1);
            return shared.defined()?result+shared:result;
        }catch(...){
            auto failure=std::current_exception();
            if(submitted)try{worker.wait();}catch(...){}
            cudaStreamSynchronize(st);std::rethrow_exception(failure);
        }
    }
};
#include "decode_handoff.inl"
void configure_handoff(int64_t id,std::vector<int64_t> functions){
    auto c=get<Context>(id);TORCH_CHECK(!c->active&&!c->handoff,"handoff already initialized");
    TORCH_CHECK(functions.size()==3||functions.size()==4,"invalid device function count");c->handoff_functions=std::move(functions);
}
T f32_attention(T q,T k,T v,int64_t seen,int64_t function){
    TORCH_CHECK(q.is_cuda()&&k.device()==q.device()&&v.device()==q.device()
        &&q.scalar_type()==at::kFloat&&k.scalar_type()==at::kFloat&&v.scalar_type()==at::kFloat
        &&q.is_contiguous()&&k.is_contiguous()&&v.is_contiguous()
        &&q.dim()==3&&q.size(0)==1&&k.dim()==3&&v.sizes()==k.sizes()
        &&q.size(2)==k.size(2)&&k.size(0)>0&&q.size(1)%k.size(0)==0
        &&q.size(2)>0&&q.size(2)<=256&&seen>0&&seen<=k.size(1)&&seen<=1048576,
        "invalid F32 decode attention geometry");
    c10::cuda::CUDAGuard guard(q.device());
    auto parts=(seen+127)/128;
    auto partial=at::empty({q.size(1),parts,q.size(2)+2},q.options());
    auto output=at::empty({1,q.size(1)*q.size(2)},q.options());
    using F=int(*)(const void*,const void*,const void*,void*,void*,int,int,int,int,int,void*);
    call(fn<F>(function)(q.data_ptr(),k.data_ptr(),v.data_ptr(),partial.data_ptr(),output.data_ptr(),
        int(q.size(1)),int(k.size(0)),int(q.size(2)),int(seen),int(k.size(1)),stream()));
    return output;
}
void set_handoff(int64_t id,bool enabled){
    auto c=get<Context>(id);TORCH_CHECK(!c->active,"live handoff change");
    if(enabled&&!c->handoff)c->handoff=std::make_unique<Handoff>(c.get(),c->handoff_functions);
    if(c->handoff)c->handoff->enabled=enabled;
}
void set_transfer_graph(int64_t id,bool enabled){
    auto c=get<Context>(id);TORCH_CHECK(!c->active,"live graph change");
    TORCH_CHECK(!enabled||(c->handoff&&c->handoff->enabled),"expert graph requires persistent handoff");
    if(c->handoff)c->handoff->graphs=enabled;
}
void set_copy_engine(int64_t id,bool enabled){
    auto c=get<Context>(id);TORCH_CHECK(!c->active,"live copy engine change");
    TORCH_CHECK(!enabled||(c->handoff&&c->handoff->enabled&&c->handoff->functions.size()==4),
        "copy engine requires persistent handoff and select-only kernel");
    if(!c->handoff||c->handoff->dma==enabled)return;
    auto& h=*c->handoff;
    for(auto& j:h.jobs)if(j.graph){ck(cudaGraphExecDestroy(j.graph));j.graph=nullptr;j.sources.clear();}
    h.dma=enabled;
}
void configure_cpu(int64_t id,int64_t quota,int64_t function){
    auto c=get<Context>(id);
    TORCH_CHECK(!c->active&&quota>=0&&quota<=c->topk,"invalid/live CPU quota change");
    TORCH_CHECK(function>0,"missing CPU backend");
    c->functions[0]=function;
    if(c->quota==quota)return;
    c10::cuda::CUDAGuard guard(c->device);
    if(c->handoff){
        for(auto& j:c->handoff->jobs)if(j.graph){ck(cudaGraphExecDestroy(j.graph));j.graph=nullptr;j.sources.clear();}
    }
    c->quota=int(quota);
    if(c->handoff&&c->handoff->enabled)c->handoff->refresh();
}
void set_incremental_refresh(int64_t id,bool enabled){
    auto c=get<Context>(id);TORCH_CHECK(!c->active,"live refresh policy change");
    if(c->handoff)c->handoff->incremental=enabled;
}
std::vector<int64_t> handoff_stats(int64_t id){
    auto c=get<Context>(id);if(!c->handoff)return {0,int64_t(c->route_fences),0,0,0,int64_t(c->token_fences),0,0};
    auto& h=*c->handoff;return {int64_t(h.calls),int64_t(h.fences+c->route_fences),int64_t(h.replays),
        int64_t(h.mapped_bytes),int64_t(c->token_rollbacks),int64_t(c->token_fences),int64_t(h.capture_drains),int64_t(h.empty_dma)};
}
void set_deferred(int64_t id,bool enabled){
    auto c=get<Context>(id);TORCH_CHECK(!c->active,"live transaction change");
    TORCH_CHECK(!enabled||(c->handoff&&c->handoff->enabled),"deferred faults require persistent handoff");
    c->deferred_faults=enabled;
}
void group_begin(int64_t id,bool enabled){
    auto c=get<Context>(id);
    TORCH_CHECK(c->active&&c->fault_layer<0,"group boundary before fault recovery");
    TORCH_CHECK(c->handoff&&c->handoff->enabled,"group checkpoints require persistent handoff");
    c->deferred_faults=enabled;c->trace_checkpoint=c->trace.size();
}
void token_begin(int64_t id){auto c=get<Context>(id);c->trace_checkpoint=c->trace.size();}
bool token_complete(int64_t id){
    auto c=get<Context>(id);ck(cudaStreamSynchronize(stream()));++c->token_fences;
    if(c->handoff&&c->handoff->error)std::rethrow_exception(c->handoff->error);
    return c->fault_layer<0;
}
void token_rollback(int64_t id){auto c=get<Context>(id);c->trace.resize(c->trace_checkpoint);++c->token_rollbacks;}
int64_t create(std::vector<int64_t> c,std::vector<int64_t> f,T off,T len,T down){
    return put(std::make_shared<Context>(c,f,off,len,down));
}
void publish(int64_t id,T cpu,T gpu){get<Context>(id)->publish(cpu,gpu);}
void set_registration(int64_t id,std::vector<int64_t> starts,std::vector<int64_t> ends){
    auto c=get<Context>(id);TORCH_CHECK(!c->active&&starts.size()==ends.size(),"invalid registration update");
    for(size_t i=0;i<starts.size();i++)
        TORCH_CHECK(starts[i]>0&&ends[i]>starts[i]&&(!i||starts[i]>=ends[i-1]),"invalid registered host ranges");
    c->registered_starts=std::move(starts);c->registered_ends=std::move(ends);
}
void update_table(int64_t id,T slots,T descriptors,bool gpu){
    auto c=get<Context>(id);TORCH_CHECK(!c->active,"cannot update active expert table");
    TORCH_CHECK(slots.device().is_cpu()&&descriptors.device().is_cpu()
        &&slots.scalar_type()==at::kLong&&descriptors.scalar_type()==at::kLong
        &&slots.is_contiguous()&&descriptors.is_contiguous()
        &&descriptors.numel()==slots.numel()*10,"invalid incremental descriptors");
    auto ids=slots.data_ptr<int64_t>();auto data=descriptors.data_ptr<int64_t>();
    for(int64_t i=0;i<slots.numel();i++)
        TORCH_CHECK(ids[i]>=0&&ids[i]<int64_t(c->layers)*c->experts,"invalid descriptor slot");
    auto& table=gpu?c->gpu:c->cpu;
    for(int64_t i=0;i<slots.numel();i++)
        std::copy(data+i*10,data+i*10+10,table.begin()+ids[i]*10);
    c->fault_layer=-1;c->fault_ids.clear();
    if(c->handoff&&c->handoff->enabled){
        if(c->handoff->incremental){
            std::vector<int64_t> layers;
            for(int64_t i=0;i<slots.numel();i++)layers.push_back(ids[i]/c->experts);
            std::sort(layers.begin(),layers.end());layers.erase(std::unique(layers.begin(),layers.end()),layers.end());
            if(!layers.empty())c->handoff->refresh_layers(layers);
        }else c->handoff->refresh();
    }
}
void update_host(int64_t id,T slots,T descriptors){update_table(id,slots,descriptors,false);}
void update_gpu(int64_t id,T slots,T descriptors){update_table(id,slots,descriptors,true);}
void begin(int64_t id,int64_t callback){
    auto c=get<Context>(id);TORCH_CHECK(!c->active,"native generation already active");
    c->trace.clear();c->emit_address=callback;c->active=true;c->cancelled=false;
}
void end(int64_t id){
    auto c=get<Context>(id);c10::cuda::CUDAGuard guard(c->device);
    std::exception_ptr failure;
    try{c->worker.wait();}catch(...){failure=std::current_exception();}
    auto status=cudaStreamSynchronize(stream());
    c->active=false;c->emit_address=0;
    ck(status);if(failure)std::rethrow_exception(failure);
    if(c->handoff&&c->handoff->error){auto error=c->handoff->error;c->handoff->error=nullptr;std::rethrow_exception(error);}
}
bool emit(int64_t id,int64_t token){
    auto c=get<Context>(id);TORCH_CHECK(c->active,"inactive token delivery");++c->emitted;
    return c->cancelled || (c->emit_address && fn<int(*)(int64_t)>(c->emit_address)(token)!=0);
}
T experts(int64_t id,int64_t layer,T x,T ids,T weights,int64_t shared){
    auto c=get<Context>(id);
    return c->handoff&&c->handoff->enabled?c->handoff->run(int(layer),x,ids,weights,shared):c->run(int(layer),x,ids,weights,shared);
}
std::vector<int64_t> fault(int64_t id){
    auto c=get<Context>(id);std::vector<int64_t> r{c->fault_layer};r.insert(r.end(),c->fault_ids.begin(),c->fault_ids.end());return r;
}
std::vector<int64_t> trace(int64_t id){return get<Context>(id)->trace;}
std::vector<int64_t> stats(int64_t id){
    auto c=get<Context>(id);
    int64_t scratch=c->staging.nbytes()+c->activated.nbytes()+c->gpu_output.nbytes()+c->projected.nbytes();
    if(c->handoff){
        scratch+=c->handoff->table.nbytes();
        for(auto& j:c->handoff->jobs)
            for(auto& tensor:{j.x,j.ids,j.weights,j.mid,j.projected,j.weighted,j.out,
                              j.gate,j.down,j.bases,j.order,j.cpu_rows,j.copy_sources})scratch+=tensor.nbytes();
    }
    return {int64_t(c->jobs),int64_t(c->cpu_count),int64_t(c->gpu_count),
        int64_t(c->upload_bytes),int64_t(c->cpu_ns),int64_t(c->wait_ns),int64_t(c->emitted),
        scratch};
}
void close(int64_t id){
    std::shared_ptr<Object> value;
    {std::lock_guard<std::mutex> lock(registry_mutex);auto i=registry.find(id);
        if(i==registry.end())return;value=i->second;
        auto c=std::dynamic_pointer_cast<Context>(value);TORCH_CHECK(!c||!c->active,"cannot close active decoder");
        registry.erase(i);}
}
T linear(T x,T weight,T scales,int64_t dequant,int64_t gemv,int64_t rows,int64_t cols){
    TORCH_CHECK(x.is_cuda()&&x.scalar_type()==at::kBFloat16&&x.dim()==2&&x.size(1)==cols
        &&weight.is_cuda()&&scales.is_cuda(),"invalid native FP8 linear");
    c10::cuda::CUDAGuard guard(x.device());auto st=stream();
    // Match HFWeights.linear's BF16 expansion and cuBLAS accumulation even
    // when the selected prefix contains just one row.
    auto dense=at::empty({rows,cols},x.options());
    using F=int(*)(const void*,const void*,void*,int,int,int,void*);
    call(fn<F>(dequant)(weight.data_ptr(),scales.data_ptr(),dense.data_ptr(),int(rows),int(cols),8,st));
    return at::linear(x,dense);
}
void latent_store(T bank,T value,int64_t position,int64_t function){
    TORCH_CHECK(bank.device().is_cpu()&&bank.is_pinned()&&bank.is_contiguous()
        &&bank.scalar_type()==at::kBFloat16&&bank.dim()==2&&value.is_cuda()
        &&value.scalar_type()==at::kBFloat16&&value.dim()==2&&value.is_contiguous()
        &&value.size(1)==bank.size(1)&&position>=0&&position+value.size(0)<=bank.size(0)
        &&function>0,"invalid RAM latent write");
    c10::cuda::CUDAGuard guard(value.device());
    using F=int(*)(void*,const void*,int,int,int,int,void*);
    call(fn<F>(function)(bank.data_ptr(),value.data_ptr(),int(position),int(value.size(0)),
        int(bank.size(1)),int(bank.size(0)),stream()));
}
T latent_gather(T bank,T rows,int64_t function){
    TORCH_CHECK(bank.device().is_cpu()&&bank.is_pinned()&&bank.is_contiguous()
        &&bank.scalar_type()==at::kBFloat16&&bank.dim()==2&&rows.is_cuda()
        &&rows.scalar_type()==at::kLong&&rows.dim()==1&&rows.is_contiguous()
        &&rows.numel()>0&&function>0,"invalid RAM latent gather");
    c10::cuda::CUDAGuard guard(rows.device());
    auto out=at::empty({rows.numel(),bank.size(1)},rows.options().dtype(at::kBFloat16));
    using F=int(*)(const void*,const void*,void*,int,int,int,void*);
    call(fn<F>(function)(bank.data_ptr(),rows.data_ptr(),out.data_ptr(),int(rows.numel()),
        int(bank.size(1)),int(bank.size(0)),stream()));
    return out;
}
TORCH_LIBRARY(mana_engine_decode,m){
    // Conservative aliasing: graph/state writes and external pointer tables
    // must never be reordered or eliminated by a compiled caller.
    #define OP(S,F) m.def(torch::schema(S,c10::AliasAnalysisKind::CONSERVATIVE),F)
    OP("graph_create(int raw, Tensor[] inputs, Tensor[] outputs) -> int",graph_create);
    OP("graph(int id, Tensor[] inputs) -> Tensor[]",graph);
    OP("create(int[] config, int[] functions, Tensor offsets, Tensor sizes, Tensor down) -> int",create);
    OP("publish(int id, Tensor cpu, Tensor gpu) -> ()",publish);
    OP("configure_handoff(int id, int[] functions) -> ()",configure_handoff);
    OP("set_handoff(int id, bool persistent) -> ()",set_handoff);
    OP("set_transfer_graph(int id, bool enabled) -> ()",set_transfer_graph);
    OP("set_copy_engine(int id, bool enabled) -> ()",set_copy_engine);
    OP("set_incremental_refresh(int id, bool enabled) -> ()",set_incremental_refresh);
    OP("configure_cpu(int id, int quota, int function) -> ()",configure_cpu);
    OP("f32_attention(Tensor q, Tensor k, Tensor v, int seen, int function) -> Tensor",f32_attention);
    OP("handoff_stats(int id) -> int[]",handoff_stats);
    OP("set_deferred(int id, bool enabled) -> ()",set_deferred);
    OP("token_begin(int id) -> ()",token_begin);
    OP("group_begin(int id, bool enabled) -> ()",group_begin);
    OP("token_complete(int id) -> bool",token_complete);
    OP("token_rollback(int id) -> ()",token_rollback);
    OP("set_registration(int id, int[] starts, int[] ends) -> ()",set_registration);
    OP("update_host(int id, Tensor slots, Tensor descriptors) -> ()",update_host);
    OP("update_gpu(int id, Tensor slots, Tensor descriptors) -> ()",update_gpu);
    OP("begin(int id, int callback) -> ()",begin);
    OP("end(int id) -> ()",end);
    OP("emit(int id, int token) -> bool",emit);
    OP("experts(int id, int layer, Tensor x, Tensor ids, Tensor weights, int shared) -> Tensor",experts);
    OP("fault(int id) -> int[]",fault);
    OP("trace(int id) -> int[]",trace);
    OP("stats(int id) -> int[]",stats);
    OP("close(int id) -> ()",close);
    OP("linear(Tensor x, Tensor weight, Tensor scales, int dequant, int gemv, int rows, int cols) -> Tensor",linear);
    OP("latent_store(Tensor bank, Tensor value, int position, int function) -> ()",latent_store);
    OP("latent_gather(Tensor bank, Tensor rows, int function) -> Tensor",latent_gather);
    #undef OP
}
} // namespace
