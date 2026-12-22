// GPT-OSS full single-token execution and greedy generation in native C++.
// Dense graph construction is a one-time setup operation. No Python calls are
// made by the layer loop, dynamic attention, expert service, or token sampling.
#include "gpt_decoder.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/ops/_scaled_dot_product_efficient_attention.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {
using Clock = std::chrono::steady_clock;
thread_local std::string last_error;
uint64_t elapsed(Clock::time_point start) {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());
}
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void cuda_check(cudaError_t result, const char* where) {
    if (result != cudaSuccess) throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(result));
}
template <class T> T function(uint64_t address) {
    check(address != 0, "null decoder function pointer");
    return reinterpret_cast<T>(static_cast<uintptr_t>(address));
}
void* pointer(uint64_t address) { return reinterpret_cast<void*>(static_cast<uintptr_t>(address)); }

struct Functions {
    int (*begin)(void*);
    int (*enqueue)(void*, int, const void*, const void*, void*, void*, void*, void*);
    int (*end)(void*, void*, GptNativeReport*);
    int (*routes)(void*, int64_t*);
    int (*abort)(void*, void*);
    const char* (*error)();
    int (*squared)(const void*, void*, int, void*);
    int (*norm)(const void*, const void*, const void*, void*, int, int, float, int, void*);
    int (*rope)(const void*, const void*, const void*, void*,
                int, int, int, int, int, int, int, int, int, int, int, void*);
    explicit Functions(const uint64_t* p) {
        check(p != nullptr, "null function table");
        begin=function<decltype(begin)>(p[0]); enqueue=function<decltype(enqueue)>(p[1]);
        end=function<decltype(end)>(p[2]); routes=function<decltype(routes)>(p[3]);
        abort=function<decltype(abort)>(p[4]); error=function<decltype(error)>(p[5]);
        squared=function<decltype(squared)>(p[6]); norm=function<decltype(norm)>(p[7]);
        rope=function<decltype(rope)>(p[8]);
    }
};

struct Segment {
    cudaGraphExec_t exec = nullptr;
    cudaGraph_t source = nullptr; // borrowed, retained by Python graph owner
    std::vector<at::Tensor> inputs, outputs;
    Segment() = default;
    Segment(const Segment&) = delete;
    Segment& operator=(const Segment&) = delete;
    Segment(Segment&& other) noexcept : exec(other.exec), source(other.source),
        inputs(std::move(other.inputs)), outputs(std::move(other.outputs)) { other.exec=nullptr; }
    ~Segment() { if(exec) cudaGraphExecDestroy(exec); }
    void instantiate(uint64_t graph) {
        source=reinterpret_cast<cudaGraph_t>(pointer(graph));
        if (graph) cuda_check(cudaGraphInstantiateWithFlags(&exec,
            reinterpret_cast<cudaGraph_t>(pointer(graph)), 0), "instantiate borrowed GPT dense graph");
    }
    void launch(const std::vector<at::Tensor>& values, cudaStream_t stream, bool capturing=false) {
        check(exec && values.size()==inputs.size(), "invalid decoder graph input count");
        for(size_t i=0;i<values.size();++i) {
            check(values[i].is_contiguous() && values[i].numel()==inputs[i].numel() &&
                  values[i].scalar_type()==inputs[i].scalar_type(), "decoder graph input layout changed");
            cuda_check(cudaMemcpyAsync(inputs[i].data_ptr(), values[i].data_ptr(),
                values[i].numel()*values[i].element_size(), cudaMemcpyDeviceToDevice, stream),
                "copy decoder graph input");
        }
        if(capturing) {
            // Executable graph launch is not the composition contract: append
            // the original dense graph as a child and advance this stream's
            // capture frontier. Its allocation owners outlive both graphs.
            cudaStreamCaptureStatus capture=cudaStreamCaptureStatusNone;
            cudaGraph_t graph=nullptr;const cudaGraphNode_t* dependencies=nullptr;
            size_t count=0;unsigned long long id=0;cudaGraphNode_t child=nullptr;
            cuda_check(cudaStreamGetCaptureInfo_v2(stream,&capture,&id,&graph,&dependencies,&count),
                       "get GPT parent graph frontier");
            check(capture==cudaStreamCaptureStatusActive,"GPT parent graph is not capturing");
            cuda_check(cudaGraphAddChildGraphNode(&child,graph,dependencies,count,source),
                       "append GPT dense child graph");
            cuda_check(cudaStreamUpdateCaptureDependencies(stream,&child,1,cudaStreamSetCaptureDependencies),
                       "advance GPT parent graph frontier");
        } else {
            cuda_check(cudaGraphLaunch(exec, stream), "launch GPT dense graph");
        }
    }
};
struct Layer {
    std::vector<at::Tensor> w;
    Segment pre, post;
    bool sliding = false;
};
struct Checkpoint { at::Tensor residual,normalized,indices,probabilities; };

// Optional research backend. It changes only attention reduction order, not
// model weights/quantization, the two BF16 attention boundaries, or CPU experts.
// All functions enqueue CUDA work only, and are legal inside stream capture.
struct GraphFunctions {
    int (*embed)(const void*,const void*,const void*,const int64_t*,void*,void*,void*,
                 int,int,int,int,int32_t*,void*)=nullptr;
    int (*write)(const void*,const void*,void*,const int64_t*,int,int,int,int32_t*,void*)=nullptr;
    int (*attention)(const void*,const void*,const void*,const int64_t*,void*,void*,void*,void*,
                     int,int,int,int,int,uint64_t,int32_t*,void*)=nullptr;
    uint64_t (*bytes)(int,int,int)=nullptr;
    void set(const uint64_t* p) {
        check(p!=nullptr,"null token graph helper table");
        embed=function<decltype(embed)>(p[0]);write=function<decltype(write)>(p[1]);
        attention=function<decltype(attention)>(p[2]);bytes=function<decltype(bytes)>(p[3]);
    }
};

struct Decoder {
    GptDecoderConfig c;
    void* expert;
    Functions f;
    at::TensorOptions bf;
    at::Tensor embedding, finalnorm, head, kv, cos, sin;
    at::Tensor activated, gpu_output, rank_output;
    std::vector<Layer> layers;
    std::vector<Checkpoint> checkpoints;
    std::vector<int64_t> route_trace,attempt_routes;
    int pending_layer=-1,pending_position=-1;
    int64_t pending_input=-1;
    std::atomic<bool> cancelled{false}, busy{false};
    bool expert_active = false;
    // Optional host-only acquire load from the existing expert service. Never
    // queries/synchronizes a CUDA event or waits for an unobserved route.
    int (*fault_poll)(void*,int32_t*,int32_t*) = nullptr;
    cudaStream_t last_stream = nullptr;
    int64_t* sampled_host = nullptr;
    bool token_graph_enabled=false,recording_token_graph=false;
    int token_graph_mode=0; // 0 original; 1 graph; 2 same candidate math, eager
    GraphFunctions gf;
    std::unique_ptr<at::cuda::CUDAGraph> token_graph;
    // A failed capture may still own an active/invalidated capture on both
    // streams. Keep its pool/tensors reachable until end+drain is confirmed.
    std::unique_ptr<at::cuda::CUDAGraph> failed_token_graph;
    cudaStream_t failed_capture_stream=nullptr;
    std::optional<c10::cuda::CUDAStream> failed_capture_guard;
    bool failed_capture_needs_finalization=false;
    std::string failed_capture_finalization_error;
    bool token_graph_poisoned=false;
    at::Tensor graph_state,graph_status,graph_x,graph_cos,graph_sin,graph_attention,graph_workspace,graph_logits,graph_selected;
    std::vector<Checkpoint> graph_checkpoints;
    int64_t* graph_state_host=nullptr;
    int32_t* graph_status_host=nullptr;
    bool graph_sample_valid=false;
    uint64_t graph_workspace_bytes=0,token_graph_captures=0,token_graph_replays=0,token_graph_capture_ns=0;
    uint64_t token_graph_warmups=0,token_graph_reserved_delta=0;

    at::Tensor wrap(uint64_t p, at::IntArrayRef shape, at::ScalarType type=at::kBFloat16) {
        check(p != 0, "null borrowed GPT tensor pointer");
        return at::from_blob(pointer(p), shape, bf.dtype(type));
    }
    Decoder(const GptDecoderConfig& config, void* expert_context, const uint64_t* functions,
            const uint64_t* dense, void* kvp, void* cp, void* sp,
            const int32_t* sliding, const uint64_t* graphs)
        : c(config), expert(expert_context), f(functions),
          bf(at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA,config.device)) {
        check(expert && dense && kvp && cp && sp && sliding, "null decoder configuration storage");
        check(c.layers>0 && c.layers<=1024 && c.experts>0 && c.experts<=65536 &&
              c.hidden>0 && c.intermediate>0 && c.topk>0 && c.topk<=c.experts &&
              c.heads>0 && c.kv_heads>0 && c.heads%c.kv_heads==0 &&
              c.head_dim>0 && c.head_dim%2==0 && c.vocab>0 && c.context>0 &&
              c.device>=0 && c.sliding_window>0 && std::isfinite(c.epsilon) && c.epsilon>0,
              "invalid decoder geometry");
        c10::cuda::CUDAGuard device(c.device);
        c10::InferenceMode inference(true);
        embedding=wrap(dense[0],{c.vocab,c.hidden}); finalnorm=wrap(dense[1],{c.hidden});
        head=wrap(dense[2],{c.vocab,c.hidden});
        kv=wrap(reinterpret_cast<uint64_t>(kvp),{c.layers,2,c.context,c.kv_heads,c.head_dim});
        cos=wrap(reinterpret_cast<uint64_t>(cp),{c.context,c.head_dim/2});
        sin=wrap(reinterpret_cast<uint64_t>(sp),{c.context,c.head_dim/2});
        layers.resize(c.layers);
        checkpoints.resize(c.layers);
        route_trace.resize(static_cast<size_t>(c.layers)*c.topk,-1);
        attempt_routes.resize(route_trace.size(),-1);
        for(int l=0;l<c.layers;++l) {
            auto& layer=layers[l]; const uint64_t* d=dense+3+l*13;
            check(sliding[l]==0 || sliding[l]==1,"invalid sliding layer flag");
            layer.sliding=sliding[l]!=0;
            layer.w={wrap(d[0],{c.hidden}),wrap(d[1],{c.hidden}),wrap(d[2],{c.heads}),
                wrap(d[3],{c.experts,c.hidden}),wrap(d[4],{c.experts}),
                wrap(d[5],{c.heads*c.head_dim,c.hidden}),wrap(d[6],{c.heads*c.head_dim}),
                wrap(d[7],{c.kv_heads*c.head_dim,c.hidden}),wrap(d[8],{c.kv_heads*c.head_dim}),
                wrap(d[9],{c.kv_heads*c.head_dim,c.hidden}),wrap(d[10],{c.kv_heads*c.head_dim}),
                wrap(d[11],{c.hidden,c.heads*c.head_dim}),wrap(d[12],{c.hidden})};
            if(graphs) {
                const uint64_t* g=graphs+l*14;
                if(g[0]) {
                    layer.pre.inputs={wrap(g[1],{1,c.hidden}),wrap(g[2],{1,c.head_dim/2}),wrap(g[3],{1,c.head_dim/2})};
                    layer.pre.outputs={wrap(g[4],{1,c.heads,c.head_dim}),wrap(g[5],{1,c.kv_heads,c.head_dim}),wrap(g[6],{1,c.kv_heads,c.head_dim})};
                    layer.pre.instantiate(g[0]);
                }
                if(g[7]) {
                    layer.post.inputs={wrap(g[8],{1,c.hidden}),wrap(g[9],{1,c.heads*c.head_dim})};
                    layer.post.outputs={wrap(g[10],{1,c.hidden}),wrap(g[11],{1,c.hidden}),
                        wrap(g[12],{1,c.topk},at::kLong),wrap(g[13],{1,c.topk})};
                    layer.post.instantiate(g[7]);
                }
            }
        }
        // One scratch set suffices: main-stream event joins order every layer's
        // consumption before the next layer can write these same buffers.
        activated=at::empty({c.topk,c.intermediate},bf);
        gpu_output=at::empty({c.topk,c.hidden},bf);
        rank_output=at::empty({c.topk,c.hidden},bf);
        cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&sampled_host),sizeof(int64_t),cudaHostAllocDefault),
                   "allocate native sampled-token buffer");
    }
    ~Decoder() {
        // Captured CPU host nodes borrow the expert context; destroy the whole
        // graph before its tensor state and before Python destroys that owner.
        failed_token_graph.reset();token_graph.reset();
        if(graph_status_host)cudaFreeHost(graph_status_host);
        if(graph_state_host)cudaFreeHost(graph_state_host);
        if(sampled_host) cudaFreeHost(sampled_host);
    }

    void configure_token_graph(const uint64_t* helpers,int mode) {
        check(!token_graph_poisoned,"failed token graph requires decoder destruction before reuse");
        check(!busy.load()&&!expert_active&&pending_layer<0,"token graph policy requires an idle decoder");
        c10::cuda::CUDAGuard device(c.device);
        c10::InferenceMode inference(true);
        drain();token_graph.reset();graph_checkpoints.clear();graph_logits=graph_selected=at::Tensor{};
        graph_sample_valid=false;
        token_graph_enabled=false;token_graph_mode=0;graph_workspace_bytes=0;
        graph_state=graph_status=graph_x=graph_cos=graph_sin=graph_attention=graph_workspace=at::Tensor{};
        if(!mode)return;
        for(const auto& layer:layers)check(layer.pre.exec&&layer.post.exec,
            "whole-token graph requires all pre/post dense child graphs");
        gf.set(helpers);
        const uint64_t bytes=gf.bytes(c.heads,c.head_dim,c.context);
        check(bytes>0&&bytes<=uint64_t(INT64_MAX),"invalid token graph attention workspace size");
        graph_state=at::empty({2},bf.dtype(at::kLong));
        graph_status=at::empty({1},bf.dtype(at::kInt));
        graph_x=at::empty({1,c.hidden},bf);
        graph_cos=at::empty({1,c.head_dim/2},bf);graph_sin=at::empty_like(graph_cos);
        graph_attention=at::empty({1,c.heads*c.head_dim},bf);
        graph_workspace=at::empty({static_cast<int64_t>(bytes)},bf.dtype(at::kByte));
        if(!graph_state_host)cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&graph_state_host),
            2*sizeof(int64_t),cudaHostAllocDefault),"allocate token graph control staging");
        if(!graph_status_host)cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&graph_status_host),
            sizeof(int32_t),cudaHostAllocDefault),"allocate token graph status staging");
        graph_workspace_bytes=bytes;token_graph_enabled=true;token_graph_mode=mode;
    }
    void stage_graph_state(int64_t input,int position,cudaStream_t stream) {
        graph_state_host[0]=input;graph_state_host[1]=position;
        cuda_check(cudaMemcpyAsync(graph_state.data_ptr(),graph_state_host,2*sizeof(int64_t),
            cudaMemcpyHostToDevice,stream),"stage token graph input and position");
    }

    void drain_failed_capture() {
        if(!failed_token_graph)return;
        check(failed_capture_finalization_error.empty(),failed_capture_finalization_error.c_str());
        check(failed_capture_guard.has_value(),"failed capture lost its original CUDAStream identity");
        // CUDAGraph::capture_end compares the full pooled CUDAStream identity.
        // Rewrapping the same raw handle as an external stream is not equal.
        c10::cuda::CUDAStreamGuard guard(*failed_capture_guard);
        cudaStreamCaptureStatus status=cudaStreamCaptureStatusNone;
        cuda_check(cudaStreamIsCapturing(failed_capture_stream,&status),"inspect failed token graph capture");
        std::string end_error;
        if(status!=cudaStreamCaptureStatusNone) {
            try {failed_token_graph->capture_end();}
            catch(const std::exception& error) {end_error=error.what();}
            catch(...) {end_error="unknown CUDAGraph::capture_end failure";}
        }
        const std::string end_where=end_error.empty()?"confirm token graph capture ended"
            :"failed token graph capture_end: "+end_error;
        cuda_check(cudaStreamIsCapturing(failed_capture_stream,&status),end_where.c_str());
        check(status==cudaStreamCaptureStatusNone,
              end_error.empty()?"token graph capture remains active":end_where.c_str());
        if(failed_capture_needs_finalization) {
            try {(void)failed_token_graph->pool();}
            catch(...) {
                // In Torch2.8 a failed raw EndCapture can skip allocator/RNG
                // finalization. pool() is public and requires capture_ended_,
                // which is set only after both complete. Never repair those
                // internal states by blindly ending a raw CUDA graph ourselves.
                failed_capture_finalization_error="Torch token graph finalization is incomplete; restart worker";
                if(!end_error.empty())failed_capture_finalization_error+="; capture_end: "+end_error;
                throw std::runtime_error(failed_capture_finalization_error);
            }
        }
        // Native abort also checks the private branch's capture status and
        // drains both streams, including any unfinished enqueue fork.
        native_check(f.abort(expert,failed_capture_stream),"drain failed token graph capture");
        expert_active=false;
        failed_token_graph.reset();failed_capture_stream=nullptr;
        failed_capture_guard.reset();failed_capture_needs_finalization=false;
        graph_logits=graph_selected=at::Tensor{};graph_checkpoints.clear();
        for(auto& state:checkpoints)state=Checkpoint{};
        // Poison deliberately survives successful cleanup: the failed forward
        // must not be retried in this partially initialized decoder instance.
    }

    void native_check(int code, const char* where) {
        if(code) throw std::runtime_error(std::string(where)+": "+(f.error()?f.error():"unknown native expert error"));
    }
    void kernel_check(int code, const char* where) {
        if(code) throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(static_cast<cudaError_t>(code)));
    }
    at::Tensor norm(const at::Tensor& x, const at::Tensor& weight, cudaStream_t stream) {
        auto squared=at::empty(x.sizes(),bf.dtype(at::kFloat));
        kernel_check(f.squared(x.data_ptr(),squared.data_ptr(),static_cast<int>(x.numel()),stream),"GPT RMS square");
        auto means=squared.mean(at::IntArrayRef{-1},true);
        auto result=at::empty_like(x);
        kernel_check(f.norm(x.data_ptr(),weight.data_ptr(),means.data_ptr(),result.data_ptr(),
            static_cast<int>(x.numel()),static_cast<int>(x.size(-1)),c.epsilon,0,stream),"GPT RMS apply");
        return result;
    }
    at::Tensor rope(const at::Tensor& x,const at::Tensor& co,const at::Tensor& si,cudaStream_t stream) {
        auto result=at::empty(x.sizes(),bf);
        kernel_check(f.rope(x.data_ptr(),co.data_ptr(),si.data_ptr(),result.data_ptr(),
            static_cast<int>(x.numel()),static_cast<int>(x.size(1)),c.head_dim,c.head_dim,c.head_dim/2,
            static_cast<int>(x.stride(0)),static_cast<int>(x.stride(1)),static_cast<int>(x.stride(2)),0,0,0,stream),
            "GPT rotary");
        return result;
    }
    at::Tensor attention(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,const at::Tensor& sinks) {
        int groups=c.heads/c.kv_heads;
        auto query=q.reshape({1,c.kv_heads,groups,c.head_dim}).permute({1,2,0,3});
        auto key=k.permute({1,0,2}).unsqueeze(1).expand({-1,groups,-1,-1});
        auto value=v.permute({1,0,2}).unsqueeze(1).expand({-1,groups,-1,-1});
        auto output=at::_scaled_dot_product_efficient_attention(query,key,value,std::nullopt,true,0.,false,
                                                               1.0/std::sqrt(double(c.head_dim)));
        auto retain=at::sigmoid(std::get<1>(output).slice(-1,0,1)-sinks.reshape({c.kv_heads,groups,1}).to(at::kFloat));
        auto result=(std::get<0>(output).to(at::kFloat)*retain.unsqueeze(-1)).to(at::kBFloat16);
        return result.permute({2,0,1,3}).reshape({1,c.heads*c.head_dim});
    }
    bool known_expert_fault() {
        if(!fault_poll)return false;
        int32_t layer=-1,expert_id=-1;
        const int status=fault_poll(expert,&layer,&expert_id);
        check(status>=GPT_NATIVE_OK && status<=GPT_NATIVE_CANCELLED,
              "native expert fault poll returned an invalid status");
        return status!=GPT_NATIVE_OK;
    }
    template<bool Poll>
    at::Tensor compute(int64_t input,int position,cudaStream_t stream,int start_layer=0,bool resume=false) {
        at::Tensor x;
        at::Tensor co,si;
        if(token_graph_enabled) {
            // Both ordinary warmup and SSD continuation use these exact
            // dynamic-position kernels. A graph capture never bakes a token,
            // position, KV prefix length, or sliding-window start into a node.
            kernel_check(gf.embed(embedding.data_ptr(),cos.data_ptr(),sin.data_ptr(),
                graph_state.data_ptr<int64_t>(),graph_x.data_ptr(),graph_cos.data_ptr(),graph_sin.data_ptr(),
                c.vocab,c.hidden,c.head_dim,c.context,graph_status.data_ptr<int32_t>(),stream),
                "token graph embedding/phase");
            if(!resume)x=graph_x;
            co=graph_cos;si=graph_sin;
        } else {
            if(!resume)x=embedding.narrow(0,input,1).clone();
            co=cos.narrow(0,position,1);si=sin.narrow(0,position,1);
        }
        // Position is never baked into a graph: copy the current phase row
        // into each graph's fixed input buffers before every native replay.
        for(int l=start_layer;l<c.layers;++l) {
            // The CPU service may discover SSD absence after earlier work has
            // already been submitted. Stop queuing the remaining layer suffix
            // once that fault is published, without a per-layer GPU fence.
            // The faulting layer was checkpointed before its enqueue; end()
            // below still drains every already submitted callback/kernel.
            if constexpr(Poll)if(known_expert_fault())return at::Tensor{};
            auto& layer=layers[l]; auto& w=layer.w;
            at::Tensor normalized,indices,probabilities;
            if(resume && l==start_layer) {
                const auto& checkpoint=checkpoints[l];
                x=checkpoint.residual;normalized=checkpoint.normalized;
                indices=checkpoint.indices;probabilities=checkpoint.probabilities;
                check(x.defined()&&normalized.defined()&&indices.defined()&&probabilities.defined(),
                      "missing native SSD continuation state");
            } else {
            at::Tensor q,k,v;
            if(layer.pre.exec) {
                layer.pre.launch({x,co,si},stream,recording_token_graph);
                q=layer.pre.outputs[0];k=layer.pre.outputs[1];v=layer.pre.outputs[2];
            } else {
                auto normalized=norm(x,w[0],stream);
                q=rope(at::linear(normalized,w[5],w[6]).reshape({1,c.heads,c.head_dim}),co,si,stream);
                k=rope(at::linear(normalized,w[7],w[8]).reshape({1,c.kv_heads,c.head_dim}),co,si,stream);
                v=at::linear(normalized,w[9],w[10]).reshape({1,c.kv_heads,c.head_dim});
            }
            at::Tensor a;
            if(token_graph_enabled) {
                auto layer_kv=kv.select(0,l);
                kernel_check(gf.write(k.data_ptr(),v.data_ptr(),layer_kv.data_ptr(),
                    graph_state.data_ptr<int64_t>(),c.kv_heads,c.head_dim,c.context,
                    graph_status.data_ptr<int32_t>(),stream),"token graph KV append");
                kernel_check(gf.attention(q.data_ptr(),layer_kv.data_ptr(),w[2].data_ptr(),
                    graph_state.data_ptr<int64_t>(),static_cast<float*>(graph_workspace.data_ptr()),
                    graph_attention.data_ptr(),nullptr,nullptr,c.heads,c.kv_heads,c.head_dim,c.context,
                    layer.sliding?c.sliding_window:0,graph_workspace_bytes,
                    graph_status.data_ptr<int32_t>(),stream),"token graph dynamic attention");
                a=graph_attention;
            } else {
                auto keys=kv.select(0,l).select(0,0),values=kv.select(0,l).select(0,1);
                keys.narrow(0,position,1).copy_(k);values.narrow(0,position,1).copy_(v);
                int begin=layer.sliding?std::max(0,position-c.sliding_window+1):0;
                a=attention(q,keys.narrow(0,begin,position+1-begin),values.narrow(0,begin,position+1-begin),w[2]);
            }
            if(layer.post.exec) {
                layer.post.launch({x,a},stream,recording_token_graph);
                x=layer.post.outputs[0];normalized=layer.post.outputs[1];
                indices=layer.post.outputs[2];probabilities=layer.post.outputs[3];
            } else {
                x=x+at::linear(a,w[11],w[12]);normalized=norm(x,w[1],stream);
                auto top=at::topk(at::linear(normalized,w[3],w[4]),c.topk,-1,true,true);
                indices=std::get<1>(top);probabilities=at::softmax(std::get<0>(top),-1);
            }
            checkpoints[l]={x,normalized,indices,probabilities};
            }
            // Dense dispatch itself is asynchronous: an earlier CPU callback
            // can publish a fault while those launches are being enqueued.
            // Recheck before submitting another expert job, still without any
            // device-to-host wait or modification to the original checkpoint.
            if constexpr(Poll)if(known_expert_fault())return at::Tensor{};
            native_check(f.enqueue(expert,l,normalized.data_ptr(),indices.data_ptr(),activated.data_ptr(),
                gpu_output.data_ptr(),rank_output.data_ptr(),stream),"native expert enqueue");
            x=x+at::bmm(probabilities.unsqueeze(1),rank_output.unsqueeze(0)).squeeze(1);
        }
        // A final-layer fault can become visible after its loop pre-check.
        // Avoid the useless norm/head while preserving the same end() drain.
        if constexpr(Poll)if(known_expert_fault())return at::Tensor{};
        return at::linear(norm(x,finalnorm,stream),head);
    }

    void capture_token_graph() {
        check(token_graph_enabled&&!token_graph&&!expert_active&&pending_layer<0,
              "invalid whole-token capture state");
        const auto started=Clock::now();
        // Warmup has already completed the same arithmetic and drained every
        // callback. Capture uses an independent nondefault stream and its own
        // Torch pool; it records the CPU nodes without submitting CPU work.
        auto capture_stream=c10::cuda::getStreamFromPool(false,c.device);
        c10::cuda::CUDAStreamGuard stream_guard(capture_stream);
        auto candidate=std::make_unique<at::cuda::CUDAGraph>();
        const auto stream=capture_stream.stream();
        bool capture_attempted=false;
        try {
        // cuBLAS handles/workspace are stream-local. Warm the ATen operations
        // on this capture stream too, without another model/KV evaluation.
        // This stream can already reference decoder/borrowed tensors before
        // capture_begin. Any warmup error therefore uses the same retained
        // owner and two-stream drain path as a later capture error.
        {
            auto head_warm=at::linear(norm(graph_x,finalnorm,stream),head);
            auto sample_warm=at::argmax(head_warm);
            auto merge_warm=at::bmm(layers.back().post.outputs[3].unsqueeze(1),rank_output.unsqueeze(0));
            cuda_check(cudaStreamSynchronize(stream),"warm whole-token capture stream");
        }
        const auto reserved_before=c10::cuda::CUDACachingAllocator::getDeviceStats(c.device).reserved_bytes[0].current;
        native_check(f.begin(expert),"begin whole-token graph recording");expert_active=true;
            capture_attempted=true;
            candidate->capture_begin({0,0},cudaStreamCaptureModeThreadLocal);recording_token_graph=true;
            graph_logits=compute<false>(0,0,stream);
            graph_selected=at::argmax(graph_logits);
            cuda_check(cudaMemcpyAsync(sampled_host,graph_selected.data_ptr(),sizeof(int64_t),
                cudaMemcpyDeviceToHost,stream),"capture whole-token sampled output");
            cuda_check(cudaMemcpyAsync(graph_status_host,graph_status.data_ptr(),sizeof(int32_t),
                cudaMemcpyDeviceToHost,stream),"capture whole-token device status");
            candidate->capture_end();recording_token_graph=false;
            // No captured node has executed. Abort only ends the empty CPU
            // service epoch after capture ends; the graph's host nodes remain
            // valid and the next real begin clears this cancellation state.
            native_check(f.abort(expert,stream),"end whole-token graph recording");expert_active=false;
            graph_checkpoints=checkpoints;
            const auto reserved_after=c10::cuda::CUDACachingAllocator::getDeviceStats(c.device).reserved_bytes[0].current;
            const auto reserved_delta=static_cast<uint64_t>(std::max<int64_t>(0,reserved_after-reserved_before));
            // Publish the executable only after all potentially throwing setup.
            token_graph=std::move(candidate);
            ++token_graph_captures;token_graph_capture_ns+=elapsed(started);
            token_graph_reserved_delta=reserved_delta;
        } catch(...) {
            recording_token_graph=false;
            token_graph_poisoned=true;failed_capture_stream=stream;
            failed_capture_guard=capture_stream;
            failed_capture_needs_finalization=capture_attempted;
            failed_token_graph=std::move(candidate);
            // Preserve the original exception. Failed cleanup leaves the graph
            // pool, tensors, service and stream reachable for destroy retry.
            try {drain_failed_capture();} catch(...) {}
            throw;
        }
    }
    // Every return has joined all native work. A fault does not commit logits,
    // routes or position, and leaves the failing KV row safe to overwrite.
    bool forward(int64_t input,int position,at::Tensor& logits,int64_t* routes,
                 cudaStream_t stream,GptDecoderReport& report,bool resume=false) {
        check(input>=0 && input<c.vocab && position>=0 && position<c.context,"invalid native GPT token or position");
        check(resume ? pending_layer>=0 : pending_layer<0,
              "native SSD continuation must be resumed or explicitly discarded");
        const int start_layer=resume?pending_layer:0;
        graph_sample_valid=false;
        if(!resume)std::fill(route_trace.begin(),route_trace.end(),-1);
        if(token_graph_enabled)stage_graph_state(input,position,stream);
        native_check(f.begin(expert),"native expert begin");expert_active=true;
        try {
            // Compile the original resident loop with no layer poll branches.
            // Only SSD-capable epochs opt into the acquire-load variant.
            at::Tensor result;
            const bool replay=token_graph_enabled&&token_graph&&!resume;
            if(replay) {
                // This is the entire GPU submission for all transformer
                // layers, dynamic attention, CPU expert nodes, merge and head.
                checkpoints=graph_checkpoints;
                token_graph->replay();++token_graph_replays;result=graph_logits;
            } else {
                result=fault_poll?compute<true>(input,position,stream,start_layer,resume)
                                 :compute<false>(input,position,stream,start_layer,resume);
                if(token_graph_enabled)cuda_check(cudaMemcpyAsync(graph_status_host,graph_status.data_ptr(),
                    sizeof(int32_t),cudaMemcpyDeviceToHost,stream),"read token graph device status");
            }
            GptNativeReport r{};
            native_check(f.end(expert,stream,&r),"native expert completion");expert_active=false;
            if(token_graph_enabled)check(*graph_status_host==0,"token graph reported invalid device token/position");
            report.jobs+=r.jobs;report.cpu_experts+=r.cpu_experts;report.gpu_experts+=r.gpu_experts;report.cpu_ns+=r.cpu_ns;
            native_check(f.routes(expert,attempt_routes.data()),"copy native expert route trace");
            if(r.status) {
                report.status=r.status;report.fault_layer=r.fault_layer;report.fault_expert=r.fault_expert;
                if(r.status==GPT_NATIVE_NEED_HOST) {
                    check(r.fault_layer>=start_layer && r.fault_layer<c.layers,
                          "invalid native continuation fault layer");
                    std::copy(attempt_routes.begin()+static_cast<size_t>(start_layer)*c.topk,
                        attempt_routes.begin()+static_cast<size_t>(r.fault_layer+1)*c.topk,
                        route_trace.begin()+static_cast<size_t>(start_layer)*c.topk);
                    pending_layer=r.fault_layer;pending_position=position;pending_input=input;
                }
                report.fault_input=static_cast<int32_t>(input);return false;
            }
            check(result.defined(),"native expert fault poll stopped without a completion fault");
            std::copy(attempt_routes.begin()+static_cast<size_t>(start_layer)*c.topk,
                attempt_routes.end(),route_trace.begin()+static_cast<size_t>(start_layer)*c.topk);
            std::copy(route_trace.begin(),route_trace.end(),routes);
            pending_layer=pending_position=-1;pending_input=-1;
            // The first successful token warms all real kernels; capture only
            // records the next execution and never commits extra KV/logits.
            if(token_graph_mode==1&&!token_graph) {++token_graph_warmups;capture_token_graph();}
            graph_sample_valid=replay;
            for(auto& state:checkpoints)state=Checkpoint{};
            logits=result;report.completed++;report.position=position+1;return true;
        } catch(...) {
            if(!token_graph_poisoned && expert_active && f.abort(expert,stream)==0) expert_active=false;
            throw;
        }
    }
    int64_t sample(const at::Tensor& logits,cudaStream_t stream) {
        if(graph_sample_valid&&logits.data_ptr()==graph_logits.data_ptr())return *sampled_host;
        auto selected=at::argmax(logits);
        cuda_check(cudaMemcpyAsync(sampled_host,selected.data_ptr(),sizeof(int64_t),cudaMemcpyDeviceToHost,stream),
                   "read native sampled token");
        cuda_check(cudaStreamSynchronize(stream),"complete native sampled token");
        return *sampled_host;
    }
    void drain() {
        c10::cuda::CUDAGuard device(c.device);
        drain_failed_capture();
        if(expert_active) {
            native_check(f.abort(expert,last_stream),"drain native decoder expert context");
            expert_active=false;
        }
        cuda_check(cudaStreamSynchronize(last_stream),"drain native decoder stream");
    }
};

struct CallGuard {
    Decoder& d;
    c10::cuda::CUDAGuard device;
    c10::cuda::CUDAStreamGuard stream;
    c10::InferenceMode inference;
    CallGuard(Decoder& value,void* raw) : d(value),device(d.c.device),
        stream(c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(raw),d.c.device)),inference(true) {
        bool expected=false;
        check(!d.token_graph_poisoned,"failed token graph requires decoder destruction before reuse");
        check(d.busy.compare_exchange_strong(expected,true),"GPT decoder call already in progress");
        // A sample is reusable only after a successful graph forward inside
        // this same C ABI call. Never infer validity across session resets,
        // prefix reuse, pointer-address recycling, or external sample calls.
        d.graph_sample_valid=false;
        d.cancelled.store(false);d.last_stream=static_cast<cudaStream_t>(raw);
    }
    ~CallGuard() { d.busy.store(false); }
};
Decoder& decoder(void* p) { check(p!=nullptr,"null GPT decoder context");return *static_cast<Decoder*>(p); }
void initialize(GptDecoderReport* r,int position) {
    check(r!=nullptr,"null decoder report");std::memset(r,0,sizeof(*r));
    r->fault_layer=r->fault_expert=r->fault_input=-1;r->position=position;
}
void copy_logits(const at::Tensor& logits,void* destination,cudaStream_t stream) {
    check(destination!=nullptr,"null decoder logits output");
    if(logits.data_ptr()!=destination) cuda_check(cudaMemcpyAsync(destination,logits.data_ptr(),
        logits.numel()*logits.element_size(),cudaMemcpyDeviceToDevice,stream),"copy committed native logits");
}
}

API int gpt_decoder_abi() { return 1; }
API const char* gpt_decoder_last_error() { return last_error.c_str(); }
API void* gpt_decoder_create(const GptDecoderConfig* config,void* expert,const uint64_t* functions,
        const uint64_t* dense,void* kv,void* cos,void* sin,const int32_t* sliding,const uint64_t* graphs) {
    try { check(config!=nullptr,"null decoder config");last_error.clear();
        return new Decoder(*config,expert,functions,dense,kv,cos,sin,sliding,graphs);
    } catch(const std::exception& e) {last_error=e.what();return nullptr;}
      catch(...) {last_error="unknown native decoder create failure";return nullptr;}
}
API int gpt_decoder_set_fault_poll(void* context,uint64_t function_address) {
    try {auto& d=decoder(context);
        check(!d.token_graph_poisoned,"failed token graph requires decoder destruction before reuse");
        check(!d.busy.load()&&!d.expert_active,"cannot change an active native fault poll");
        d.fault_poll=function_address?function<decltype(d.fault_poll)>(function_address):nullptr;
        last_error.clear();return 0;
    } catch(const std::exception& e) {last_error=e.what();return -1;}
      catch(...) {last_error="unknown native fault-poll configuration failure";return -1;}
}
API int gpt_decoder_set_token_graph(void* context,const uint64_t* helper_functions,int32_t enabled) {
    try {auto& d=decoder(context);check(enabled>=0&&enabled<=2,"invalid token graph mode");
        d.configure_token_graph(helper_functions,enabled);last_error.clear();return 0;
    } catch(const std::exception& e) {last_error=e.what();return -1;}
      catch(...) {last_error="unknown token graph configuration failure";return -1;}
}
API int gpt_decoder_token_graph_stats(void* context,uint64_t* values) {
    try {auto& d=decoder(context);check(values&&!d.busy.load(),"token graph stats require idle decoder");
        values[0]=d.token_graph_mode;values[1]=d.token_graph&&!d.token_graph_poisoned?1:0;
        values[2]=d.token_graph_captures;values[3]=d.token_graph_replays;
        values[4]=d.token_graph_capture_ns;values[5]=d.graph_workspace_bytes;
        values[6]=d.token_graph_warmups;values[7]=d.token_graph_reserved_delta;
        values[8]=0;
        for(const auto* tensor:{&d.graph_state,&d.graph_status,&d.graph_x,&d.graph_cos,&d.graph_sin,
                               &d.graph_attention,&d.graph_workspace,&d.graph_logits,&d.graph_selected})
            if(tensor->defined())values[8]+=tensor->numel()*tensor->element_size();
        last_error.clear();return 0;
    } catch(const std::exception& e) {last_error=e.what();return -1;}
      catch(...) {last_error="unknown token graph stats failure";return -1;}
}
API int gpt_decoder_forward(void* context,int64_t input,int32_t position,void* logits_out,
        int64_t* routes,void* stream,GptDecoderReport* report) {
    const auto started=Clock::now();
    try {
        initialize(report,position);auto& d=decoder(context);check(routes&&logits_out,"null native forward outputs");
        CallGuard guard(d,stream);at::Tensor logits;
        if(d.forward(input,position,logits,routes,static_cast<cudaStream_t>(stream),*report)) {
            copy_logits(logits,logits_out,static_cast<cudaStream_t>(stream));
            cuda_check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)),"publish native forward logits");
        }
        report->elapsed_ns=elapsed(started);last_error.clear();return 0;
    } catch(const std::exception& e) {if(report)report->elapsed_ns=elapsed(started);last_error=e.what();return -1;}
      catch(...) {last_error="unknown native forward failure";return -1;}
}
API int gpt_decoder_generate(void* context,const void* initial_logits,int32_t position,int32_t max_tokens,
        const int64_t* eos,int32_t eos_count,void* final_logits,int64_t* output_ids,uint64_t* times,
        int64_t* routes,void* stream,GptDecoderEmit emit,void* user,GptDecoderReport* report) {
    const auto started=Clock::now();
    try {
        initialize(report,position);auto& d=decoder(context);
        check(d.pending_layer<0,"resume or discard pending native SSD continuation before generation");
        check(initial_logits && final_logits && max_tokens>=0 && position>=0 && position<=d.c.context &&
              eos_count>=0 && (eos_count==0 || eos),"invalid native generation request");
        check(max_tokens==0 || (output_ids&&times&&routes),"null native generation outputs");
        for(int i=0;i<eos_count;++i)check(eos[i]>=0&&eos[i]<d.c.vocab,"invalid native generation EOS");
        CallGuard guard(d,stream);auto st=static_cast<cudaStream_t>(stream);
        auto logits=d.wrap(reinterpret_cast<uint64_t>(initial_logits),{1,d.c.vocab});
        for(int i=0;i<max_tokens;++i) {
            // Once a forward has committed, publish its corresponding next
            // token before honoring cancellation. This keeps the final emitted
            // token unconsumed, matching the session's continuation contract.
            if(i==0 && d.cancelled.load()) {report->status=GPT_NATIVE_CANCELLED;break;}
            const auto sample_started=Clock::now();int64_t token=d.sample(logits,st);
            report->sampling_ns+=elapsed(sample_started);
            output_ids[i]=token;times[i]=elapsed(started);report->emitted++;
            if(emit && emit(token,i,times[i],user))d.cancelled.store(true);
            if(d.cancelled.load()) {report->status=GPT_NATIVE_CANCELLED;break;}
            if(i+1==max_tokens || (eos_count && std::find(eos,eos+eos_count,token)!=eos+eos_count))break;
            if(report->position==d.c.context) {report->status=5;break;}
            if(!d.forward(token,report->position,logits,
                routes+static_cast<size_t>(report->completed)*d.c.layers*d.c.topk,st,*report))break;
        }
        copy_logits(logits,final_logits,st);
        cuda_check(cudaStreamSynchronize(st),"publish native generation logits");
        report->elapsed_ns=elapsed(started);last_error.clear();return 0;
    } catch(const std::exception& e) {if(report)report->elapsed_ns=elapsed(started);last_error=e.what();return -1;}
      catch(...) {last_error="unknown native generation failure";return -1;}
}
API int gpt_decoder_get_fault_routes(void* context,int64_t* routes,int32_t* layer) {
    try {auto& d=decoder(context);check(routes&&layer&&!d.busy.load()&&d.pending_layer>=0,
             "native decoder has no idle SSD continuation");
        std::copy(d.route_trace.begin(),d.route_trace.end(),routes);*layer=d.pending_layer;
        last_error.clear();return 0;
    } catch(const std::exception& e) {last_error=e.what();return -1;}
      catch(...) {last_error="unknown native fault-route failure";return -1;}
}
API int gpt_decoder_resume(void* context,void* logits_out,int64_t* routes,void* stream,GptDecoderReport* report) {
    const auto started=Clock::now();
    try {auto& d=decoder(context);initialize(report,d.pending_position);
        check(d.pending_layer>=0&&logits_out&&routes,"native decoder has no SSD continuation to resume");
        CallGuard guard(d,stream);at::Tensor logits;
        if(d.forward(d.pending_input,d.pending_position,logits,routes,static_cast<cudaStream_t>(stream),*report,true)) {
            copy_logits(logits,logits_out,static_cast<cudaStream_t>(stream));
            cuda_check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)),"publish resumed native logits");
        }
        report->elapsed_ns=elapsed(started);last_error.clear();return 0;
    } catch(const std::exception& e) {if(report)report->elapsed_ns=elapsed(started);last_error=e.what();return -1;}
      catch(...) {last_error="unknown native resume failure";return -1;}
}
API int gpt_decoder_discard_fault(void* context) {
    try {auto& d=decoder(context);check(!d.token_graph_poisoned,"failed token graph requires decoder destruction before reuse");
        check(!d.busy.load()&&!d.expert_active,"cannot discard active native continuation");
        d.pending_layer=d.pending_position=-1;d.pending_input=-1;
        for(auto& state:d.checkpoints)state=Checkpoint{};
        last_error.clear();return 0;
    } catch(const std::exception& e) {last_error=e.what();return -1;}
      catch(...) {last_error="unknown native discard failure";return -1;}
}
API int gpt_decoder_sample(void* context,const void* logits,int64_t* token,void* stream) {
    try {auto& d=decoder(context);check(logits&&token,"null native sampling buffers");
        CallGuard guard(d,stream);*token=d.sample(d.wrap(reinterpret_cast<uint64_t>(logits),{1,d.c.vocab}),static_cast<cudaStream_t>(stream));
        last_error.clear();return 0;
    } catch(const std::exception& e) {last_error=e.what();return -1;}
      catch(...) {last_error="unknown native sampling failure";return -1;}
}
API int gpt_decoder_cancel(void* context) {
    if(!context)return -1;static_cast<Decoder*>(context)->cancelled.store(true);return 0;
}
API int gpt_decoder_destroy(void* context) {
    try {if(!context)return 0;auto& d=decoder(context);check(!d.busy.load(),"cannot destroy active native decoder");
        d.drain();delete &d;last_error.clear();return 0;
    } catch(const std::exception& e) {last_error=e.what();return -1;}
      catch(...) {last_error="unknown native decoder destroy failure";return -1;}
}
