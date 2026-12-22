#include "pager.h"
#include "device_route.h"
#include "hybrid.h"
#include "ggml-cuda/common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "nlohmann/json.hpp"
#include <cuda_runtime.h>
#include <fstream>
#include <filesystem>
#include <vector>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <cmath>
#include <cstdlib>
extern "C" void mana_engine41_hybrid_end(const ggml_tensor*,ggml_tensor*,void*);
using json=nlohmann::ordered_json;
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static void require(bool x,const char*m){if(!x)throw std::runtime_error(m);}
int main(int argc,char**argv){try{
    require(argc>=2&&argc<=4,"expected fixture directory [tokens [cpu quota]]");
    int tokens=argc>2?std::atoi(argv[2]):1,quota=argc>3?std::atoi(argv[3]):0;
    require(tokens>=1&&tokens<=6&&quota>=0&&quota<=6,"invalid fixture shape");std::filesystem::path dir=std::filesystem::absolute(argv[1]);std::filesystem::create_directories(dir);
#ifdef _WIN32
    _putenv_s("MANA_ENGINE41_GRAPH_ROUTE","1");_putenv_s("MANA_ENGINE41_DEVICE_ROUTE","1");_putenv_s("MANA_ENGINE41_BATCH_HYBRID","1");
#else
    setenv("MANA_ENGINE41_GRAPH_ROUTE","1",1);setenv("MANA_ENGINE41_DEVICE_ROUTE","1",1);setenv("MANA_ENGINE41_BATCH_HYBRID","1",1);
#endif
    constexpr int layers=2,experts=24,hidden=64;const int count=tokens*6,slots=tokens==1?9:47;
    constexpr size_t stride=16384,full=layers*experts*3*stride,small=6*stride;
    auto weights_path=dir/"weights.bin",manifest_path=dir/"weights.json";
    std::vector<unsigned char> original(full,0);
    for(int l=0;l<layers;++l)for(int p=0;p<3;++p)for(int e=0;e<experts;++e)for(int r=0;r<hidden;++r){
        float value=p==0?.125f+e*.00390625f:p==1?.25f:.5f;
        std::memcpy(original.data()+(size_t(l*3+p)*experts+e)*stride+(r*hidden+r)*4,&value,4);
    }
    std::ofstream f(weights_path,std::ios::binary);f.write((char*)original.data(),original.size());f.close();
    json manifest={{"schema",1},{"architecture","deepseek41"},{"tensors",json::array()}};
    auto*ctx=ggml_init({2*1024*1024,nullptr,true});require(ctx,"metadata context");
    std::vector<std::vector<ggml_tensor*>> weights(layers);
    const char*roles[]={"gate","up","down"};
    for(int l=0;l<layers;++l)for(int p=0;p<3;++p){
        auto*t=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,64,64,experts);
        std::string name="blk."+std::to_string(l)+".ffn_"+roles[p]+"_exps.weight";ggml_set_name(t,name.c_str());weights[l].push_back(t);
        manifest["tensors"].push_back({{"name",name},{"file",weights_path.string()},{"offset",size_t(l*3+p)*experts*stride},
            {"bytes",experts*stride},{"shape",{experts,64,64}},{"qtype",0}});
    }
    std::ofstream mf(manifest_path);mf<<manifest;mf.close();
    const char*mode=std::getenv("MANA_ENGINE41_TEST_RESIDENCY");
    bool resident=mode!=nullptr,recover_mapped=mode&&std::strcmp(mode,"transition")==0;
    mana_engine41::configure(manifest_path.string(),resident?full:small,0,4,true);
    void*unmapped=nullptr;mana_engine41::cpu_acquire(weights[0][0],0,&unmapped);mana_engine41::cpu_release(unmapped);
    auto unpinned_stats=json::parse(mana_engine41::statistics());
    if(!resident){
    mana_engine41::enable_pinned_ram(full);void*promoted=nullptr;mana_engine41::cpu_acquire(weights[0][0],0,&promoted);mana_engine41::cpu_release(promoted);
    auto promoted_stats=json::parse(mana_engine41::statistics());
    require(promoted_stats["pin_promotions"].get<size_t>()>0,"pageable hit was not promoted at safe host boundary");
    require(promoted_stats["expert_ram"]["direct_read_bytes"]==unpinned_stats["expert_ram"]["direct_read_bytes"],"promotion reread expert from SSD");
    }else require(json::parse(mana_engine41::preload_experts())["status"]=="resident","unmapped full preload");
    mana_engine41::hybrid_configure(quota,4);
    if(quota)for(int l=0;l<layers;++l)mana_engine41::hybrid_layer(l,weights[l],0);
    // Seed pinned blocks, then exercise pageable misses and eviction of pinned blocks.
    for(int p=0;p<3;++p){void*lease=nullptr;mana_engine41::cpu_acquire(weights[0][p],0,&lease);mana_engine41::cpu_release(lease);}
    require(mana_engine41::experts_resident()==resident,"initial residency");
    auto backend=ggml_backend_cuda_init(0);auto st=((ggml_backend_cuda_context*)backend->context)->stream();
    std::vector<ggml_backend_buffer_t> buffers;std::vector<ggml_tensor*> banks;for(int p=0;p<3;++p){auto*b=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,64,64,slots+1);auto buffer=ggml_backend_alloc_buffer(backend,(slots+1)*stride);require(buffer,"bank buffer allocation");
        require(ggml_backend_tensor_alloc(buffer,b,ggml_backend_buffer_get_base(buffer))==GGML_STATUS_SUCCESS,"bank tensor allocation");buffers.push_back(buffer);banks.push_back(b);}
    // Exercise contiguous prefill reads and recovery after an invalid range.
    mana_engine41::set_ram_limit(full/2);
    for(int attempt=0;attempt<2;++attempt){
        if(attempt){bool failed=false;
            try{mana_engine41::upload(backend,weights[0][0],banks[0],(experts-1)*stride,3*stride,0);}
            catch(const std::runtime_error&){failed=true;}
            require(failed,"invalid prefill range accepted");
            ck(cudaStreamSynchronize(st));mana_engine41::release_uploads(true);
        }
        mana_engine41::upload(backend,weights[0][0],banks[0],0,8*stride,0);ck(cudaStreamSynchronize(st));
        std::vector<unsigned char> data(8*stride);ck(cudaMemcpy(data.data(),banks[0]->data,data.size(),cudaMemcpyDeviceToHost));
        require(!std::memcmp(data.data(),original.data(),data.size()),"parallel prefill payload differs");
        mana_engine41::release_uploads(true);
    }
    mana_engine41::set_ram_limit(0);mana_engine41::release_uploads(true);mana_engine41::set_ram_limit(resident?full:small);
    if(resident)require(json::parse(mana_engine41::preload_experts())["status"]=="resident","fixture reset preload");
    auto*ids=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,count);ck(cudaMalloc(&ids->data,count*4));
    auto*map=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,experts);ck(cudaMalloc(&map->data,experts*4));
    auto*x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,hidden,1,tokens);ck(cudaMalloc(&x->data,tokens*hidden*4));
    auto*y=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,hidden,6,tokens);ck(cudaMalloc(&y->data,count*hidden*4));
    std::vector<float> input(tokens*hidden),output(count*hidden);
    for(size_t i=0;i<input.size();++i)input[i]=float(int(i%37)-18)*.03125f;
    ck(cudaMemcpy(x->data,input.data(),input.size()*4,cudaMemcpyHostToDevice));
    bool audit=std::getenv("MANA_ENGINE41_TEST_AUDIT")!=nullptr;mana_engine41::verify_gpu_experts(audit);
    auto*selected=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,count);ck(cudaMalloc(&selected->data,count*4));
    selected->src[0]=map;selected->src[1]=ids;selected->src[2]=x;
    mana_engine41_graph_route routes[layers];cudaGraph_t graphs[layers];cudaGraphExec_t execs[layers];
    auto capture=[&]{for(int l=0;l<layers;++l){require(mana_engine41::prepare_graph_route(routes[l],backend,weights,banks,slots,l),"partial graph routing disabled");
        ck(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));ck(cudaMemsetAsync(y->data,0,output.size()*4,st));
        routes[l].cpu_ns=500000;routes[l].automatic=std::getenv("MANA_ENGINE41_TEST_AUTOMATIC")!=nullptr;map->extra=&routes[l];mana_engine41_graph_route_execute(selected);
        ggml_tensor down{};std::snprintf(down.name,sizeof(down.name),"moe_cache.blk.%d.ffn_down_exps.weight",l);
        if(quota)mana_engine41_hybrid_end(&down,y,st);
        ck(cudaStreamEndCapture(st,&graphs[l]));ck(cudaGraphInstantiate(&execs[l],graphs[l],0));}};
    mana_engine41_hybrid_request_active(true);
    capture();auto epoch=mana_engine41::graph_route_epoch();size_t rebuilds=0;
    std::vector<int> picks(count),mapping(experts);std::vector<unsigned char> actual(stride);size_t checked=0;
    for(int step=0;step<100;++step){int l=step%layers;
        if(std::getenv("MANA_ENGINE41_TEST_VICTIM") && (step==10||step==40||step==60)){
            ck(cudaStreamSynchronize(st));
            size_t allocated=mana_engine41::phase_victim_cache(step==40?0:12*3*stride);
            require((allocated>0)==(step!=40),"victim phase allocation mismatch");
        }
        if(step==30)mana_engine41::set_ram_limit(0);
        if(step==50){mana_engine41::set_ram_limit(resident?full:small);
            if(resident){if(recover_mapped)mana_engine41::enable_pinned_ram(full);
                require(json::parse(mana_engine41::preload_experts())["status"]=="resident","recovery preload");}}
        mana_engine41::release_uploads(true);
        if(epoch!=mana_engine41::graph_route_epoch()){
            for(int j=0;j<layers;++j){ck(cudaGraphExecDestroy(execs[j]));ck(cudaGraphDestroy(graphs[j]));}
            capture();epoch=mana_engine41::graph_route_epoch();++rebuilds;
        }
        auto before=json::parse(mana_engine41::statistics());
        for(int k=0;k<count;++k)picks[k]=(step*7+(k%5)*3+(k/6)*2)%experts; // duplicate final expert
        if(std::getenv("MANA_ENGINE41_TEST_VICTIM_HITS"))for(int k=0;k<count;++k)picks[k]=((step/2)%2)*5+(k%5);
        ck(cudaMemcpyAsync(ids->data,picks.data(),count*4,cudaMemcpyHostToDevice,st));ck(cudaGraphLaunch(execs[l],st));
        ck(cudaMemcpyAsync(mapping.data(),map->data,experts*4,cudaMemcpyDeviceToHost,st));ck(cudaMemcpyAsync(output.data(),y->data,output.size()*4,cudaMemcpyDeviceToHost,st));ck(cudaStreamSynchronize(st));
        mana_engine41::release_uploads(true);
        for(int e:picks){int slot=mapping[e];if(slot==slots)continue;require(slot>=0&&slot<slots,"missing GPU slot");
            for(int p=0;p<3;++p){ck(cudaMemcpy(actual.data(),(char*)banks[p]->data+slot*stride,stride,cudaMemcpyDeviceToHost));
                require(!std::memcmp(actual.data(),original.data()+(size_t(l*3+p)*experts+e)*stride,stride),"stale or incorrect expert data");checked+=stride;}}
        for(int k=0;k<count;++k)for(int r=0;r<hidden;++r){int e=picks[k];float expected=0;
            if(mapping[e]==slots){float v=input[(k/6)*hidden+r],g=v*(.125f+e*.00390625f);expected=(g/(1.0f+std::exp(-g)))*(v*.25f)*.5f;}
            require(std::isfinite(output[k*hidden+r])&&std::abs(output[k*hidden+r]-expected)<2e-6f,"partial CPU weight or merge mismatch");
        }
        auto stats=json::parse(mana_engine41::statistics());require(stats["expert_ram"]["resident_bytes"].get<size_t>()<=stats["expert_ram"]["capacity_bytes"].get<size_t>(),"cache exceeded capacity");
        require(stats["partial_route"]["retired_pinned_bytes"]==0,"deferred pages leaked past boundary");
        if(resident&&(step<30||step>=50))require(stats["expert_ram"]["direct_read_bytes"]==before["expert_ram"]["direct_read_bytes"],"resident demand read SSD");
        require(stats["live_read_buffer_bytes"].get<size_t>()<=(resident?full:small),"leases survived completed graph");
    }
    auto stats=json::parse(mana_engine41::statistics());require(stats["partial_route"]["calls"]==(recover_mapped?50:100),"partial route was not used");
    if(std::getenv("MANA_ENGINE41_TEST_VICTIM_HITS"))require(stats["victim_cache"]["hits"].get<size_t>()>0,"secondary swaps not exercised");
    if(quota<6)require(stats["partial_route"]["staged_bytes"].get<size_t>()>0,"pageable fault staging not exercised");
    require(stats["expert_ram"]["evictions"].get<size_t>()>0,"eviction not exercised");
    if(quota&&!std::getenv("MANA_ENGINE41_TEST_AUTOMATIC"))require(stats["partial_route"]["cpu_only_bytes"].get<size_t>()>0,"CPU-only staging bypass not exercised");
    if(audit&&quota<6)require(stats["graph_verified_gpu_bytes"].get<size_t>()>0,"captured audit not exercised");
    if(resident)require(stats["unmapped_demand_groups"].get<size_t>()>0,"unmapped fallback not exercised");
    if(recover_mapped)require(stats["resident_route_promotions"].get<size_t>()>0&&rebuilds>0,"full mapped recovery not exercised");
    require(stats["route_fetches"]==0,"main-thread routing readback unexpectedly enabled");
    for(int l=0;l<layers;++l){ck(cudaGraphExecDestroy(execs[l]));ck(cudaGraphDestroy(graphs[l]));}
    mana_engine41_hybrid_request_active(false);
    mana_engine41::shutdown();for(auto*b:buffers)ggml_backend_buffer_free(b);ck(cudaFree(ids->data));ck(cudaFree(map->data));ck(cudaFree(x->data));ck(cudaFree(y->data));ck(cudaFree(selected->data));ggml_backend_free(backend);ggml_free(ctx);
    std::printf("100 partial-resident CUDA graph replays; %zu exact bytes; pressure to zero and recovery; no main-thread route readback\n",checked);
    std::ofstream report(dir/"result.json");report<<json{{"passed",true},{"verified_bytes",checked},{"tokens",tokens},{"cpu_quota",quota},{"residency_mode",mode?mode:"partial"},{"graph_rebuilds",rebuilds},{"cpu_output_values",100*count*hidden},{"stats",stats}}.dump(2);
    return 0;
}catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
