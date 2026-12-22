#include "prefill_residency.h"
#include "joint_graph.h"
#include "llama.h"
#include "llama-context.h"
#include "llama-model.h"
#include "qwen_constants.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "pager.h"
#include "ram_target.h"
#include "hybrid.h"
#include "execution_control.h"
#include "layer_devices.h"
#include "layer_audit.h"
#include "row_audit_writer.h"
#include "context_snapshot.h"
#include "common.h"
#include "speculative.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <sstream>
#include "linux_memory.h"
#endif
using json=nlohmann::ordered_json;
using clock_type=std::chrono::steady_clock;
static double ms(clock_type::time_point a){return std::chrono::duration<double,std::milli>(clock_type::now()-a).count();}
static void emit(const json & value){std::cout<<value.dump(-1,' ',true)<<std::endl;}
static void log_message(ggml_log_level level,const char * text,void *){if(level>=GGML_LOG_LEVEL_WARN)std::fputs(text,stderr);}
static json graph_memory(llama_context *ctx){
    json out=json::array();
    for(const auto &item:ctx->memory_breakdown())out.push_back({{"buffer",ggml_backend_buft_name(item.first)},{"model_bytes",item.second.model},{"context_bytes",item.second.context},{"compute_bytes",item.second.compute}});
    return out;
}
static json memory(){
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX c={};c.cb=sizeof(c);
    if(GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&c,sizeof(c)))
        return json{{"working_set_bytes",c.WorkingSetSize},{"peak_working_set_bytes",c.PeakWorkingSetSize},{"private_bytes",c.PrivateUsage},{"peak_commit_bytes",c.PeakPagefileUsage}};
#elif defined(__linux__)
    std::ifstream status("/proc/self/status");
    json result = json::object();
    std::string line, key;
    size_t kib;
    while (std::getline(status, line)) {
        std::istringstream fields(line);
        if (!(fields >> key >> kib)) continue;
        if (key == "VmRSS:") result["working_set_bytes"] = kib * 1024;
        else if (key == "VmHWM:") result["peak_working_set_bytes"] = kib * 1024;
        else if (key == "RssAnon:") result["anonymous_resident_bytes"] = kib * 1024;
        else if (key == "VmSwap:") result["swap_bytes"] = kib * 1024;
    }
    return result;
#endif
    return json::object();
}
static int checked(const json & j,const char * name,int def,int lo,int hi){int n=j.value(name,def);if(n<lo||n>hi)throw std::runtime_error(std::string("invalid ")+name);return n;}
static bool render_chat_control(const llama_vocab * vocab,llama_token id){
    const char *s=llama_vocab_get_text(vocab,id);
    if(!s)return false;
    return !strcmp(s,"<tool_call>") || !strcmp(s,"</tool_call>") ||
           !strcmp(s,"<think>") || !strcmp(s,"</think>");
}
static std::vector<llama_token> tokenize(const llama_vocab * vocab,const std::string & text,bool special=true){
    if(text.size()>16*1024*1024)throw std::runtime_error("prompt too large");
    int count=llama_tokenize(vocab,text.data(),(int)text.size(),nullptr,0,false,special);
    if(count>=0)throw std::runtime_error("empty prompt");
    std::vector<llama_token> tokens(-count);
    if(llama_tokenize(vocab,text.data(),(int)text.size(),tokens.data(),(int)tokens.size(),false,special)!=(int)tokens.size())throw std::runtime_error("tokenization failed");
    return tokens;
}
static std::vector<llama_token> request_tokens(const llama_vocab * vocab,const json & request){
    if(request.contains("input_ids")) return request.at("input_ids").get<std::vector<llama_token>>();
    if(!request.contains("segments")) return tokenize(vocab,request.at("prompt"));
    std::vector<llama_token> ids;
    size_t bytes=0;
    for(const auto & seg : request.at("segments")){
        const auto & text=seg.at("text").get_ref<const std::string &>();
        if(text.empty()) continue;
        bytes+=text.size();
        if(bytes>16*1024*1024) throw std::runtime_error("prompt too large");
        const auto part=tokenize(vocab,text,seg.at("allow_special").get<bool>());
        ids.insert(ids.end(),part.begin(),part.end());
    }
    return ids;
}
int main(int argc,char ** argv){
    try{
        if(argc<2||argc>3)throw std::runtime_error("usage: mana_engine-deepseek41 <runtime-job.json>");
        std::ifstream input(argv[1]);json job;input>>job;
        const int ctx_size=checked(job,"context",1024,64,1048576),chunk=checked(job,"chunk",8,1,8192);
        const std::string mtp_path=job.value("mtp_model",std::string());
        const bool mtp=!mtp_path.empty();
        const std::string draft_path=mtp?mtp_path:job.value("dspark_model",std::string());
        const int draft_max=checked(job,"draft_tokens",1,1,5);
        const int threads=checked(job,"cpu_threads",16,1,256);
        const std::string execution=job.value("expert_execution","gpu");
        if(execution!="gpu"&&execution!="cpu")throw std::runtime_error("invalid expert execution");
        bool managed=job.value("managed",true);
        const bool auto_ram=managed&&job.value("ram_cache_auto",false);
        const int fixed_layers=mana_engine_fixed_cpu_layers();
        const bool split_layers=job.value("gpu_mode",std::string("single"))=="layer";
        mana_engine41::set_layer_split(split_layers);
        if(split_layers && (!managed || execution!="gpu" || fixed_layers>=0 || !draft_path.empty() || job.value("cpu_experts",0)!=0))
            throw std::runtime_error("Layer splitting requires managed GPU experts and a target-only model");
        if(fixed_layers>=0&&(!managed||execution!="gpu"||!draft_path.empty()))throw std::runtime_error("fixed layer placement requires a managed, non-speculative GPU session");
        mana_engine41::hybrid_configure(execution=="gpu"&&fixed_layers<0?checked(job,"cpu_experts",0,-1,MANA_ENGINE41_ROUTED_EXPERTS):0,threads);
        std::string policy=job.value("policy","retained");
#ifdef _WIN32
        _putenv_s("MANA_ENGINE41_GPU_POLICY",policy.c_str());
        _putenv_s("MANA_ENGINE41_CACHE_BATCH",std::to_string(draft_path.empty()?1:job.value("cache_batch_reserve",draft_max+1)).c_str());
#else
        setenv("MANA_ENGINE41_GPU_POLICY",policy.c_str(),1);
        setenv("MANA_ENGINE41_CACHE_BATCH",std::to_string(draft_path.empty()?1:job.value("cache_batch_reserve",draft_max+1)).c_str(),1);
#endif
        if(managed){
            mana_engine41::configure(job.at("manifest"),job.at("ram_cache_bytes"),job.at("engram_cache_bytes"),checked(job,"io_threads",8,1,32),policy=="retained");
            if(!auto_ram&&job.value("ram_adaptive",false))mana_engine41::enable_adaptive_ram(job.at("ram_cache_limit_bytes"),job.at("ram_headroom_bytes"));
            ggml_cpu_set_expert_reader(mana_engine41::cpu_acquire,mana_engine41::cpu_release);
        }
        mana_engine41::allow_metadata_detach(managed && execution=="gpu" && fixed_layers<0 && draft_path.empty());
        llama_log_set(log_message,nullptr);ggml_backend_load_all();llama_backend_init();
        auto cpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        auto gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if(!cpu||!gpu)throw std::runtime_error("CUDA and CPU backends required");
        std::vector<std::string> fixed_patterns;
        std::vector<llama_model_tensor_buft_override> overrides;
        if(fixed_layers<0)overrides.push_back({".*_exps\\.weight",ggml_backend_dev_buffer_type(cpu)});
        else {
            fixed_patterns.reserve(fixed_layers);
            for(int l=0;l<fixed_layers;++l)fixed_patterns.push_back("blk\\."+std::to_string(l)+"\\..*_exps\\.weight");
            for(const auto&p:fixed_patterns)overrides.push_back({p.c_str(),ggml_backend_dev_buffer_type(cpu)});
        }
        overrides.push_back({"per_layer_token_embd\\.weight",ggml_backend_dev_buffer_type(cpu)});
        overrides.push_back({nullptr,nullptr});
        if(managed&&!auto_ram)mana_engine41::enable_pinned_ram(job.value("pinned_ram_bytes",size_t(0)));
        auto load_start=clock_type::now();emit({{"event","stage"},{"stage","loading"}});
        size_t gpu_free_start=0,gpu_total=0;ggml_backend_dev_memory(gpu,&gpu_free_start,&gpu_total);
        ggml_backend_dev_t devices[]={gpu,nullptr};
        auto mp=llama_model_default_params();mp.devices=devices;mp.n_gpu_layers=99;mp.tensor_buft_overrides=overrides.data();
        layer_devices split;
        const size_t split_reserve=job.value("gpu_reserve_bytes",size_t(1536ull<<20));
        if(split_layers){
            split.select(split_reserve);
            mp.devices=split.devices.data();
            mp.tensor_split=split.weights.data();
            mp.split_mode=LLAMA_SPLIT_MODE_LAYER;
            mp.n_gpu_layers=INT32_MAX;
        }
        mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.lazy_mode=LLAMA_LAZY_MODE_ON;mp.use_extra_bufts=false;
        mp.load_mtp=false;
        qwen_recurrent_constants constants;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(job.at("model").get<std::string>().c_str(),mp),llama_model_free);
        if(!model)throw std::runtime_error("DeepSeek V4.1 model load failed");
        if(fixed_layers>=0&&uint32_t(fixed_layers)>model->hparams.n_layer())throw std::runtime_error("fixed CPU layers exceeds model depth");
        char arch[64]={};llama_model_meta_val_str(model.get(),"general.architecture",arch,sizeof(arch));
        if(std::string(arch)!=job.value("architecture",std::string("deepseek41")))throw std::runtime_error("runtime and manifest architectures disagree");
        if(std::string(arch)!="deepseek41"&&!draft_path.empty()&&!mtp)throw std::runtime_error("DSpark draft requires deepseek41");
        if(mana_engine41::hybrid_quota()&&model->hparams.n_expert_used_max()!=MANA_ENGINE41_ROUTED_EXPERTS)
            throw std::runtime_error("CPU route ABI does not match model top-k");
        if (!split_layers && std::string(arch) == "qwen4exp" && execution == "gpu" && model->hparams.n_expert_used_max() == 8) {
            char tokenizer[32] = {};
            llama_model_meta_val_str(model.get(), "tokenizer.ggml.pre", tokenizer, sizeof(tokenizer));
            if (std::string(tokenizer) == "qwen4") constants.initialize(*model, gpu);
        }
        mana_engine41_layer_audit layer_audit;
        mana_engine41_row_audit_writer row_audit(model->hparams.n_layer(),chunk*std::max<uint32_t>(1,model->hparams.dsv4_hc_mult));
        auto cp=llama_context_default_params();cp.n_ctx=ctx_size;cp.n_batch=chunk;cp.n_ubatch=chunk;
        cp.n_rs_seq=draft_path.empty()?0:draft_max;
        cp.n_outputs_max=draft_path.empty()?1:draft_max+1;cp.n_outputs_max_per_seq=cp.n_outputs_max;
        if(layer_audit.enabled){cp.cb_eval=mana_engine41_layer_audit::callback;cp.cb_eval_user_data=&layer_audit;}
        cp.n_seq_max=1;cp.n_threads=threads;cp.n_threads_batch=threads;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.offload_kqv=true;cp.op_offload=(execution=="gpu");cp.no_perf=false;
        cp.moe_cache_size=execution=="gpu"&&fixed_layers<0?job.at("gpu_cache_bytes").get<size_t>():0;
        if(execution=="gpu"&&fixed_layers<0&&cp.moe_cache_size<256*1024*1024)throw std::runtime_error("GPU expert mode needs at least 256 MiB cache; select CPU mode otherwise");
        emit({{"event","stage"},{"stage","building-native-graph"}});
        const bool auto_gpu=execution=="gpu" && fixed_layers<0 && job.value("gpu_cache_auto",false);
        const size_t requested_cache=cp.moe_cache_size;
        const size_t probe_cache=std::min<size_t>(std::max<size_t>(requested_cache,256ull<<20),1024ull<<20);
        if(auto_gpu)cp.moe_cache_size=probe_cache;
        if(split_layers){
            auto available=split.free_bytes();
            if(auto_gpu)cp.moe_cache_size=(512ull<<20)*available.size();
            if(cp.moe_cache_size>layer_cache_limit(available,split.weights,split_reserve))
                throw std::runtime_error("GPU expert cache exceeds per-device headroom after model load");
        }
        std::unique_ptr<llama_context,decltype(&llama_free)> context(llama_init_from_model(model.get(),cp),llama_free);
        json cache_plan={{"automatic",auto_gpu},{"initial_estimate_bytes",requested_cache},{"fixed_cpu_layers",fixed_layers},{"prefill_all_experts",mana_engine_prefill_all_experts()}};
        if(split_layers && context){
            if(auto_gpu){
                llama_synchronize(context.get());
                // Keep the probe allocation as additional margin for graph scratch.
                auto budget=layer_cache_limit(split.free_bytes(),split.weights,split_reserve);
                if(budget>cp.moe_cache_size){
                    context.reset();
                    cp.moe_cache_size=budget;
                    context.reset(llama_init_from_model(model.get(),cp));
                    if(!context)throw std::runtime_error("Layer-split context allocation failed; reduce the expert-cache budget");
                }
            }
            auto available=split.free_bytes();
            cache_plan["devices"]=json::array();
            for(size_t i=0;i<available.size();++i){
                size_t layers=0;
                for(size_t il=0;il<model->layers.size();++il)
                    if(model->dev_layer(il)==split.devices[i])++layers;
                if(!layers)throw std::runtime_error("A selected GPU received no model layers; select fewer GPUs");
                if(available[i]<split_reserve)throw std::runtime_error("Layer-split context leaves insufficient VRAM on a GPU");
                cache_plan["devices"].push_back({{"name",ggml_backend_dev_name(split.devices[i])},{"layers",layers},{"free_bytes",available[i]}});
            }
            cache_plan["mode"]="layer";
        }else if(auto_gpu && context){
            // Measure real KV and graph workspace at the requested context/chunk,
            // then replace only the cache capacity. The dense model stays loaded.
            llama_synchronize(context.get());
            size_t free_now=0,total_now=0;ggml_backend_dev_memory(gpu,&free_now,&total_now);
            const size_t initial=job.at("gpu_initial_free_bytes").get<size_t>();
            const size_t consumed=gpu_free_start>free_now?gpu_free_start-free_now:0;
            const size_t dedicated_remaining=initial>consumed?initial-consumed:0;
            const size_t usable=std::min(free_now,dedicated_remaining)+probe_cache;
            const size_t reserve=job.value("gpu_reserve_bytes",size_t(1536ull<<20))+job.value("gpu_draft_reserve_bytes",size_t(0));
            const size_t selected=usable>reserve?(usable-reserve)/(64ull<<20)*(64ull<<20):0;
            if(selected<probe_cache)throw std::runtime_error("no expert cache fits after actual KV/workspace and GPU reserve; reduce context/chunk");
            cache_plan.update({{"probe_free_bytes",free_now},{"dedicated_remaining_bytes",dedicated_remaining},
                {"reserve_bytes",reserve},{"selected_budget_bytes",selected},{"probe_cache_bytes",probe_cache}});
            context.reset();
            // Hybrid mailboxes / feedback records outlive llama_context. A probe
            // must release them before the real context registers these layers.
            mana_engine41::hybrid_shutdown();
            mana_engine41::hybrid_configure(checked(job,"cpu_experts",0,-1,MANA_ENGINE41_ROUTED_EXPERTS),threads);
            cp.moe_cache_size=selected;
            context.reset(llama_init_from_model(model.get(),cp));
            cache_plan["allocation_attempts"]=json::array();
            for(int attempt=0;context;++attempt){
                llama_synchronize(context.get());
                size_t actual_free=0,actual_total=0;ggml_backend_dev_memory(gpu,&actual_free,&actual_total);
                cache_plan["allocation_attempts"].push_back({{"budget_bytes",cp.moe_cache_size},{"free_bytes",actual_free}});
                if(actual_free>=reserve)break;
                // Some graph scratch grows with the cache's shape. Recheck the
                // actual larger context instead of assuming a constant workspace.
                const size_t quantum=64ull<<20;
                const size_t reduction=((reserve-actual_free+quantum-1)/quantum+1)*quantum;
                if(attempt>=3 || cp.moe_cache_size<reduction+(256ull<<20))
                    throw std::runtime_error("automatic GPU cache cannot preserve runtime/draft headroom; reduce context or prefill chunk");
                cp.moe_cache_size-=reduction;
                context.reset();mana_engine41::hybrid_shutdown();
                mana_engine41::hybrid_configure(checked(job,"cpu_experts",0,-1,MANA_ENGINE41_ROUTED_EXPERTS),threads);
                context.reset(llama_init_from_model(model.get(),cp));
            }
        }
        cache_plan["selected_budget_bytes"]=cp.moe_cache_size;
        if(context){size_t f=0,t=0;ggml_backend_dev_memory(gpu,&f,&t);cache_plan["free_after_context_bytes"]=f;}
        emit({{"event","cache_plan"},{"gpu",cache_plan}});
        if(!context)throw std::runtime_error("V4.1 context allocation failed; reduce GPU expert cache or prefill chunk");
        auto tp=ggml_threadpool_params_default(threads);
        std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> threadpool(ggml_threadpool_new(&tp),ggml_threadpool_free);
        llama_attach_threadpool(context.get(),threadpool.get(),threadpool.get());
        const auto * vocab=llama_model_get_vocab(model.get());int n_vocab=llama_vocab_n_tokens(vocab);
        const auto & resolved=context->get_cparams();
        json capabilities={{"flash_attention",resolved.flash_attn},{"fused_lightning_indexer",resolved.fused_lid},
            {"fused_hc_pre",resolved.fused_dsv4_hc_pre},{"fused_hc_combine",resolved.fused_dsv4_hc_comb},
            {"fused_hc_post",resolved.fused_dsv4_hc_post},{"cuda_graphs_compiled",true},{"hybrid_cpu_experts_supported",model->hparams.n_expert_used_max()==MANA_ENGINE41_ROUTED_EXPERTS},{"gpu_driven_routing",false},{"max_output_rows",cp.n_outputs_max}};
        llama_model_ptr draft_model;
        llama_context_ptr draft_context;
        common_speculative_ptr spec;
        if(!draft_path.empty()){
            emit({{"event","stage"},{"stage",mtp?"loading-mtp":"loading-dspark"}});
            auto dp=llama_model_default_params();dp.devices=devices;dp.n_gpu_layers=99;
            dp.load_mode=LLAMA_LOAD_MODE_MMAP;dp.lazy_mode=LLAMA_LAZY_MODE_OFF;dp.use_extra_bufts=false;dp.load_mtp=mtp;
            const size_t draft_gpu_cache=job.value("draft_gpu_cache_bytes",job.value("dspark_gpu_cache_bytes",size_t(0)));
            if(draft_gpu_cache){dp.tensor_buft_overrides=overrides.data();dp.lazy_mode=LLAMA_LAZY_MODE_ON;}
            mana_engine41::lazy_loading(draft_gpu_cache>0);
            draft_model.reset(llama_model_load_from_file(draft_path.c_str(),dp));
            mana_engine41::lazy_loading(true);
            if(!draft_model)throw std::runtime_error("DSpark model load failed");
            if(!common_speculative_are_compatible(model.get(),draft_model.get()))throw std::runtime_error("incompatible DSpark vocabulary");
            char draft_arch[64]={};llama_model_meta_val_str(draft_model.get(),"general.architecture",draft_arch,sizeof(draft_arch));
            if(mtp){if(std::string(draft_arch)!=std::string(arch)||llama_model_n_layer_nextn(draft_model.get())<1)throw std::runtime_error("MTP architecture/head mismatch");}
            else if(std::string(draft_arch)!="dflash")throw std::runtime_error("DSpark requires a dflash GGUF");
            if(draft_gpu_cache)for(const auto&entry:llama_internal_get_tensor_map(draft_model.get())){
                auto*t=entry.second;if(std::strstr(t->name,"_exps.weight"))ggml_set_name(t,("dspark."+std::string(t->name)).c_str());
            }
            auto dc=cp;dc.n_ubatch=mtp?chunk:64;dc.moe_cache_size=draft_gpu_cache;dc.ctx_other=mtp?nullptr:context.get();dc.n_rs_seq=0;
            if(mtp)dc.ctx_type=LLAMA_CONTEXT_TYPE_MTP;
            draft_context.reset(llama_init_from_model(draft_model.get(),dc));
            if(!draft_context)throw std::runtime_error("DSpark context allocation failed; reduce target GPU cache");
            llama_attach_threadpool(draft_context.get(),threadpool.get(),threadpool.get());
            common_params_speculative sp;sp.types={mtp?COMMON_SPECULATIVE_TYPE_DRAFT_MTP:COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK};
            sp.draft.ctx_tgt=context.get();sp.draft.ctx_dft=draft_context.get();
            sp.draft.n_max=draft_max;sp.draft.p_min=0;sp.draft.backend_sampling=true;
            sp.draft.mparams.path=draft_path;
            spec.reset(common_speculative_init(sp,1));
            if(!spec)throw std::runtime_error("DSpark initialization failed");
        }
        if(auto_ram){
            size_t available=0;json commitment=json::object(),commit_observation=nullptr;
#ifdef _WIN32
            MEMORYSTATUSEX m={};m.dwLength=sizeof(m);
            if(!GlobalMemoryStatusEx(&m))throw std::runtime_error("RAM admission memory query failed");
            available=(size_t)m.ullAvailPhys;const size_t commit_available=(size_t)m.ullAvailPageFile;commit_observation=commit_available;
#else
            available=mana_engine_linux::available_ram();
            if(available==SIZE_MAX)throw std::runtime_error("Linux RAM admission memory query failed");
#endif
            auto footprint=memory();
            const size_t reserve=job.value("ram_runtime_reserve_bytes",size_t(8ull<<30));
            size_t selected=mana_engine41_ram_target::admission(job.at("ram_cache_limit_bytes"),available,
                job.at("ram_headroom_bytes"),job.value("process_ws_limit_bytes",size_t(0)),footprint.value("working_set_bytes",size_t(0)),
                job.value("process_commit_limit_bytes",size_t(0)),footprint.value("private_bytes",size_t(0)),reserve);
            selected=selected/(64ull<<20)*(64ull<<20);
#ifdef _WIN32
            // Commit availability is a snapshot: Windows may grow a managed
            // pagefile on allocation. Verify admission with a real commitment,
            // without touching these pages or changing pagefile configuration.
            const size_t spare=std::min(reserve,job.at("ram_headroom_bytes").get<size_t>());
            if(selected&&selected>mana_engine41_ram_target::remaining(commit_available,0,spare)){
                const size_t probe_bytes=selected+spare;
                void*probe=VirtualAlloc(nullptr,probe_bytes,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
                const DWORD allocation_error=probe?ERROR_SUCCESS:GetLastError();
                commitment={{"attempted_bytes",probe_bytes},{"succeeded",probe!=nullptr}};
                if(probe){if(!VirtualFree(probe,0,MEM_RELEASE))throw std::runtime_error("RAM admission commitment release failed");}
                else{
                    commitment["win32_error"]=allocation_error;
                    selected=std::min(selected,mana_engine41_ram_target::remaining(commit_available,0,spare))/(64ull<<20)*(64ull<<20);
                }
            }
#endif
            mana_engine41::set_ram_limit(selected);
            if(job.value("ram_adaptive",false))mana_engine41::enable_adaptive_ram(selected,job.at("ram_headroom_bytes"));
            mana_engine41::enable_pinned_ram(std::min(selected,job.value("pinned_ram_bytes",size_t(0))));
            const auto stats=json::parse(mana_engine41::statistics());
            emit({{"event","ram_plan"},{"ram",{{"automatic",true},{"available_before_admission_bytes",available},{"commit_available_before_admission_bytes",commit_observation},{"commitment_probe",commitment},
                {"noncache_footprint",footprint},{"runtime_reserve_bytes",reserve},{"selected_budget_bytes",selected},
                {"actual_cache_capacity_bytes",stats["expert_ram"]["capacity_bytes"]}}}});
        }
        common_batch target_batch(context.get());
        std::vector<llama_token> cached;
        size_t checkpoint_tokens=0;
        double model_load_ms=ms(load_start);json preload=json{{"status","disabled"},{"ms",0}};
        if(managed&&job.value("expert_preload",std::string("auto"))=="auto"){
            emit({{"event","stage"},{"stage","preloading-experts-if-RAM-fits"}});
            preload=json::parse(mana_engine41::preload_experts([](size_t done,size_t total){
                emit({{"event","stage"},{"stage","expert-preload "+std::to_string(done)+"/"+std::to_string(total)}});
            }));
        }
        json joint_seed=json::object();
        if(job.value("joint_seed_bytes",size_t(0)))joint_seed=json::parse(mana_engine41::joint_seed(job.at("joint_seed_bytes"),model->hparams.n_layer()));
        emit({{"event","joint_seed"},{"seed",joint_seed}});
        emit({{"event","ready"},{"load_ms",ms(load_start)},{"actual_batch_limit",llama_n_batch(context.get())},{"actual_ubatch_limit",llama_n_ubatch(context.get())},{"actual_context_tokens",context->n_ctx()},{"model_load_ms",model_load_ms},{"expert_preload",preload},{"memory",memory()}});
        std::string line;size_t request_number=0;
        std::ifstream requests; if(argc==3){requests.open(argv[2]);if(!requests)throw std::runtime_error("cannot open request stream");}
        std::istream& request_stream=argc==3?static_cast<std::istream&>(requests):std::cin;
        const bool mtp_checkpoint = mtp && std::string(arch)=="qwen4exp" &&
            llama_model_n_layer_nextn(draft_model.get())==1;
        auto clear_sequences = [&]() {
            llama_memory_clear(llama_get_memory(context.get()),true);
            if(draft_context) llama_memory_clear(llama_get_memory(draft_context.get()),true);
            if(mtp_checkpoint) common_speculative_set_state(spec.get(),0,{});
        };
        while(std::getline(request_stream,line)){
            if(line.size()>24*1024*1024)throw std::runtime_error("request too large");
            json request=json::parse(line);
            if(request.value("command","")=="close")break;
            if(request.value("command","")=="audit_cpu_experts"){
                llama_synchronize(context.get());
                emit({{"event","cpu_expert_audit"},{"audit",json::parse(mana_engine41::hybrid_audit((std::filesystem::path(argv[1]).parent_path()/"cpu-expert-audit.f32").string()))}});continue;
            }
            if(request.value("command","")=="ram_limit"){
                if(!request.contains("bytes")||!request["bytes"].is_number_unsigned())throw std::runtime_error("invalid RAM ceiling");
                llama_synchronize(context.get());mana_engine41::hybrid_clear_execution_cache();mana_engine41::set_ram_limit(request["bytes"].get<size_t>());mana_engine41::release_uploads(true);emit({{"event","ram_limit"},{"stats",json::parse(mana_engine41::statistics())}});continue;
            }
            if(request.value("command","")=="status"){emit({{"event","status"},{"stats",json::parse(mana_engine41::statistics())}});continue;}
            if(request.value("command","")=="inspect_prompt"){
                auto ids=request_tokens(vocab,request);
                size_t prefix=cached.size()<ids.size()&&std::equal(cached.begin(),cached.end(),ids.begin())?cached.size():0;
                json info={{"event","prompt_info"},{"input_tokens",ids.size()},{"reusable_prefix_tokens",prefix}};
                if(request.value("include_ids",false))info["input_ids"]=ids;
                emit(info);continue;
            }
            if(request.value("command","")=="clear"){
                clear_sequences();cached.clear();checkpoint_tokens=0;emit({{"event","cleared"}});continue;
            }
            const auto request_received=clock_type::now();
            mana_engine41::verify_gpu_experts(request.value("verify_expert_copies",false));
            auto tokens=request_tokens(vocab,request);
            if(tokens.empty())throw std::runtime_error("empty input IDs");
            for(auto id:tokens)if(id<0||id>=n_vocab)throw std::runtime_error("input ID out of vocabulary");
            int maximum=checked(request,"tokens",16,1,4096);
            // The workspace owns this marker. Poll only at synchronized work boundaries.
            const auto cancel_marker=std::filesystem::u8path(request.value("cancel_marker",std::string()));
            auto next_cancel_check=clock_type::time_point::min();
            bool cancelled=false;
            auto should_cancel=[&](){
                if(!cancelled && !cancel_marker.empty() && clock_type::now()>=next_cancel_check){
                    std::error_code ec;
                    cancelled=std::filesystem::exists(cancel_marker,ec);
                    next_cancel_check=clock_type::now()+std::chrono::milliseconds(40);
                }
                return cancelled;
            };
            if(tokens.size()+maximum>(size_t)ctx_size)throw std::runtime_error("prompt plus output exceeds requested context");
            bool reuse=request.value("prefix_cache",true)&&cached.size()<=tokens.size()&&std::equal(cached.begin(),cached.end(),tokens.begin());
            size_t prefix=reuse?cached.size():0;
            if(prefix==tokens.size()&&prefix>0){reuse=false;prefix=0;}
            const auto clear_start=clock_type::now();
            // Fresh contexts already have empty state (the prefix-cache path
            // also skips clearing them). Later independent requests still clear.
            if(!reuse){if(request_number)clear_sequences();cached.clear();}
            const double clear_ms=ms(clear_start);
            if(!prefix)checkpoint_tokens=0;
            const bool tiered = argc==2 && (!spec || mtp_checkpoint) && request.value("context_snapshots",false) &&
                request.value("prefix_cache",true) && tokens.size()>=1024;
            auto cache_exchange = [&](const json &event){
                emit(event);
                std::string response;
                if(!std::getline(request_stream,response))throw std::runtime_error("context cache controller disconnected");
                return json::parse(response);
            };
            std::string cache_source=prefix?"active":"cold";
            if(tiered && !prefix){
                auto ref=cache_exchange({{"event","context_lookup"},{"ids",tokens}});
                size_t n=ref.value("tokens",size_t(0));
                if(n && n<tokens.size()){
                    context_checkpoint snapshot{context.get(),draft_context.get(),spec.get(),n};
                    const bool ok=snapshot.transfer(ref.at("name"),ref.at("size"),false);
                    if(ok){prefix=n;checkpoint_tokens=n;cached.assign(tokens.begin(),tokens.begin()+n);cache_source=ref.at("tier").get<std::string>();}
                    else clear_sequences();
                    emit({{"event","context_restored"},{"ok",ok}});
                }
            }
            struct cpu_request_scope {
                cpu_request_scope(){mana_engine41_hybrid_request_active(true);}
                ~cpu_request_scope(){mana_engine41_hybrid_request_active(false);}
            } active_cpu_request;
            const auto stats_start=clock_type::now();json before=json::parse(mana_engine41::statistics());
            const double stats_ms=ms(stats_start),setup_ms=ms(request_received);auto start=request_received;auto last_progress=start;
            const bool progress=request.value("progress",false);
            if(progress)emit({{"event","progress"},{"phase","prefill"},{"completed_tokens",prefix},{"input_tokens",tokens.size()},{"elapsed_ms",0}});
            const char*elastic_env=std::getenv("MANA_ENGINE41_ELASTIC_VICTIM_MIB");
            const std::string elastic_value=elastic_env?elastic_env:"0";
            if(elastic_value.empty()||elastic_value.size()>5||elastic_value.find_first_not_of("0123456789")!=std::string::npos||std::stoull(elastic_value)>16384)
                throw std::runtime_error("elastic victim cache MiB outside 0..16384");
            const size_t elastic_bytes=std::stoull(elastic_value)*1024*1024;
            const bool elastic_pager = std::string(arch)=="deepseek41" ||
                (std::string(arch)=="qwen4exp" && model->hparams.n_expert_used(0)==8 &&
                 job.value("pager_profile",std::string())=="route8");
            if(elastic_bytes && (!elastic_pager || spec))
                throw std::runtime_error("elastic victim cache requires a supported shared pager without speculation");
            if(elastic_bytes && request_number){llama_synchronize(context.get());mana_engine41::phase_victim_cache(0);context->mana_engine_phase_compute(chunk);}
            mana_engine41::cache_phase(false);
            mana_engine41::hybrid_prepare_execution_cache();
            layer_audit.request=request_number;layer_audit.active=layer_audit.enabled;
            int request_chunk=checked(request,"prefill_chunk",chunk,1,chunk);
            const char* prefix_micro=std::getenv("MANA_ENGINE41_PREFIX_MICROBATCH");
            // Validated for short appended DSpark turns. A full prompt keeps its
            // GEMM batch; SSD misses and disabled hybrid execution do not opt in.
            const bool small_prefix=!request.contains("prefill_chunk") && prefix_micro && std::atoi(prefix_micro)>0
                && spec && prefix>0 && tokens.size()-prefix>6 && tokens.size()-prefix<=32
                && mana_engine41::hybrid_quota()!=0 && mana_engine41::hybrid_batch_enabled();
            if(small_prefix)request_chunk=std::min(request_chunk,MANA_ENGINE41_BATCH_TOKENS);
            std::vector<int> prefill_batches;
            std::string schedule=request.value("prefill_schedule",job.value("prefill_schedule",std::string("auto")));
            const bool automatic_schedule=schedule=="auto";
            const bool auto_width=job.value("adaptive_width",false)&&!request.contains("prefill_chunk");
            if(auto_width&&automatic_schedule&&request_chunk>4096&&
               (prefix||tokens.size()>16384||tokens.size()<=4096||
                (tokens.size()>8192&&before.value("full_expert_ram_bytes",uint64_t(0))>=(96ull<<30))))
                request_chunk=4096;
            if(automatic_schedule){
                const bool eligible=!prefix&&!spec&&managed&&execution=="gpu";
                const bool bounded=before["expert_ram"]["capacity_bytes"].get<size_t>()<before["full_expert_ram_bytes"].get<size_t>();
                schedule=eligible&&bounded&&mana_engine41::phase_residency_supported(model->hparams.n_layer())
                    ?(tokens.size()>size_t(request_chunk)?"fixed-safe":"warm"):"none";
            }
            auto &loan=mana_engine_residency::pool;
            const bool managed_banks=managed&&execution=="gpu"&&fixed_layers<0&&cp.moe_cache_size>0;
            const char *disable=std::getenv("MANA_ENGINE_PREFILL_REUSE");
            const bool use_loan=!disable||std::atoi(disable)!=0;
            // Only the uncached suffix needs compute. Small graphs can run
            // replacement kernels, so retire the loan before any tiny tail.
            const size_t suffix=tokens.size()-prefix,tail=suffix%request_chunk;
            const bool sizeable=!tail||tail>32;
            const bool compatible=managed_banks&&request_chunk>32&&suffix>size_t(request_chunk)
                &&(sizeable||suffix>=2ull*request_chunk);
            const bool worthwhile=request_chunk>=512&&suffix>=size_t(request_chunk+request_chunk/4)
                &&cp.moe_cache_size>=(2ull<<30)&&suffix<=4ull*request_chunk;
            if(automatic_schedule&&use_loan&&compatible&&worthwhile&&
               before.value("full_expert_ram_bytes",uint64_t(0))>cp.moe_cache_size)
                schedule="reuse";
            else if(automatic_schedule&&schedule=="fixed-safe"&&compatible&&use_loan)
                schedule="capacity";
            if(schedule=="reuse"&&!compatible)
                throw std::runtime_error("reuse requires two managed GPU prefill blocks of more than 32 tokens");
            // Replaying the graph by layer resets KV metadata and duplicates
            // draft feature injection. Preserve token order on both paths.
            // This also works when even one layer cannot be protected in RAM.
            const bool stream=schedule=="reuse"&&(prefix||spec||!sizeable||
                !mana_engine41::phase_residency_supported(model->hparams.n_layer()));
            loan.bundle=managed_banks&&use_loan&&(automatic_schedule||schedule=="reuse");
            loan.enabled=schedule=="reuse";
            loan.streaming=stream;loan.distributed=split_layers;
            loan.width=request_chunk;loan.tokens=suffix;
            loan.chunks=(suffix+request_chunk-1)/request_chunk;
            loan.state_limit=stream?0:std::min<size_t>(cp.moe_cache_size/3,
                request.value("activation_budget_bytes",size_t(512ull<<20)));
            loan.remaining_state=loan.state_limit;
            loan.target=cp.moe_cache_size-loan.state_limit;
            // Plan the same layer groups for either placement. Host placement
            // gives every borrowed row to weights, including on split devices.
            auto snapshots=mana_engine_joint::placement();
            if(snapshots!="auto")loan.remaining_state=loan.state_limit=0;
            const bool warm=schedule=="warm";
            if(warm&&(tokens.size()>size_t(request_chunk)||prefix||spec||!managed))throw std::runtime_error("warm retention requires one fresh managed prefill chunk");
            bool grouped=schedule!="none"&&!warm&&!stream;
            if(grouped&&(prefix||spec||!managed||execution!="gpu"))throw std::runtime_error("grouped prefill requires fresh, managed GPU request without drafts");
            if(grouped&&schedule!="reuse"&&schedule!="layer"&&schedule!="joint"&&schedule!="capacity"&&schedule!="fixed-none"&&schedule!="fixed-safe"&&schedule!="fixed-joint")throw std::runtime_error("invalid grouped schedule");
            json group_plan=json::object();std::vector<int> ends{int(model->hparams.n_layer())};
            if(grouped){group_plan=json::parse(mana_engine41::joint_plan(model->hparams.n_layer(),schedule,request.value("group_limit",0)));ends=group_plan.at("group_ends").get<std::vector<int>>();mana_engine_joint::begin_request(request.value("activation_budget_bytes",size_t(512ull<<20)));}
            if(warm){group_plan=json::parse(mana_engine41::joint_plan(model->hparams.n_layer(),"fixed-safe",0));mana_engine41::joint_hold_anchors();group_plan["single_call"]=true;}
            loan.ends=ends;
            if(stream)group_plan={{"mode","stream-reuse"},{"suffix_tokens",suffix},
                {"prefix_tokens",prefix},{"with_draft",bool(spec)}};
            loan.enabled=loan.enabled&&(stream||ends.size()>1);
            const char *ahead=std::getenv("MANA_ENGINE_PREFILL_AHEAD");
            loan.ahead=loan.enabled&&grouped&&(ahead?std::atoi(ahead)>0:
                (loan.chunks>=4&&loan.width>=2048&&loan.tokens>=12288));
            mana_engine41::start_ahead();
            struct RequestFence {
                ~RequestFence(){
                    // Even a failed graph must release outstanding IO before
                    // the context and pager leave scope. The worker exits on error.
                    try { mana_engine41::finish_ahead(); mana_engine_residency::pool.wait(); } catch (...) {}
                }
            } request_fence;
            for(;;){try{
            int group_first=0;
            for(int group_end:ends){
             mana_engine41::finish_ahead();
             loan.group(group_end);
             if(grouped){llama_memory_clear(llama_get_memory(context.get()),false);mana_engine_joint::select_group(group_first,group_end,model->hparams.n_layer());mana_engine41::joint_enter(group_first,group_end);mana_engine41::read_ahead(group_end);}
            for(size_t i=prefix;i<tokens.size();i+=request_chunk){
                if(should_cancel())break;
                loan.position(i-prefix);
                if(loan.streaming&&loan.enabled&&tokens.size()-i<=32)loan.give_back();
                if(grouped)mana_engine_joint::select_chunk(i);
                layer_audit.block=i;
                int n=(int)std::min<size_t>(request_chunk,tokens.size()-i);prefill_batches.push_back(n);
                target_batch.clear();
                for(int k=0;k<n;++k)target_batch.add(tokens[i+k],(llama_pos)(i+k),0,k==n-1);
                row_audit.begin();
                if(llama_process(context.get(),LLAMA_PROCESS_TYPE_DECODE,target_batch.get()))throw std::runtime_error("native prefill failed");
                llama_synchronize(context.get());if(mana_engine41_hybrid_service_error())throw std::runtime_error("CPU expert service failed");mana_engine41::release_uploads(true);
                row_audit.finish(request_number,i);
                if(spec&&progress)emit({{"event","progress"},{"phase","target-prefill"},{"completed_tokens",i+n},{"input_tokens",tokens.size()},{"elapsed_ms",ms(start)}});
                // A draft has its own banks, slot maps and graph. Only the
                // target may borrow, even when both contexts use CUDA:0.
                loan.suspended=bool(spec);
                if(spec&&!common_speculative_process(spec.get(),target_batch))throw std::runtime_error("DSpark prefill feature injection failed");
                if(draft_context)llama_synchronize(draft_context.get());
                loan.suspended=false;
                llama_synchronize(context.get());if(mana_engine41_hybrid_service_error())throw std::runtime_error("CPU expert service failed");mana_engine41::release_uploads(true);
                if(progress&&(ms(last_progress)>=5000||i+n==tokens.size())){
                    emit({{"event","progress"},{"phase","prefill"},{"completed_tokens",i+n},{"input_tokens",tokens.size()},
                        {"elapsed_ms",ms(start)},{"group_first",group_first},{"group_end",group_end},{"total_layers",model->hparams.n_layer()},{"memory",memory()},{"stats",json::parse(mana_engine41::statistics())}});
                    last_progress=clock_type::now();
                }
            }
             group_first=group_end;
             if(cancelled)break;
            }
            mana_engine41::finish_ahead();
            if(grouped){mana_engine41::joint_leave();group_plan["audit"]=json::parse(mana_engine41::joint_statistics());group_plan["execution"]=json::parse(mana_engine_joint::statistics());mana_engine_joint::finish_request();}
            break;
            }catch(const mana_engine_joint::capacity_error&e){
                if(!automatic_schedule)throw;
                // No token has been emitted. Discard partial KV and redo the
                // same request sequentially, within the declared checkpoint
                // budget. Other errors are not hidden by this capacity fallback.
                llama_synchronize(context.get());if(mana_engine41_hybrid_service_error())throw std::runtime_error("CPU expert service failed");mana_engine41::release_uploads(true);
                group_plan={{"requested","auto"},{"selected","none"},{"fallback_reason",e.what()},
                    {"aborted_execution",json::parse(mana_engine_joint::statistics())}};
                mana_engine41::finish_ahead();
                mana_engine_joint::finish_request();mana_engine41::joint_leave();
                group_plan["aborted_loan"]=json::parse(loan.finish());
                llama_memory_clear(llama_get_memory(context.get()),true);
                grouped=false;ends={int(model->hparams.n_layer())};prefill_batches.clear();
                if(progress)emit({{"event","progress"},{"phase","prefill-capacity-fallback"},{"elapsed_ms",ms(start)}});
            }}
            if(warm){group_plan["prefix_seed"]=json::parse(mana_engine41::prefix_seed_statistics());mana_engine41::joint_leave();}
            group_plan["read_ahead"]=json::parse(mana_engine41::ahead_stats());
            group_plan["residency"]=json::parse(loan.finish());
            layer_audit.finish();
            mana_engine41::cache_phase(true);
            if(should_cancel()){
                clear_sequences();cached.clear();checkpoint_tokens=0;
                emit({{"event","cancelled"}});continue;
            }
            cached=tokens;
            // Every layer has finished prefill, including the recurrent and indexer states.
            // Skip short continuations to avoid copying a long history for every message.
            if(tiered && tokens.size()-checkpoint_tokens>=std::max<size_t>(512,std::min<size_t>(4096,checkpoint_tokens/8))){
                context_checkpoint snapshot{context.get(),draft_context.get(),spec.get(),tokens.size()};
                const size_t size=snapshot.capture_size();
                auto dst=cache_exchange({{"event","context_offer"},{"ids",tokens},{"size",size}});
                if(dst.contains("name")){
                    const bool ok=snapshot.transfer(dst.at("name"),size,true);
                    if(ok)checkpoint_tokens=tokens.size();
                    emit({{"event","context_captured"},{"ok",ok}});
                }
            }
            if(spec)common_speculative_begin(spec.get(),0,cached);
            json phase_memory={{"prefill",graph_memory(context.get())}};
            json phase_transition=json::object();
            if(elastic_bytes){
                auto t=clock_type::now();llama_synchronize(context.get());
                const size_t released=context->mana_engine_phase_compute(6);
                const size_t budget=std::min(elastic_bytes,released>256*1024*1024?released-256*1024*1024:0);
                const size_t allocated=mana_engine41::phase_victim_cache(budget);
                phase_transition={{"released_compute_bytes",released},{"victim_budget_bytes",budget},{"victim_allocated_bytes",allocated},{"elapsed_ms",ms(t)}};
            }
            json after_prefill=json::parse(mana_engine41::statistics());
            std::string text;std::vector<int32_t> generated;std::vector<double> steps;json decode_checkpoints=json::array();
            double first_ms=0,decode_ms=0;bool finite=true;
            const char* profile_request=std::getenv("MANA_ENGINE41_PROFILE_REQUEST");
            const bool profile_this=job.value("profile_decode",false)&&(!profile_request||request_number==std::strtoull(profile_request,nullptr,10));
            if(profile_this)mana_engine41::profiler(true);
            std::ofstream audit;size_t audited_rows=0;std::string audit_path;
            if(request.value("audit_logits",false)){
                audit_path=(std::filesystem::path(argv[1]).parent_path()/("logits-"+std::to_string(request_number)+".f32")).string();
                audit.open(audit_path,std::ios::binary);if(!audit)throw std::runtime_error("cannot open local logit audit");
            }
            ++request_number;
            auto decode_start=clock_type::now();
            uint64_t proposed=0,accepted=0,rounds=0;double draft_ms=0,verify_ms=0,feature_ms=0;
            if(spec){
                auto greedy=[&](int row){
                    if(mana_engine41_hybrid_service_error())throw std::runtime_error("CPU expert service failed");
                    float*logits=llama_get_logits_ith(context.get(),row);if(!logits)throw std::runtime_error("missing verification logits");
                    if(audit.is_open() && audited_rows<size_t(checked(request,"audit_rows",8,1,4096))){audit.write((const char*)logits,n_vocab*sizeof(float));++audited_rows;}
                    int token=0;float best=-INFINITY;
                    for(int t=0;t<n_vocab;++t){if(!std::isfinite(logits[t]))throw std::runtime_error("nonfinite verification logits");if(logits[t]>best){best=logits[t];token=t;}}
                    return token;
                };
                auto emit_token=[&](int token){
                    generated.push_back(token);
                    const bool special=render_chat_control(vocab,token);
                    int count=llama_token_to_piece(vocab,token,nullptr,0,0,special);std::vector<char> piece(count<0?-count:count);
                    if(!piece.empty())llama_token_to_piece(vocab,token,piece.data(),(int)piece.size(),0,special);
                    emit({{"event","token"},{"id",token},{"bytes",std::vector<uint8_t>(piece.begin(),piece.end())}});
                };
                int last=greedy(-1);first_ms=ms(start);decode_start=clock_type::now();emit_token(last);
                while(generated.size()<(size_t)maximum&&!llama_vocab_is_eog(vocab,last)){
                    if(should_cancel())break;
                    auto round_start=clock_type::now();std::vector<llama_token> draft;
                    if(maximum-(int)generated.size()>=draft_max+1 && cached.size()+draft_max+1<(size_t)ctx_size){
                        auto t=clock_type::now();auto&dp=common_speculative_get_draft_params(spec.get(),0);
                        dp.drafting=true;dp.n_max=draft_max;dp.pos0=(llama_pos)cached.size();dp.id_last=last;dp.prompt=&cached;dp.result=&draft;
                        common_speculative_draft(spec.get());llama_synchronize(draft_context.get());draft_ms+=ms(t);
                    }
                    if(!llama_memory_seq_rm(llama_get_memory(draft_context.get()),0,(llama_pos)cached.size(),-1))throw std::runtime_error("DSpark draft rollback failed");
                    target_batch.clear();target_batch.add(last,(llama_pos)cached.size(),0,true);
                    for(size_t k=0;k<draft.size();++k)target_batch.add(draft[k],(llama_pos)(cached.size()+k+1),0,true);
                    auto verify_start=clock_type::now();
                    if(llama_process(context.get(),LLAMA_PROCESS_TYPE_DECODE,target_batch.get()))throw std::runtime_error("DSpark target verification failed");
                    llama_synchronize(context.get());if(mana_engine41_hybrid_service_error())throw std::runtime_error("CPU expert service failed");mana_engine41::release_uploads(true);mana_engine41_feedback_poll();verify_ms+=ms(verify_start);
                    std::vector<int> output;size_t matched=0;
                    for(size_t k=0;k<=draft.size();++k){
                        int next=greedy((int)k);output.push_back(next);
                        if(k==draft.size()||next!=draft[k])break;
                        ++matched;if(llama_vocab_is_eog(vocab,next))break;
                    }
                    auto ft=clock_type::now();
                    if(!common_speculative_process(spec.get(),target_batch))throw std::runtime_error("DSpark feature update failed");
                    llama_synchronize(draft_context.get());feature_ms+=ms(ft);
                    cached.push_back(last);
                    for(size_t k=0;k<matched;++k)cached.push_back(draft[k]);
                    if(!llama_memory_seq_rm(llama_get_memory(context.get()),0,(llama_pos)cached.size(),-1))throw std::runtime_error("target verification rollback failed");
                    if(!llama_memory_seq_rm(llama_get_memory(draft_context.get()),0,(llama_pos)cached.size(),-1))throw std::runtime_error("draft feature rollback failed");
                    common_speculative_accept(spec.get(),0,(uint16_t)matched);
                    proposed+=draft.size();accepted+=matched;++rounds;
                    for(int token:output){last=token;emit_token(token);if(llama_vocab_is_eog(vocab,token)||generated.size()>=(size_t)maximum)break;}
                    steps.push_back(ms(round_start));
                }
            } else
            for(int i=0;i<maximum;++i){
                if(should_cancel())break;
                if(mana_engine41_hybrid_service_error())throw std::runtime_error("CPU expert service failed before sampling");
                float * logits=llama_get_logits_ith(context.get(),-1);if(!logits)throw std::runtime_error("missing logits");
                if(audit.is_open() && i<checked(request,"audit_rows",8,1,4096))audit.write((const char*)logits,n_vocab*sizeof(float));
                llama_token token=0;float best=-INFINITY;
                for(int t=0;t<n_vocab;++t){if(!std::isfinite(logits[t])){finite=false;break;}if(logits[t]>best){best=logits[t];token=t;}}
                if(!finite)throw std::runtime_error("nonfinite V4.1 logits");
                if(i==0){first_ms=ms(start);decode_start=clock_type::now();}
                generated.push_back(token);
                const bool special=render_chat_control(vocab,token);
                char piece[256];int count=llama_token_to_piece(vocab,token,piece,sizeof(piece),0,special);
                std::string part;
                if(count>=0)part.assign(piece,count);
                else{std::vector<char> large(-count);llama_token_to_piece(vocab,token,large.data(),(int)large.size(),0,special);part.assign(large.data(),large.size());}
                text+=part;
                // Token pieces can split a UTF-8 sequence; the parent decodes the byte stream.
                std::vector<uint8_t> bytes(part.begin(),part.end());emit({{"event","token"},{"id",token},{"bytes",bytes}});
                if(request.value("audit_checkpoints",false)&&(i==0||i==31||i==63||i==127||i==255))decode_checkpoints.push_back({{"tokens",i+1},{"elapsed_ms",ms(start)},{"stats",json::parse(mana_engine41::statistics())}});
                if((!request.value("force_tokens",false)&&llama_vocab_is_eog(vocab,token))||i+1==maximum)break;
                if(request.contains("teacher_ids")){token=request.at("teacher_ids").at(i).get<llama_token>();if(token<0||token>=n_vocab)throw std::runtime_error("invalid teacher ID");}
                auto step=clock_type::now();auto batch=llama_batch_get_one(&token,1);
                if(llama_decode(context.get(),batch))throw std::runtime_error("native decode failed");
                llama_synchronize(context.get());if(mana_engine41_hybrid_service_error())throw std::runtime_error("CPU expert service failed");mana_engine41::release_uploads(true);mana_engine41_feedback_poll();cached.push_back(token);steps.push_back(ms(step));
            }
            decode_ms=ms(decode_start);
            if(profile_this)mana_engine41::profiler(false);
            if(cancelled){
                clear_sequences();cached.clear();checkpoint_tokens=0;
                emit({{"event","cancelled"}});continue;
            }
            phase_memory["decode"]=graph_memory(context.get());
            json result={{"event","result"},{"backend",std::string(arch)=="qwen4exp"?"mana_engine-qwen-gguf":std::string(arch)=="deepseek41"?"mana_engine-deepseek41-native":"mana_engine-gguf-native"},{"architecture",arch},{"generated_ids",generated},
                {"generated_tokens",generated.size()},{"decode_steps",steps.size()},{"decode_step_ms",steps},{"decode_checkpoints",decode_checkpoints},
                {"ttft_ms",first_ms},{"context_cache_source",cache_source},{"request_setup_ms",setup_ms},{"kv_clear_ms",clear_ms},{"initial_stats_ms",stats_ms},{"decode_ms",decode_ms},{"decode_toks_per_s",generated.size()>1?(generated.size()-1)*1000.0/decode_ms:0},
                {"decode_step_unit","token_interval"},{"decode_token_intervals",generated.empty()?0:generated.size()-1},
                {"output_includes_eos",!generated.empty()&&llama_vocab_is_eog(vocab,generated.back())},
                {"finish_reason",!request.value("force_tokens",false)&&!generated.empty()&&llama_vocab_is_eog(vocab,generated.back())?"stop":"length"},
                {"joint_schedule",group_plan},{"input_tokens",tokens.size()},{"prefill_batches",prefill_batches},{ "prefill_chunk",request_chunk},{"prefill_batch_policy",request.contains("prefill_chunk")?"explicit":small_prefix?"short-prefix-hybrid":auto_width?"adaptive":"default"},{"actual_batch_limit",llama_n_batch(context.get())},{"actual_ubatch_limit",llama_n_ubatch(context.get())},{"actual_context_tokens",context->n_ctx()},{"reused_prefix_tokens",prefix},{"logits_finite",finite},
                {"phase_transition",phase_transition},{"phase_memory",phase_memory},{"before",before},{"after_prefill",after_prefill},{"after",json::parse(mana_engine41::statistics())},{"memory",memory()},
                {"logit_audit_file",audit_path},{"logit_vocab",n_vocab},{"expert_execution",execution},{"capabilities",capabilities},{"native_layer_loop",true},{"native_token_loop",true},{"mtp_enabled",mtp}};
            if(spec){
                result.erase("decode_step_ms");result["decode_round_ms"]=steps;result["decode_rounds"]=steps.size();
                result["decode_steps"]=generated.empty()?0:generated.size()-1;
                result["decode_toks_per_s"]=generated.size()>1?(generated.size()-1)*1000.0/decode_ms:0;
                result["speculative"]={{"type",mtp?"mtp":"dspark"},{"draft_tokens",draft_max},{"rounds",rounds},{"proposed",proposed},{"accepted",accepted},
                    {"draft_ms",draft_ms},{"verify_ms",verify_ms},{"feature_ms",feature_ms}};
                result["dspark_enabled"]=!mtp;
            }else result["dspark_enabled"]=false;
            const auto& d_before=before.value("device_route",json::object());
            const auto& d_after=result["after"].value("device_route",json::object());
            result["capabilities"]["gpu_driven_routing"] = d_after.value("layers",uint64_t(0)) > d_before.value("layers",uint64_t(0));
            llama_synchronize(context.get());
            emit(result);
        }
        llama_detach_threadpool(context.get());llama_synchronize(context.get());if(mana_engine41_hybrid_service_error())throw std::runtime_error("CPU expert service failed");mana_engine41::release_uploads(true);
        spec.reset();if(draft_context)llama_detach_threadpool(draft_context.get());draft_context.reset();draft_model.reset();
        context.reset();threadpool.reset();model.reset();constants.release();ggml_cpu_set_expert_reader(nullptr,nullptr);mana_engine41::shutdown();llama_backend_free();return 0;
    }catch(const std::exception & e){emit({{"event","error"},{"message",e.what()}});return 1;}
}
