#include "pager.h"
#include "ram_target.h"
#include "ggml.h"
#include "nlohmann/json.hpp"
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
using json=nlohmann::ordered_json;
static void require(bool v,const char * why){if(!v)throw std::runtime_error(why);}
int main(int argc,char ** argv){
 try{
    constexpr size_t M=1024*1024;
    require(mana_engine41_ram_target::calculate(100*M,20*M,12*M,128*M)==108*M,"growth target");
    require(mana_engine41_ram_target::calculate(100*M,4*M,12*M,128*M)==92*M,"pressure target");
    require(mana_engine41_ram_target::calculate(4*M,0,12*M,128*M)==0,"streaming target");
    require(mana_engine41_ram_target::calculate(0,SIZE_MAX,0,64*M)==64*M,"saturating target");
    if(argc==3&&std::string(argv[2])=="--preload-fixture"){
        mana_engine41::configure(argv[1],16*M,8192,4,true);
        auto initial=json::parse(mana_engine41::statistics());size_t full=initial["full_expert_ram_bytes"];
        require(full>4096&&full<16*M,"preload fixture size");
        mana_engine41::set_ram_limit(full-4096);
        auto skipped=json::parse(mana_engine41::preload_experts());
        require(skipped["status"]=="skipped-insufficient-cache-capacity","must skip partial preloads");
        require(json::parse(mana_engine41::statistics())["expert_ram"]["direct_read_bytes"]==0,"skip performed disk I/O");
        mana_engine41::set_ram_limit(full);auto loaded=json::parse(mana_engine41::preload_experts());
        require(loaded["status"]=="resident","full preload incomplete");
        auto before=json::parse(mana_engine41::statistics());
        std::ifstream stream(argv[1]);json manifest;stream>>manifest;
        auto * ctx=ggml_init({1024*1024,nullptr,true});require(ctx,"metadata context");
        size_t verified=0;std::vector<ggml_tensor*> weights;
        for(auto & x:manifest.at("tensors")){
            std::string name=x.at("name");if(name.find("_exps.weight")==std::string::npos)continue;
            auto shape=x.at("shape").get<std::vector<int64_t>>();
            auto * t=ggml_new_tensor_3d(ctx,(ggml_type)x.at("qtype").get<int>(),shape[2],shape[1],shape[0]);ggml_set_name(t,name.c_str());weights.push_back(t);
            std::ifstream reference(x.at("file").get<std::string>(),std::ios::binary);std::vector<char> expected(t->nb[2]);
            for(int64_t e=0;e<t->ne[2];++e){
                reference.seekg(x.at("offset").get<uint64_t>()+e*t->nb[2]);reference.read(expected.data(),expected.size());
                require(!!reference,"reference read");void * handle=nullptr;
                const void * actual=mana_engine41::cpu_acquire(t,e,&handle);
                require(!memcmp(actual,expected.data(),expected.size()),"preloaded expert differs");
                mana_engine41::cpu_release(handle);++verified;
            }
        }
        auto after=json::parse(mana_engine41::statistics());
        require(after["expert_ram"]["direct_read_bytes"]==before["expert_ram"]["direct_read_bytes"],"resident expert reread SSD");
        require(after["expert_ram"]["resident_bytes"]==full,"resident byte accounting");
        require(json::parse(mana_engine41::preload_experts())["status"]=="resident","idempotent preload");
        // Invalid route arguments must be rejected before accessing GPU state.
        // Real unmapped residency is covered by demand_route_test.
#ifdef _WIN32
        _putenv_s("MANA_ENGINE41_DEVICE_ROUTE","1");
#else
        setenv("MANA_ENGINE41_DEVICE_ROUTE","1",1);
#endif
        require(weights.size()==3,"three-projection fixture");
        require(!mana_engine41::device_route(nullptr,{weights},weights,2,0,nullptr,nullptr,nullptr),"invalid route arguments must be rejected");
        mana_engine41::set_ram_limit(0);mana_engine41::release_uploads(true);
        require(json::parse(mana_engine41::statistics())["expert_ram"]["resident_bytes"]==0,"resident trim");
        ggml_free(ctx);mana_engine41::shutdown();
        std::cout<<json{{"passed",true},{"verified_spans",verified},{"loaded",loaded},{"skipped",skipped},{"resident_reads_zero",true}}.dump(2)<<std::endl;
        return 0;
    }
    require(argc==2,"expected manifest");std::ifstream f(argv[1]);json manifest;f>>manifest;
    mana_engine41::configure(argv[1],16*M,8192,4,true);
    auto * ctx=ggml_init({1024*1024,nullptr,true});require(ctx,"metadata context");
    json x;
    for(auto & t:manifest.at("tensors"))if(t.at("name").get<std::string>().find("_exps.weight")!=std::string::npos){x=t;break;}
    auto shape=x.at("shape").get<std::vector<int64_t>>();auto * t=ggml_new_tensor_3d(ctx,(ggml_type)x.at("qtype").get<int>(),shape[2],shape[1],shape[0]);
    ggml_set_name(t,x.at("name").get<std::string>().c_str());
    void * lease=nullptr;auto * original=(const uint8_t *)mana_engine41::cpu_acquire(t,0,&lease);
    std::vector<uint8_t> expected(original,original+t->nb[2]);
    auto before=json::parse(mana_engine41::statistics());mana_engine41::set_ram_limit(0);
    auto shrunk=json::parse(mana_engine41::statistics());require(shrunk["expert_ram"]["resident_bytes"]==0,"trim to zero");
    require(!memcmp(original,expected.data(),expected.size()),"trim invalidated live lease");
    void * second=nullptr;auto * duplicate=mana_engine41::cpu_acquire(t,0,&second);
    require(duplicate==original,"leased read was duplicated");
    require(json::parse(mana_engine41::statistics())["expert_ram"]["direct_read_bytes"]==before["expert_ram"]["direct_read_bytes"],"live lease reread disk");
    mana_engine41::cpu_release(second);mana_engine41::cpu_release(lease);
    mana_engine41::set_ram_limit(16*M);
    for(int epoch=0;epoch<4;++epoch){
        
        for(int e=0;e<20;++e){void * h=nullptr;mana_engine41::cpu_acquire(t,e,&h);mana_engine41::cpu_release(h);}
    }
    mana_engine41::enable_adaptive_ram(8*M,0);std::this_thread::sleep_for(std::chrono::milliseconds(550));
    auto after=json::parse(mana_engine41::statistics());
    require(after["ram_adaptive"].get<bool>(),"adaptive monitor not enabled");
    require(after["expert_ram"]["resident_bytes"].get<size_t>()<=8*M,"monitor exceeded ceiling");
    require(after["observed_available_ram_bytes"].get<size_t>()>0,"RAM sample missing");
    require(after["expert_ram"]["recycled_read_buffers"].get<uint64_t>()>0,"read buffers not recycled");
    // Drive the real monitor with a deliberately impossible reserve: simulate
    // pressure without consuming the user's remaining physical RAM.
    mana_engine41::enable_adaptive_ram(8*M,SIZE_MAX/2);
    auto pressure=json::parse(mana_engine41::statistics());
    require(pressure["expert_ram"]["capacity_bytes"]==0,"pressure did not switch to streaming");
    require(pressure["expert_storage_mode"]=="ssd-streaming","streaming status missing");
    void * stream_lease=nullptr;auto * streamed=(const uint8_t *)mana_engine41::cpu_acquire(t,0,&stream_lease);
    require(!memcmp(streamed,expected.data(),expected.size()),"streamed expert differs");
    mana_engine41::cpu_release(stream_lease);
    mana_engine41::enable_adaptive_ram(8*M,0);
    void * recovered=nullptr;mana_engine41::cpu_acquire(t,0,&recovered);mana_engine41::cpu_release(recovered);
    auto recovery=json::parse(mana_engine41::statistics());
    require(recovery["expert_ram"]["capacity_bytes"]==8*M,"capacity did not recover");
    require(recovery["expert_ram"]["resident_bytes"].get<size_t>()>0,"recovered cache did not admit expert");
    ggml_free(ctx);mana_engine41::shutdown();
    std::cout<<json{{"passed",true},{"leased_trim_preserved",true},{"live_read_coalesced",true},{"controller_pressure_growth_cases",4},{"monitor_reserve_pressure_recovery",true},{"pressure",pressure},{"recovery",recovery},{"before",before},{"trimmed",shrunk},{"after",after}}.dump(2)<<std::endl;
    return 0;
 }catch(const std::exception & e){std::cerr<<e.what()<<std::endl;return 1;}
}
