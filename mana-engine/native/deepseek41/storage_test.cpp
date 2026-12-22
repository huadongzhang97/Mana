#include "pager.h"
#include "ggml.h"
#include "ggml-impl.h"
#include "nlohmann/json.hpp"
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <cstring>
#include <chrono>
#include <cstdlib>
using json=nlohmann::ordered_json;
static void require(bool v,const char * why){if(!v)throw std::runtime_error(why);}
int main(int argc,char ** argv){
 try{
    require(argc==2||argc==3,"expected runtime manifest [row IDs]");std::ifstream input(argv[1]);json m;input>>m;
    const char*workers=std::getenv("MANA_ENGINE_ROW_WORKERS");
    mana_engine41::configure(argv[1],16*1024*1024,8192,workers?std::clamp(std::atoi(workers),1,32):4,true);
    auto * ctx=ggml_init({4*1024*1024,nullptr,true});require(ctx,"metadata context");
    size_t rows_tested=0,experts_tested=0;std::set<int> formats;
    for(auto & x:m.at("tensors")){
        std::string name=x.at("name");bool engram=name=="per_layer_token_embd.weight";
        if(!engram&&name.find("_exps.weight")==std::string::npos)continue;
        if(argc==3&&!engram)continue;
        int type=x.at("qtype");if(!engram&&formats.count(type))continue;formats.insert(type);
        auto shape=x.at("shape").get<std::vector<int64_t>>();
        ggml_tensor * t=shape.size()==2?ggml_new_tensor_2d(ctx,(ggml_type)type,shape[1],shape[0]):ggml_new_tensor_3d(ctx,(ggml_type)type,shape[2],shape[1],shape[0]);
        ggml_set_name(t,name.c_str());std::ifstream reference(x.at("file").get<std::string>(),std::ios::binary);
        uint64_t offset=x.at("offset");
        if(engram&&argc==3){
            std::ifstream f(argv[2]);json j;f>>j;auto ids=j.get<std::vector<int32_t>>();
            std::vector<float> actual(ids.size()*t->ne[0]);
            auto start=std::chrono::steady_clock::now();require(mana_engine41::gather_rows(t,ids.data(),ids.size(),actual.data()),"row replay missing");
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            uint64_t hash=14695981039346656037ull;const unsigned char* b=(const unsigned char*)actual.data();
            for(size_t i=0;i<actual.size()*sizeof(float);++i){hash^=b[i];hash*=1099511628211ull;}
            std::cout<<json{{"wall_ms",ms},{"rows",ids.size()},{"fnv64",hash},{"stats",json::parse(mana_engine41::statistics())}}.dump(2)<<std::endl;
            ggml_free(ctx);return 0;
        }
        if(engram){
            const std::vector<int32_t> pattern={0,1,2,7,23,24,31,127,255,1024,(int32_t)t->ne[1]-1,7,7};
            std::vector<char> encoded(t->nb[1]);auto to_float=ggml_get_type_traits(t->type)->to_float;
            for(int count:{0,1,13,32,48,96,192,257,4096}){
                std::vector<int32_t> ids(count);for(int i=0;i<count;++i)ids[i]=pattern[i%pattern.size()];
                std::vector<float> actual(ids.size()*t->ne[0]+8,-123456.0f),expected(t->ne[0]);
                require(mana_engine41::gather_rows(t,ids.data(),ids.size(),actual.data()+4),"managed gather missing");
                for(size_t i=0;i<ids.size();++i){reference.seekg(offset+(uint64_t)ids[i]*t->nb[1]);reference.read(encoded.data(),encoded.size());require(!!reference,"reference row read");
                    to_float(encoded.data(),expected.data(),t->ne[0]);require(!memcmp(expected.data(),actual.data()+4+i*t->ne[0],expected.size()*sizeof(float)),"Engram conversion mismatch");rows_tested++;
                }
                for(int i=0;i<4;++i)require(actual[i]==-123456.0f&&actual[actual.size()-1-i]==-123456.0f,"Engram output guard modified");
            }
            // A worker range failure must join every other task before returning
            // caller-owned memory. Then a new gather must still work.
            const int64_t original_rows=t->ne[1];t->ne[1]++;
            std::vector<int32_t> invalid(96,7);invalid[35]=(int32_t)original_rows;
            std::vector<float> scratch(invalid.size()*t->ne[0]);bool failed=false;
            try{mana_engine41::gather_rows(t,invalid.data(),invalid.size(),scratch.data());}catch(const std::runtime_error&){failed=true;}
            t->ne[1]=original_rows;require(failed,"Engram worker error not propagated");
            const int32_t valid=7;require(mana_engine41::gather_rows(t,&valid,1,scratch.data()),"Engram recovery failed");
        }else{
            std::vector<char> expected(t->nb[2]);
            for(int e:{0,1,17,(int)t->ne[2]-1,0}){
                void * handle=nullptr;const void * actual=mana_engine41::cpu_acquire(t,e,&handle);
                reference.seekg(offset+(uint64_t)e*t->nb[2]);reference.read(expected.data(),expected.size());require(!!reference,"reference expert read");
                bool same=memcmp(expected.data(),actual,expected.size())==0;mana_engine41::cpu_release(handle);require(same,"expert range mismatch");experts_tested++;
            }
        }
    }
    auto stats=json::parse(mana_engine41::statistics());
    for(const char * pool:{"expert_ram","engram_ram"})require(stats[pool]["peak_resident_bytes"].get<size_t>()<=stats[pool]["capacity_bytes"].get<size_t>(),"cache capacity exceeded");
    ggml_free(ctx);std::cout<<json{{"passed",true},{"engram_rows_bitwise_equal",rows_tested},{"expert_spans_byte_equal",experts_tested},{"formats",formats},{"stats",stats}}.dump(2)<<std::endl;return 0;
 }catch(const std::exception & e){std::cerr<<e.what()<<std::endl;return 1;}
}
