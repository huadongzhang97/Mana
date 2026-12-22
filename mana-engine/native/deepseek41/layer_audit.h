#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <string>
#include <vector>
#include <stdexcept>
#include <regex>

// Explicit diagnostic mode: callbacks synchronize sampled nodes and change graph
// segmentation, so its timings must never be used as throughput measurements.
struct mana_engine41_layer_audit {
    std::ofstream index, values;
    bool enabled=false, active=false;
    size_t request=0, block=0, offset=0;
    std::string error;
    bool full=false, custom=false, filter_full=false;
    std::regex match, full_match;
    mana_engine41_layer_audit(){
        const char* path=std::getenv("MANA_ENGINE41_LAYER_AUDIT");
        if(!path||!*path)return;
        std::filesystem::path dir(path);std::filesystem::create_directories(dir);
        index.open(dir/"layers.jsonl");values.open(dir/"layers.f32",std::ios::binary);
        if(!index||!values)throw std::runtime_error("cannot create layer audit");enabled=true;
        const char* pattern=std::getenv("MANA_ENGINE41_LAYER_AUDIT_MATCH");
        if(pattern&&*pattern){match=std::regex(pattern);custom=true;}
        const char* all=std::getenv("MANA_ENGINE41_LAYER_AUDIT_FULL");full=all&&std::atoi(all)!=0;
        const char* full_pattern=std::getenv("MANA_ENGINE41_LAYER_AUDIT_FULL_MATCH");
        if(full_pattern&&*full_pattern){full_match=std::regex(full_pattern);filter_full=true;}
    }
    void record(ggml_tensor*t,const std::string&name){
        int dim=3;while(dim>0&&t->ne[dim]==1)--dim;
        bool capture_full=full&&(!filter_full||std::regex_search(name,full_match));
        size_t begin=capture_full?0:(dim?t->nb[dim]*(t->ne[dim]-1):0);
        size_t bytes=capture_full?ggml_nbytes(t):(dim?t->nb[dim]:ggml_nbytes(t));
        if(!bytes||bytes>(capture_full?size_t(1024)*1024*1024:4*65536)||begin+bytes>ggml_nbytes(t))return;
        std::vector<char> row(bytes);ggml_backend_tensor_get(t,row.data(),begin,bytes);
        values.write(row.data(),bytes);
        nlohmann::ordered_json entry={{"request",request},{"block",block},{"name",name},{"op",ggml_op_name(t->op)},
            {"shape",{t->ne[0],t->ne[1],t->ne[2],t->ne[3]}},{"strides",{t->nb[0],t->nb[1],t->nb[2],t->nb[3]}},
            {"type",ggml_type_name(t->type)},{"full",capture_full},{"bytes",bytes},
            {"op_params",std::vector<int32_t>(t->op_params,t->op_params+GGML_MAX_OP_PARAMS/sizeof(int32_t))},
            {"tensor_offset",begin},{"file_offset",offset},{"values",bytes/sizeof(float)}};
        index<<entry.dump()<<'\n';offset+=bytes;
        if(!values||!index)throw std::runtime_error("cannot write layer audit");
    }
    static bool callback(ggml_tensor*t,bool ask,void*opaque){
        auto&a=*static_cast<mana_engine41_layer_audit*>(opaque);
        if(!a.active||(!a.full&&t->type!=GGML_TYPE_F32))return ask?false:true;
        const std::string name=t->name;
        bool selected=a.custom&&std::regex_search(name,a.match);
        if(!a.custom)for(const char* prefix:{"hc_init","engram_rows","engram_out","attn_norm","attn_out","hc_attn_post","ffn_norm","ffn_moe_logits","ffn_moe_out","ffn_shexp","ffn_out","l_out"})
            if(name==prefix||name.rfind(std::string(prefix)+"-",0)==0){selected=true;break;}
        if(ask)return selected;
        if(!selected)return true;
        try{
            a.record(t,name);
            ggml_tensor* producer=t;
            if(a.full&&name.rfind("attn_comp-",0)==0)
                while(producer->op==GGML_OP_RESHAPE||producer->op==GGML_OP_VIEW||producer->op==GGML_OP_PERMUTE)producer=producer->src[0];
            if(a.full&&(producer->op==GGML_OP_FLASH_ATTN_EXT||producer->op==GGML_OP_LIGHTNING_INDEXER)){
                if(producer!=t)a.record(producer,name+"/producer");
                for(int i=0;i<GGML_MAX_SRC;++i)if(producer->src[i])a.record(producer->src[i],name+"/src"+std::to_string(i));
            }
            return true;
        }catch(const std::exception&e){a.error=e.what();return false;}
    }
    void finish(){active=false;if(enabled){index.flush();values.flush();}if(!error.empty())throw std::runtime_error(error);}
};
