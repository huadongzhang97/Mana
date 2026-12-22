#pragma once
#include "row_audit.h"
#include "nlohmann/json.hpp"
#include <fstream>
#include <filesystem>
#include <cstdlib>
#include <stdexcept>
struct mana_engine41_row_audit_writer {
    bool enabled=false;size_t offset=0;std::ofstream index,values;
    mana_engine41_row_audit_writer(int layers,int rows){
        const char* path=std::getenv("MANA_ENGINE41_ROW_AUDIT");if(!path||!*path)return;
        std::filesystem::path directory(path);std::filesystem::create_directories(directory);
        index.open(directory/"rows.jsonl");values.open(directory/"rows.u64",std::ios::binary);
        if(!index||!values)throw std::runtime_error("cannot create GPU row audit");
        mana_engine41_row_configure(layers,rows);enabled=true;
    }
    ~mana_engine41_row_audit_writer(){if(enabled)mana_engine41_row_shutdown();}
    void begin(){if(enabled)mana_engine41_row_active(true);}
    void finish(size_t request,size_t block){if(!enabled)return;
        mana_engine41_row_active(false);
        for(auto&sample:mana_engine41_row_collect()){
            size_t bytes=sample.rows.size()*sizeof(mana_engine41_row_digest);
            nlohmann::ordered_json entry={{"request",request},{"block",block},{"stage",mana_engine41_row_stage(sample.stage)},
                {"layer",sample.layer},{"shape",{sample.shape[0],sample.shape[1],sample.shape[2],sample.shape[3]}},
                {"rows",sample.rows.size()},{"file_offset",offset},{"bytes",bytes},{"hash","splitmix64 sum+xor; exact raw float bits and column positions"}};
            entry["column_dimensions"]=sample.column_dimensions;entry["type"]=ggml_type_name(sample.type);
            index<<entry.dump()<<'\n';values.write((const char*)sample.rows.data(),bytes);offset+=bytes;
        }
        index.flush();values.flush();if(!index||!values)throw std::runtime_error("cannot save GPU row audit");
    }
};
