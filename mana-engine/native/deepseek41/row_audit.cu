#include "row_audit.h"
#include <cuda_runtime.h>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#define RA_CHECK(x) do {auto error=(x);if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));} while(0)
namespace {
const char* stages[]={"hc_init","engram_out","attn_norm","attn_out","hc_attn_post","ffn_norm","ffn_out","l_out",
    "qr_norm","q","kv","comp_latent","idx_score","cand_block_score","cand_mask","idx_top_k",
    "comp_k_sel","comp_kq_mask_sel","comp_k","comp_kq_mask","attn_comp","attn_derope","attn_wo_a"};
constexpr int stage_count=sizeof(stages)/sizeof(stages[0]);
struct row_header { int64_t shape[4]; int rows,column_dimensions,type; };
struct row_layout { int64_t shape[4],columns; size_t stride[4]; int column_dimensions,item_bytes,type; };
struct state {
    mana_engine41_row_digest* hashes=nullptr;
    row_header* headers=nullptr;
    int* active=nullptr;
    int layers=0,maximum_rows=0,slots=0;
    int only_layer=-1,stages=8;
} audit;
__device__ uint64_t mix64(uint64_t x){
    x^=x>>30;x*=0xbf58476d1ce4e5b9ull;x^=x>>27;x*=0x94d049bb133111ebull;return x^(x>>31);
}
__global__ void hash_rows(const char* data,row_layout layout,mana_engine41_row_digest*out,row_header*header,const int*active,int rows){
    if(!*active)return;
    const int r=blockIdx.x,t=threadIdx.x;
    int64_t index=r;size_t offset=0;
    for(int d=layout.column_dimensions;d<4;++d){offset+=(index%layout.shape[d])*layout.stride[d];index/=layout.shape[d];}
    uint64_t sum=0,mix=0;
    for(int64_t i=t;i<layout.columns;i+=blockDim.x){
        int64_t column=i;size_t position=offset;
        for(int d=0;d<layout.column_dimensions;++d){position+=(column%layout.shape[d])*layout.stride[d];column/=layout.shape[d];}
        uint64_t bits=layout.item_bytes==2?*(const uint16_t*)(data+position):*(const uint32_t*)(data+position);
        sum+=mix64(bits^((uint64_t(i)+1)*0x9e3779b97f4a7c15ull));
        mix^=mix64(bits+((uint64_t(i)+1)*0xd6e8feb86659fd93ull));
    }
    __shared__ uint64_t sums[256],mixes[256];sums[t]=sum;mixes[t]=mix;__syncthreads();
    for(int stride=128;stride;stride>>=1){if(t<stride){sums[t]+=sums[t+stride];mixes[t]^=mixes[t+stride];}__syncthreads();}
    if(t==0){out[r]={sums[0],mixes[0]};if(r==0){for(int d=0;d<4;++d)header->shape[d]=layout.shape[d];header->rows=rows;header->column_dimensions=layout.column_dimensions;header->type=layout.type;}}
}
}
const char* mana_engine41_row_stage(int stage){return stage>=0&&stage<stage_count?stages[stage]:"invalid";}
void mana_engine41_row_configure(int layers,int maximum_rows){
    if(audit.active||layers<1||layers>128||maximum_rows<1||maximum_rows>65536)throw std::runtime_error("invalid row audit capacity");
    const char* selected=std::getenv("MANA_ENGINE41_ROW_AUDIT_LAYER");
    if(selected){audit.only_layer=std::atoi(selected);if(audit.only_layer<0||audit.only_layer>=layers)throw std::runtime_error("invalid row audit layer");audit.stages=stage_count;}
    audit.layers=layers;audit.maximum_rows=maximum_rows;audit.slots=(audit.only_layer>=0?1:layers+1)*audit.stages;
    try{
        RA_CHECK(cudaMalloc(&audit.hashes,size_t(audit.slots)*maximum_rows*sizeof(mana_engine41_row_digest)));
        RA_CHECK(cudaMalloc(&audit.headers,audit.slots*sizeof(row_header)));RA_CHECK(cudaMemset(audit.headers,0,audit.slots*sizeof(row_header)));
        RA_CHECK(cudaMalloc(&audit.active,sizeof(int)));RA_CHECK(cudaMemset(audit.active,0,sizeof(int)));
        RA_CHECK(cudaStreamSynchronize(nullptr));
    }catch(...){mana_engine41_row_shutdown();throw;}
}
void mana_engine41_row_active(bool active){
    if(!audit.active)return;
    if(active)RA_CHECK(cudaMemset(audit.headers,0,audit.slots*sizeof(row_header)));
    int flag=active?1:0;RA_CHECK(cudaMemcpy(audit.active,&flag,sizeof(flag),cudaMemcpyHostToDevice));
    RA_CHECK(cudaStreamSynchronize(nullptr));
}
void mana_engine41_row_node(const ggml_tensor*t,void*stream){
    if(!audit.active||(t->type!=GGML_TYPE_F32&&t->type!=GGML_TYPE_F16&&t->type!=GGML_TYPE_BF16&&t->type!=GGML_TYPE_I32))return;
    int stage=-1,layer=-1;
    for(int i=0;i<audit.stages;++i){size_t length=std::strlen(stages[i]);
        if(std::strncmp(t->name,stages[i],length))continue;
        const char*tail=t->name+length;
        if(!*tail){stage=i;layer=-1;break;}
        if(*tail=='-'&&tail[1]>='0'&&tail[1]<='9'){
            char*end=nullptr;long value=std::strtol(tail+1,&end,10);
            if(!*end&&value<audit.layers){stage=i;layer=(int)value;break;}
        }
    }
    if(stage<0)return;
    if(audit.only_layer>=0&&layer!=audit.only_layer)return;
    int dimensions=1;int64_t columns=t->ne[0],rows=ggml_nelements(t)/columns;
    // Large head dimensions are folded into the hashed columns. Keep the
    // original shape and folded dimension count for unambiguous offline mapping.
    while(rows>audit.maximum_rows&&dimensions<4){columns*=t->ne[dimensions++];rows=ggml_nelements(t)/columns;}
    if(rows<1||rows>audit.maximum_rows)throw std::runtime_error("row audit tensor exceeds allocated capacity");
    row_layout layout{};for(int d=0;d<4;++d){layout.shape[d]=t->ne[d];layout.stride[d]=t->nb[d];}
    layout.columns=columns;layout.column_dimensions=dimensions;layout.item_bytes=(int)ggml_type_size(t->type);layout.type=(int)t->type;
    int slot=(audit.only_layer>=0?0:layer+1)*audit.stages+stage;
    hash_rows<<<(int)rows,256,0,(cudaStream_t)stream>>>((const char*)t->data,layout,audit.hashes+size_t(slot)*audit.maximum_rows,audit.headers+slot,audit.active,(int)rows);
    RA_CHECK(cudaGetLastError());
}
std::vector<mana_engine41_row_sample> mana_engine41_row_collect(){
    std::vector<mana_engine41_row_sample> result;if(!audit.active)return result;
    std::vector<row_header> headers(audit.slots);
    RA_CHECK(cudaMemcpy(headers.data(),audit.headers,headers.size()*sizeof(row_header),cudaMemcpyDeviceToHost));
    for(int slot=0;slot<audit.slots;++slot){const auto&h=headers[slot];if(!h.rows)continue;
        if(h.rows<0||h.rows>audit.maximum_rows)throw std::runtime_error("invalid row audit result shape");
        mana_engine41_row_sample sample{};sample.stage=slot%audit.stages;sample.layer=audit.only_layer>=0?audit.only_layer:slot/audit.stages-1;
        sample.column_dimensions=h.column_dimensions;sample.type=(ggml_type)h.type;
        for(int d=0;d<4;++d)sample.shape[d]=h.shape[d];sample.rows.resize(h.rows);
        RA_CHECK(cudaMemcpy(sample.rows.data(),audit.hashes+size_t(slot)*audit.maximum_rows,h.rows*sizeof(mana_engine41_row_digest),cudaMemcpyDeviceToHost));
        result.push_back(std::move(sample));
    }
    return result;
}
void mana_engine41_row_shutdown(){cudaFree(audit.hashes);cudaFree(audit.headers);cudaFree(audit.active);audit={};}
