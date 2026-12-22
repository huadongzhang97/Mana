#include "row_audit.h"
#include <cuda_runtime.h>
#include <vector>
#include <cstring>
#include <stdexcept>
#include <cstdio>
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static uint64_t mix64(uint64_t x){x^=x>>30;x*=0xbf58476d1ce4e5b9ull;x^=x>>27;x*=0x94d049bb133111ebull;return x^(x>>31);}
int main(){try{
    constexpr int width=513,rows=6,pitch=width+11;
    std::vector<uint32_t> data(rows*pitch,0xdeadbeef);uint32_t*device=nullptr;check(cudaMalloc(&device,data.size()*4));
    cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    ggml_tensor t{};t.type=GGML_TYPE_F32;t.data=device;t.ne[0]=width;t.ne[1]=2;t.ne[2]=3;t.ne[3]=1;
    t.nb[0]=4;t.nb[1]=pitch*4;t.nb[2]=pitch*2*4;t.nb[3]=pitch*rows*4;std::strcpy(t.name,"l_out-0");
    mana_engine41_row_configure(1,rows);
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));mana_engine41_row_node(&t,stream);
    cudaGraph_t graph;check(cudaStreamEndCapture(stream,&graph));cudaGraphExec_t executable;check(cudaGraphInstantiate(&executable,graph,0));
    for(int iteration=0;iteration<100;++iteration){
        for(int row=0;row<rows;++row)for(int i=0;i<width;++i)data[row*pitch+i]=uint32_t(row*9967+i*23+iteration*193);
        mana_engine41_row_active(true);check(cudaMemcpyAsync(device,data.data(),data.size()*4,cudaMemcpyHostToDevice,stream));
        check(cudaGraphLaunch(executable,stream));check(cudaStreamSynchronize(stream));mana_engine41_row_active(false);
        auto records=mana_engine41_row_collect();if(records.size()!=1||records[0].rows.size()!=rows||records[0].layer!=0||records[0].shape[2]!=3)throw std::runtime_error("audit metadata");
        for(int row=0;row<rows;++row){uint64_t sum=0,mix=0;for(int i=0;i<width;++i){uint64_t bits=data[row*pitch+i];sum+=mix64(bits^((uint64_t(i)+1)*0x9e3779b97f4a7c15ull));mix^=mix64(bits+((uint64_t(i)+1)*0xd6e8feb86659fd93ull));}
            if(records[0].rows[row].sum!=sum||records[0].rows[row].mix!=mix)throw std::runtime_error("strided row hash mismatch");}
        mana_engine41_row_active(true);mana_engine41_row_active(false);check(cudaGraphLaunch(executable,stream));check(cudaStreamSynchronize(stream));
        if(!mana_engine41_row_collect().empty())throw std::runtime_error("inactive graph wrote row audit");
    }
    check(cudaGraphExecDestroy(executable));check(cudaGraphDestroy(graph));mana_engine41_row_shutdown();check(cudaFree(device));
    std::vector<uint16_t> halves(rows*pitch,0xbeef);uint16_t*half_device=nullptr;check(cudaMalloc(&half_device,halves.size()*2));
    for(int row=0;row<rows;++row)for(int i=0;i<width;++i)halves[row*pitch+i]=(uint16_t)(row*97+i*19);
    t.type=GGML_TYPE_F16;t.data=half_device;for(int d=0;d<4;++d)t.nb[d]/=2;
    mana_engine41_row_configure(1,3);mana_engine41_row_active(true);check(cudaMemcpyAsync(half_device,halves.data(),halves.size()*2,cudaMemcpyHostToDevice,stream));
    mana_engine41_row_node(&t,stream);check(cudaStreamSynchronize(stream));mana_engine41_row_active(false);
    auto folded=mana_engine41_row_collect();if(folded.size()!=1||folded[0].rows.size()!=3||folded[0].column_dimensions!=2||folded[0].type!=GGML_TYPE_F16)throw std::runtime_error("folded half metadata");
    for(int row=0;row<3;++row){uint64_t sum=0,mix=0;for(int i=0;i<width*2;++i){uint64_t bits=halves[(row*2+i/width)*pitch+i%width];sum+=mix64(bits^((uint64_t(i)+1)*0x9e3779b97f4a7c15ull));mix^=mix64(bits+((uint64_t(i)+1)*0xd6e8feb86659fd93ull));}
        if(folded[0].rows[row].sum!=sum||folded[0].rows[row].mix!=mix)throw std::runtime_error("folded strided half hash mismatch");}
    mana_engine41_row_shutdown();check(cudaFree(half_device));check(cudaStreamDestroy(stream));
    std::puts("100 captured replays;600 strided F32 row fingerprints exact;3 folded F16 rows exact;inactive replay leaves no records");return 0;
}catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
