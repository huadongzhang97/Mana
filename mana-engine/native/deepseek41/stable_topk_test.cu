#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <limits>
#include <stdexcept>
static __device__ uint32_t top_k_float_to_ordered(float value){uint32_t bits=__float_as_uint(value);return bits^((uint32_t)(-(int32_t)(bits>>31))|0x80000000u);}
#include "stable_topk.h"
struct state {uint32_t prefix;int rank;};
static uint32_t ordered(float x){uint32_t bits;std::memcpy(&bits,&x,4);return bits^((uint32_t)(-(int32_t)(bits>>31))|0x80000000u);}
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(){try{
    size_t exact=0;cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for(int cols:{513,1024,4096,8193})for(int k:{1,6,512}){
        constexpr int rows=7;std::vector<float> values(size_t(cols)*rows);std::vector<int> reference(size_t(k)*rows),got(reference.size()+16,-71);std::vector<state> states(rows);
        float*dx=nullptr;int*dy=nullptr;state*ds=nullptr;check(cudaMalloc(&dx,values.size()*4));check(cudaMalloc(&dy,got.size()*4));check(cudaMalloc(&ds,states.size()*sizeof(state)));
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));mana_engine41_stable_radix_gather<256><<<rows,256,0,stream>>>(dx,dy+8,ds,cols,k);cudaGraph_t graph;check(cudaStreamEndCapture(stream,&graph));cudaGraphExec_t executable;check(cudaGraphInstantiate(&executable,graph,0));
        for(int repeat=0;repeat<20;++repeat){
            for(int row=0;row<rows;++row){std::vector<int> ids(cols);for(int i=0;i<cols;++i){ids[i]=i;values[size_t(row)*cols+i]=row==0?-std::numeric_limits<float>::infinity():row==1?7.0f:float((i*73+row*151+repeat*31)%157-78);}
                const float*input=values.data()+size_t(row)*cols;
                std::sort(ids.begin(),ids.end(),[&](int a,int b){return ordered(input[a])>ordered(input[b])||(ordered(input[a])==ordered(input[b])&&a<b);});
                uint32_t threshold=ordered(input[ids[k-1]]);int greater=0;while(greater<k&&ordered(input[ids[greater]])>threshold)++greater;
                states[row]={threshold,k-greater};ids.resize(k);
                std::sort(ids.begin(),ids.end(),[&](int a,int b){bool ga=ordered(input[a])>threshold,gb=ordered(input[b])>threshold;return ga!=gb?ga:a<b;});
                std::copy(ids.begin(),ids.end(),reference.begin()+size_t(row)*k);
            }
            std::fill(got.begin(),got.end(),-71);check(cudaMemcpyAsync(dx,values.data(),values.size()*4,cudaMemcpyHostToDevice,stream));check(cudaMemcpyAsync(ds,states.data(),states.size()*sizeof(state),cudaMemcpyHostToDevice,stream));check(cudaMemcpyAsync(dy,got.data(),got.size()*4,cudaMemcpyHostToDevice,stream));
            check(cudaGraphLaunch(executable,stream));check(cudaMemcpyAsync(got.data(),dy,got.size()*4,cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
            if(!std::all_of(got.begin(),got.begin()+8,[](int i){return i==-71;})||!std::all_of(got.end()-8,got.end(),[](int i){return i==-71;}))throw std::runtime_error("topk guard overwritten");
            for(size_t i=0;i<reference.size();++i){if(got[i+8]!=reference[i])throw std::runtime_error("deterministic topk selection differs from score/index reference");++exact;}
        }
        check(cudaGraphExecDestroy(executable));check(cudaGraphDestroy(graph));check(cudaFree(dx));check(cudaFree(dy));check(cudaFree(ds));
    }
    check(cudaStreamDestroy(stream));std::printf("240 captured top-k replays; %zu indices exact including threshold ties,masked rows and bounds guards\n",exact);return 0;
}catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
