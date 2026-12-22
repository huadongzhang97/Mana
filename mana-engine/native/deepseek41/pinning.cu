#include <cuda_runtime_api.h>
#include <cstddef>
extern "C" bool mana_engine41_pin_host(void * pointer,size_t bytes){
    cudaError_t result=cudaHostRegister(pointer,bytes,cudaHostRegisterPortable|cudaHostRegisterReadOnly);
    if(result!=cudaSuccess){cudaGetLastError();return false;}return true;
}
extern "C" void mana_engine41_unpin_host(void * pointer){
    if(cudaHostUnregister(pointer)!=cudaSuccess)cudaGetLastError();
}

#include <cuda_profiler_api.h>
extern "C" void mana_engine41_profiler_toggle(bool start){if(start)cudaProfilerStart();else cudaProfilerStop();}
