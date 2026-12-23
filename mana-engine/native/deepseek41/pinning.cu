#include <cuda_runtime_api.h>
#include "pinning.h"

extern "C" bool mana_engine41_pin_host(void *pointer, size_t bytes, const char **error) {
    // Both pagers allocate writable host buffers. Read-only GPU access is
    // optional and requesting it on unsupported devices fails with CUDA 801.
    int device = 0, read_only = 0;
    cudaError_t result = cudaGetDevice(&device);
    if (result == cudaSuccess)
        result = cudaDeviceGetAttribute(&read_only, cudaDevAttrHostRegisterReadOnlySupported, device);
    if (result == cudaSuccess) {
        unsigned flags = cudaHostRegisterPortable | cudaHostRegisterMapped;
        if (read_only) flags |= cudaHostRegisterReadOnly;
        result = cudaHostRegister(pointer, bytes, flags);
    }
    if (result == cudaSuccess) return true;
    if (error) *error = cudaGetErrorName(result);
    cudaGetLastError();
    return false;
}
extern "C" void mana_engine41_unpin_host(void * pointer){
    if(cudaHostUnregister(pointer)!=cudaSuccess)cudaGetLastError();
}

#include <cuda_profiler_api.h>
extern "C" void mana_engine41_profiler_toggle(bool start){if(start)cudaProfilerStart();else cudaProfilerStop();}
