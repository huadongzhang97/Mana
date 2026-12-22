#include <cuda_runtime.h>
#include <stdint.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
__global__ void store_latent(uint16_t* bank,const uint16_t* values,int64_t count,int64_t offset){
    for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=int64_t(gridDim.x)*blockDim.x)
        bank[offset+i]=values[i];
}
__global__ void gather_latent(const uint16_t* bank,const int64_t* rows,uint16_t* out,
                             int count,int width,int capacity){
    int row=blockIdx.x;
    int64_t source=rows[row];
    for(int col=threadIdx.x;col<width;col+=blockDim.x)
        out[int64_t(row)*width+col]=(source>=0&&source<capacity)?bank[source*width+col]:0;
}
API int glm_latent_store(void* host,const void* values,int pos,int rows,int width,int capacity,void* stream){
    if(!host||!values||pos<0||rows<=0||width<=0||pos>capacity-rows)return -1;
    void* mapped=nullptr;auto err=cudaHostGetDevicePointer(&mapped,host,0);if(err!=cudaSuccess)return int(err);
    int64_t count=int64_t(rows)*width;
    store_latent<<<int((count+255)/256),256,0,(cudaStream_t)stream>>>((uint16_t*)mapped,(const uint16_t*)values,count,int64_t(pos)*width);
    return int(cudaGetLastError());
}
API int glm_latent_gather(const void* host,const void* indices,void* out,int rows,int width,int capacity,void* stream){
    if(!host||!indices||!out||rows<=0||width<=0||capacity<=0)return -1;
    void* mapped=nullptr;auto err=cudaHostGetDevicePointer(&mapped,(void*)host,0);if(err!=cudaSuccess)return int(err);
    gather_latent<<<rows,256,0,(cudaStream_t)stream>>>((const uint16_t*)mapped,(const int64_t*)indices,(uint16_t*)out,rows,width,capacity);
    return int(cudaGetLastError());
}
