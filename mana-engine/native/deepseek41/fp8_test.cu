#include <cstring>
#include "ggml-cuda/common.cuh"
#include "ggml-cpu.h"
#include "mana_engine_fp8.h"
#include "mana_engine_fp8.cuh"
#include <vector>
#include <cstdio>
#include <cmath>
#include <stdexcept>
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__global__ void dot(const uint8_t*w,const block_q8_1*a,float*out){int b=blockIdx.x,l=threadIdx.x;out[b*32+l]=mana_engine_vec_dot_fp8_q8_1(w,a+4*b,b,l);}
// Check both lanes, including signed zero, subnormals, and the NaN encodings.
__global__ void check_fp8_pairs(unsigned int *errors) {
    unsigned int pair = blockIdx.x * blockDim.x + threadIdx.x;
    float2 decoded = mana_engine_unpack_scaled_pair(pair);
    float scaled[2] = {decoded.x * 256.0f, decoded.y * 256.0f};
    for (int lane = 0; lane < 2; ++lane) {
        float expected = mana_engine_e4m3_gpu(static_cast<uint8_t>(pair >> (8 * lane)));
        if (isnan(expected) ? !isnan(scaled[lane]) :
                __float_as_uint(scaled[lane]) != __float_as_uint(expected)) {
            atomicAdd(errors, 1u);
        }
    }
}
int main(){try{
 unsigned int *device_errors, errors;
 ck(cudaMalloc(&device_errors,sizeof(errors)));ck(cudaMemset(device_errors,0,sizeof(errors)));
 check_fp8_pairs<<<256,256>>>(device_errors);ck(cudaGetLastError());
 ck(cudaMemcpy(&errors,device_errors,sizeof(errors),cudaMemcpyDeviceToHost));ck(cudaFree(device_errors));
 if(errors)throw std::runtime_error("packed FP8 conversion mismatch");

 constexpr int blocks=31,n=blocks*128;std::vector<uint8_t>w(blocks*130);std::vector<float>ref(n),actual(n),partials(blocks*32);std::vector<block_q8_1>a(blocks*4);std::vector<uint8_t>cpu_a(blocks*4*34);
 for(int b=0;b<blocks;++b){uint16_t scale=uint16_t(0x3a11+b*11);std::memcpy(w.data()+b*130+128,&scale,2);for(int i=0;i<128;++i){unsigned q=(b*128+i)%256;if((q&127)==127)q--;w[b*130+i]=q;}}
 if(!mana_engine_validate_fp8(w.data(),w.size()))throw std::runtime_error("valid FP8 rejected");
 mana_engine_dequant_fp8(w.data(),ref.data(),n);
 double expected=0;
 for(int b=0;b<blocks*4;++b){float d=.003f+float(b%9)*.0002f;ggml_fp16_t h=ggml_fp32_to_fp16(d);std::memcpy(&a[b],&h,2);std::memcpy(cpu_a.data()+b*34,&h,2);for(int i=0;i<32;++i){int8_t q=int8_t((b*17+i*3)%255-127);a[b].qs[i]=q;std::memcpy(cpu_a.data()+b*34+2+i,&q,1);expected+=double(ref[b*32+i])*ggml_fp16_to_fp32(h)*q;}}
 float cpu=0;mana_engine_vec_dot_fp8_q8_0(n,&cpu,0,w.data(),0,cpu_a.data(),0,1);
 uint8_t*dw;block_q8_1*da;float*dv,*dp;ck(cudaMalloc(&dw,w.size()));ck(cudaMalloc(&da,a.size()*sizeof(block_q8_1)));ck(cudaMalloc(&dv,n*4));ck(cudaMalloc(&dp,partials.size()*4));
 ck(cudaMemcpy(dw,w.data(),w.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(da,a.data(),a.size()*sizeof(block_q8_1),cudaMemcpyHostToDevice));
 mana_engine_dequant_fp8_cuda(dw,dv,n,0);dot<<<blocks,32>>>(dw,da,dp);ck(cudaGetLastError());ck(cudaDeviceSynchronize());ck(cudaMemcpy(actual.data(),dv,n*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(partials.data(),dp,partials.size()*4,cudaMemcpyDeviceToHost));
 double gpu=0;for(float x:partials)gpu+=x;for(int i=0;i<n;++i)if(actual[i]!=ref[i])throw std::runtime_error("CPU/GPU dequant mismatch");
 double denom=std::max(1.,std::abs(expected));if(std::abs(cpu-expected)/denom>2e-6||std::abs(gpu-expected)/denom>2e-6)throw std::runtime_error("FP8 dot mismatch");
 w[0]=127;if(mana_engine_validate_fp8(w.data(),w.size()))throw std::runtime_error("NaN accepted");w[0]=0;w[128]=w[129]=0;if(mana_engine_validate_fp8(w.data(),w.size()))throw std::runtime_error("zero scale accepted");
 std::printf("FP8_VERIFIED values=%d dequant=exact cpu_rel=%.9g gpu_rel=%.9g\n",n,std::abs(cpu-expected)/denom,std::abs(gpu-expected)/denom);
 ck(cudaFree(dw));ck(cudaFree(da));ck(cudaFree(dv));ck(cudaFree(dp));return 0;
 }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
