#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdint>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

static thread_local char error_text[256];
struct Context {
    int hidden, ffn, maximum;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    float *input = nullptr, *gate = nullptr, *up = nullptr, *output = nullptr;
    void *workspace = nullptr;
};
static int cuda_check(cudaError_t status) {
    if (status == cudaSuccess) return 0;
    std::snprintf(error_text, sizeof(error_text), "%s", cudaGetErrorString(status));
    return int(status);
}
static int blas_check(cublasStatus_t status) {
    if (status == CUBLAS_STATUS_SUCCESS) return 0;
    std::snprintf(error_text, sizeof(error_text), "cuBLAS status %d", int(status));
    return 1000 + int(status);
}
#define CU(x) do { int status = cuda_check(x); if (status) return status; } while (0)
#define BL(x) do { int status = blas_check(x); if (status) return status; } while (0)

__global__ void swiglu(float* gate, const float* up, int count) {
    int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

API const char* mesh_error() { return error_text; }
API int mesh_execution_abi() { return 1; }
API uint64_t mesh_scratch_bytes(int h, int f, int n) {
    return uint64_t(n) * (2ull*h + 2ull*f) * sizeof(float) + 256*1024;
}
API void mesh_destroy(Context* context) {
    if (!context) return;
    cudaSetDevice(0);
    if (context->stream) cudaStreamSynchronize(context->stream);
    if (context->blas) cublasDestroy(context->blas);
    cudaFree(context->input); cudaFree(context->gate); cudaFree(context->up);
    cudaFree(context->output); cudaFree(context->workspace);
    if (context->stream) cudaStreamDestroy(context->stream);
    delete context;
}
API int mesh_create(int h, int f, int n, Context** result) {
    if (h <= 0 || f <= 0 || n <= 0) return -1;
    CU(cudaSetDevice(0));
    auto* context = new Context;
    context->hidden = h; context->ffn = f; context->maximum = n;
    *result = context; // Caller destroys a partially initialized context on error.
    CU(cudaStreamCreateWithFlags(&context->stream, cudaStreamNonBlocking));
    BL(cublasCreate(&context->blas));
    BL(cublasSetStream(context->blas, context->stream));
    BL(cublasSetMathMode(context->blas, CUBLAS_PEDANTIC_MATH));
    CU(cudaMalloc(&context->workspace, 256*1024));
    BL(cublasSetWorkspace(context->blas, context->workspace, 256*1024));
    CU(cudaMalloc(&context->input, size_t(n)*h*sizeof(float)));
    CU(cudaMalloc(&context->gate, size_t(n)*f*sizeof(float)));
    CU(cudaMalloc(&context->up, size_t(n)*f*sizeof(float)));
    CU(cudaMalloc(&context->output, size_t(n)*h*sizeof(float)));
    return 0;
}
API int mesh_upload(const float* source, uint64_t bytes, void** result) {
    CU(cudaSetDevice(0));
    CU(cudaMalloc(result, size_t(bytes)));
    int status = cuda_check(cudaMemcpy(*result, source, size_t(bytes), cudaMemcpyHostToDevice));
    if (status) { cudaFree(*result); *result = nullptr; }
    return status;
}
API int mesh_free(void* weights) {
    CU(cudaSetDevice(0));
    return cuda_check(cudaFree(weights));
}
API int mesh_eval(Context* c, const float* weights, const float* input, int rows, float* output) {
    if (!c || rows <= 0 || rows > c->maximum) return -1;
    CU(cudaSetDevice(0));
    // CU/BL may return after earlier operations have been queued. Fence those
    // consumers on every error path before Python releases its weight lease.
    struct Fence {
        cudaStream_t stream;
        ~Fence() { if (stream) cudaStreamSynchronize(stream); }
    } fence{c->stream};
    const int h = c->hidden, f = c->ffn;
    const float alpha = 1.0f, beta = 0.0f;
    CU(cudaMemcpyAsync(c->input, input, size_t(rows)*h*4, cudaMemcpyHostToDevice, c->stream));
    BL(cublasSgemm(c->blas, CUBLAS_OP_T, CUBLAS_OP_N, f, rows, h,
        &alpha, weights, h, c->input, h, &beta, c->gate, f));
    BL(cublasSgemm(c->blas, CUBLAS_OP_T, CUBLAS_OP_N, f, rows, h,
        &alpha, weights + size_t(h)*f, h, c->input, h, &beta, c->up, f));
    swiglu<<<(rows*f+255)/256, 256, 0, c->stream>>>(c->gate, c->up, rows*f);
    CU(cudaGetLastError());
    BL(cublasSgemm(c->blas, CUBLAS_OP_T, CUBLAS_OP_N, h, rows, f,
        &alpha, weights + 2*size_t(h)*f, f, c->gate, f, &beta, c->output, h));
    CU(cudaMemcpyAsync(output, c->output, size_t(rows)*h*4, cudaMemcpyDeviceToHost, c->stream));
    const int status = cuda_check(cudaStreamSynchronize(c->stream));
    fence.stream = nullptr;
    return status;
}
