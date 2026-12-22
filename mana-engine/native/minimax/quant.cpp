#include "ggml.h"
#include "ggml-cpu.h"
#include <cstring>
#include <vector>
#include <omp.h>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

API void tm_init() { ggml_cpu_init(); }

API int tm_dequant(int type, const void * src, float * dst, int rows, int cols, int threads) {
    if (type < 0 || type >= GGML_TYPE_COUNT || rows <= 0 || cols <= 0 || threads <= 0) return 1;
    auto t = ggml_get_type_traits((ggml_type) type);
    if (cols % t->blck_size || (!t->to_float && type != GGML_TYPE_F32)) return 2;
    size_t stride = ggml_row_size((ggml_type) type, cols);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int r = 0; r < rows; ++r) {
        const char * row = (const char *) src + r * stride;
        if (type == GGML_TYPE_F32) memcpy(dst + r * cols, row, cols * sizeof(float));
        else t->to_float(row, dst + r * cols, cols);
    }
    return 0;
}

// The optional CPU GEMV uses GGML's normal activation quantization.
API int tm_gemv(int type, const void * weights, const float * x, float * y, int rows, int cols, int threads) {
    if (type < 0 || type >= GGML_TYPE_COUNT || rows <= 0 || cols <= 0 || threads <= 0) return 1;
    auto t = ggml_get_type_traits_cpu((ggml_type) type);
    if (!t->vec_dot || cols % ggml_blck_size((ggml_type) type)) return 2;
    auto qt = t->vec_dot_type;
    auto from_float = ggml_get_type_traits_cpu(qt)->from_float;
    std::vector<unsigned char> input(ggml_row_size(qt, cols));
    if (qt == GGML_TYPE_F32) memcpy(input.data(), x, cols * sizeof(float));
    else if (from_float) from_float(x, input.data(), cols);
    else return 3;
    size_t stride = ggml_row_size((ggml_type) type, cols);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int r = 0; r < rows; ++r)
        t->vec_dot(cols, y+r, 0, (const char *) weights+r*stride, 0, input.data(), 0, 1);
    return 0;
}
