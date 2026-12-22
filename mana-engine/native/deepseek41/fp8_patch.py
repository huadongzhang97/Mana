"""Original block-FP8 storage and arithmetic in the shared native backend."""
def apply(source,original,write):
    def modify(path,fn,reset=True):
        s=original(path) if reset else (source/path).read_text(encoding='utf8')
        write(path,fn(s))
    def replace(s,a,b,count=1):
        if s.count(a)!=count:raise RuntimeError('FP8 source anchor mismatch: '+a[:70])
        return s.replace(a,b)
    modify('ggml/include/ggml.h',lambda s:replace(s,'GGML_TYPE_COUNT   = 44,','GGML_TYPE_MANA_ENGINE_FP8 = 44, // verbatim E4M3 / BF16 block-128 scale\n        GGML_TYPE_COUNT   = 45,'))
    def base(s):
        s='#include "mana_engine_fp8.h"\n'+s
        return replace(s,'    [GGML_TYPE_MXFP8] = {','''    [GGML_TYPE_MANA_ENGINE_FP8] = {
        .type_name = "fp8_block128", .blck_size = 128, .type_size = 130,
        .is_quantized = true, .to_float = mana_engine_dequant_fp8,
    },
    [GGML_TYPE_MXFP8] = {''')
    modify('ggml/src/ggml.c',base)
    def cpu(s):
        s='#include "mana_engine_fp8.h"\n'+s
        return replace(s,'    [GGML_TYPE_MXFP4] = {','''    [GGML_TYPE_MANA_ENGINE_FP8] = {
        .vec_dot = mana_engine_vec_dot_fp8_q8_0, .vec_dot_type = GGML_TYPE_Q8_0, .nrows = 1,
    },
    [GGML_TYPE_MXFP4] = {''')
    modify('ggml/src/ggml-cpu/ggml-cpu.c',cpu,False)
    def validation(s):
        s='#include "mana_engine_fp8.h"\n'+s
        return replace(s,'        case GGML_TYPE_MXFP8:\n            {','        case GGML_TYPE_MANA_ENGINE_FP8: return mana_engine_validate_fp8(data,nbytes);\n        case GGML_TYPE_MXFP8:\n            {')
    modify('ggml/src/ggml-quants.c',validation)
    def traits(s):
        anchor='template<>\nstruct ggml_cuda_type_traits<GGML_TYPE_MXFP4> {'
        return replace(s,anchor,'''template<> struct ggml_cuda_type_traits<GGML_TYPE_MANA_ENGINE_FP8> {
    static constexpr int qk=128,qr=1,qi=32,bs=130;
};
'''+anchor)
    modify('ggml/src/ggml-cuda/common.cuh',traits,False)
    def convert(s):
        s=s.replace('#include "dequantize.cuh"','#include "dequantize.cuh"\n#include "mana_engine_fp8.cuh"')
        return replace(s,'        case GGML_TYPE_MXFP4:\n            return dequantize_row_mxfp4_cuda;','        case GGML_TYPE_MANA_ENGINE_FP8:\n            return mana_engine_dequant_fp8_cuda;\n        case GGML_TYPE_MXFP4:\n            return dequantize_row_mxfp4_cuda;',3)
    modify('ggml/src/ggml-cuda/convert.cu',convert)
    def mmvq(s):
        s=s.replace('#include "vecdotq.cuh"','#include "vecdotq.cuh"\n#include "mana_engine_fp8.cuh"')
        s=replace(s,'        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;','        case GGML_TYPE_MANA_ENGINE_FP8: return mana_engine_vec_dot_fp8_q8_1;\n        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;')
        a=s.index('        case GGML_TYPE_MXFP4:\n            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>')
        b=s.index('        case GGML_TYPE_NVFP4:',a)
        block=s[a:b].replace('GGML_TYPE_MXFP4','GGML_TYPE_MANA_ENGINE_FP8')
        return s[:a]+block+s[a:]
    modify('ggml/src/ggml-cuda/mmvq.cu',mmvq,False)
    def supports(s):
        anchor='                switch (a->type) {\n                    case GGML_TYPE_F32:'
        return replace(s,anchor,'                switch (a->type) {\n                    case GGML_TYPE_MANA_ENGINE_FP8:\n                    case GGML_TYPE_F32:')
    modify('ggml/src/ggml-cuda/ggml-cuda.cu',supports,False)
