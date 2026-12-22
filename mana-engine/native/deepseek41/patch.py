"""Reproducible MANA_ENGINE overlay on the pinned V4.1 native graph executor."""
from pathlib import Path
import zipfile

REVISION = 'b72050d03ae14bb3cb5138ecefab3f3f65157d31'
ARCHIVE_SHA256 = '32a9710dd7ee8eb47041aee88c383e290f8176e2a2b5d13189abfa18b93bf443'


def apply(source, archive):
    source, archive = Path(source), Path(archive)
    z = zipfile.ZipFile(archive)
    originals = {}
    def original(name):
        if name not in originals:
            originals[name] = z.read('llama.cpp-'+REVISION+'/'+name).decode('utf-8')
        return originals[name]
    def write(name,text):
        if (source/name).exists() and (source/name).read_text(encoding='utf-8')==text:return
        with (source/name).open('w',encoding='utf-8',newline='\n') as f:
            f.write(text)
    def change(text,old,new,count=1):
        if text.count(old)!=count:
            raise RuntimeError('pinned source anchor mismatch: '+old[:90])
        return text.replace(old,new)

    # Grouped traversal adds a scoped metadata-only cache rewind.
    # Reset this source too, so consecutive builds apply the patch once.
    write('src/llama-kv-cache-dsv4.cpp',original('src/llama-kv-cache-dsv4.cpp'))
    for name in ('qwen4exp','deepseek4','glm5-next','minimax-m2','mimo2','openai-moe'):
        f='src/models/'+name+'.cpp';write(f,original(f))
    f='src/llama-vocab.cpp';s=original(f)
    s=change(s,'tokenizer_pre == "qwen35") {','tokenizer_pre == "qwen35" || tokenizer_pre == "qwen4") {\n                ignore_merges = tokenizer_pre == "qwen4";')
    write(f,s)
    f='src/llama-model-loader.cpp';s=original(f)
    s='#include "qwen4_views.h"\n#include "pager.h"\n'+s
    s=change(s,'    n_tensors = weights_map.size();','    qwen4_projection_views(*this);\n    n_tensors = weights_map.size();')
    s=change(s,'if (flags & TENSOR_READ_LAZY) {','if ((flags & TENSOR_READ_LAZY) || mana_engine41::lazy_expert(tn.str())) {')
    write(f,s)
    # Managed host tensors are supplied by the pager. After dense uploads,
    # retire their unneeded file mappings while preserving tensor addresses.
    f='src/llama-mmap.h';s=original(f)
    s=change(s,'    void unmap_fragment(size_t first, size_t last);','    void unmap_fragment(size_t first, size_t last);\n    bool reserve_metadata();')
    write(f,s)
    f='src/llama-mmap.cpp';s=original(f)
    s=change(s,'    std::vector<std::pair<size_t, size_t>> mapped_fragments;', '    bool address_only = false;\n    std::vector<std::pair<size_t, size_t>> mapped_fragments;')
    s=change(s,'    HANDLE hMapping = nullptr;', '    HANDLE hMapping = nullptr;\n    bool address_only = false;')
    s=change(s,'    ~impl() {\n        if (hMapping) {','    ~impl() {\n        if (address_only) { VirtualFree(addr,0,MEM_RELEASE); return; }\n        if (hMapping) {')
    s += """
bool llama_mmap::reserve_metadata() {
#ifdef _WIN32
    if(pimpl->address_only) return false;
    void* original=pimpl->addr;
    if(!UnmapViewOfFile(original)) throw std::runtime_error("managed view detachment failed");
    pimpl->addr=nullptr;
    if(!CloseHandle(pimpl->hMapping)) throw std::runtime_error("managed mapping close failed");
    pimpl->hMapping=nullptr;
    pimpl->addr=VirtualAlloc(original,pimpl->size,MEM_RESERVE,PAGE_NOACCESS);
    if(pimpl->addr!=original) { if(pimpl->addr)VirtualFree(pimpl->addr,0,MEM_RELEASE); pimpl->addr=nullptr; throw std::runtime_error("managed metadata address reservation failed"); }
    pimpl->address_only=true;
    return true;
#elif defined(__linux__)
    if (pimpl->address_only) return false;
    // Earlier partial unmaps may leave holes now owned by other allocations.
    // Replace only extents still owned by this mapping.
    for (const auto &part : pimpl->mapped_fragments) {
        void *start = static_cast<char *>(pimpl->addr) + part.first;
        size_t len = part.second - part.first;
        if (len && mmap(start, len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED)
            throw std::runtime_error("managed metadata address reservation failed");
    }
    pimpl->address_only = true;
    return true;
#else
    return false;
#endif
}
"""
    write(f,s)
    f='src/llama-model.cpp';s='#include "pager.h"\n'+original(f)
    s=change(s,'    load_tensors_hadamard();\n\n    return true;',"""    load_tensors_hadamard();
#if defined(_WIN32) || defined(__linux__)
    const char*detach=std::getenv("MANA_ENGINE_MANAGED_UNMAP");
    if (arch==LLM_ARCH_DEEPSEEK41 && mana_engine41::metadata_detach_allowed() && detach && std::atoi(detach)>0 && !use_mlock) {
        // All dense copies are complete. Detach only shards whose remaining
        // host tensors are supplied by the managed pager. Nonmanaged CPU data
        // retains its real mapping. Inaccessible address reservations preserve
        // tensor metadata and make an accidental unmediated read fail closed.
        for(auto&mapping:pimpl->mappings) {
            uintptr_t begin=(uintptr_t)mapping->addr(),end=begin+mapping->size();
            size_t managed=0;bool other=false;
            for(const auto&item:tensors_by_name) {
                const auto*t=item.second;
                if(!t->buffer||!ggml_backend_buffer_is_host(t->buffer))continue;
                uintptr_t ptr=(uintptr_t)t->data;if(ptr<begin||ptr>=end)continue;
                const char*hg=std::getenv("LLAMA_DSV41_HOST_GATHER");\n                bool gather=!(hg&&std::atoi(hg)==0);\n                if(mana_engine41::managed_payload(t) && (std::string(t->name)!="per_layer_token_embd.weight" || gather))++managed;else other=true;
            }
            if(managed&&!other&&mapping->reserve_metadata()) {
                mana_engine41::record_metadata_reservation(mapping->size(),managed);
                LLAMA_LOG_INFO("MANA_ENGINE: detached managed shard, %zu host tensors, %zu bytes reserved\\n",managed,mapping->size());
            }
        }
    }
#endif
    return true;""")
    write(f,s)
    f='src/llama-graph.cpp';s='#include "pager.h"\n'+original(f)
    s=change(s,'void llm_graph_host_get_rows(const ggml_tensor * tab, const int32_t * ids, int64_t n_ids, float * dst) {',
        'void llm_graph_host_get_rows(const ggml_tensor * tab, const int32_t * ids, int64_t n_ids, float * dst) {\n    if (mana_engine41::gather_rows(tab, ids, n_ids, dst)) return;')
    write(f,s)
    f='src/models/deepseek41.cpp';s='#include "pager.h"\n'+original(f)
    s=change(s,'if (model.can_prefetch.count(model.per_layer_tok_embd)) {','if (!mana_engine41::active() && model.can_prefetch.count(model.per_layer_tok_embd)) {')
    write(f,s)
    # The old decode-only key-order experiment is removed. This opt-in fix acts
    # at the radix boundary itself, so equal-score membership is deterministic.
    f='ggml/src/ggml-cuda/top-k.cu';s=original(f)
    s=change(s,'static void top_k_radix_cuda(', '#include "stable_topk.h"\n\nstatic void top_k_radix_cuda(')
    s=change(s,'        top_k_radix_reset_counters\n', '''        if(mana_engine41_stable_topk_enabled()){
            mana_engine41_stable_radix_gather<BLOCK_SIZE><<<iter_nrows,BLOCK_SIZE,0,stream>>>(src,dst,states,ncols,k);
        }else{
        top_k_radix_reset_counters
''')
    s=change(s,'                src, dst, states, ncols, k, blocks_per_row);', '                src, dst, states, ncols, k, blocks_per_row);\n        }')
    write(f,s)
    f='ggml/src/ggml-backend.cpp';s=original(f)
    s=change(s,'    ggml_backend_sched_copy_callback callback_copy;',
        '    bool ordered_copy_callback; // callback guarantees destination-stream ordering and source lifetime\n    ggml_backend_sched_copy_callback callback_copy;')
    s=change(s,'    // wait for the split backend to finish using the input before overwriting it',
        "    // MANA_ENGINE's expert callback queues all destination writes on the same\n    // backend stream, or synchronizes its routing read before host changes.\n    // It may therefore handle this input without a host-wide backend wait.\n    // Unhandled copies and user inputs keep the original scheduler protection.\n    if (sched->ordered_copy_callback && sched->callback_copy != NULL &&\n        ggml_backend_sched_is_host_weight(input) &&\n        sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {\n        return;\n    }\n    // wait for the split backend to finish using the input before overwriting it")
    s=change(s,'    if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&',
        '    if (!sched->ordered_copy_callback && sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&')
    s+='\nextern "C" void mana_engine41_sched_ordered_copy(ggml_backend_sched_t sched, bool enabled) { sched->ordered_copy_callback = enabled; }\n'
    write(f,s)

    f='src/llama-context.cpp';s='#include "pager.h"\nextern "C" void mana_engine41_sched_ordered_copy(ggml_backend_sched_t, bool);\n'+original(f)
    # Place the declaration after ggml types are included through pager.h.
    s=change(s,'    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);',
        '    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);\n    const char* ordered_copy = std::getenv("MANA_ENGINE41_ORDERED_COPY");\n    mana_engine41_sched_ordered_copy(sched.get(), mana_engine41::active() && ordered_copy && std::atoi(ordered_copy));')
    a=s.index('bool llama_context::sched_copy_experts(');b=s.index('llm_graph_cb llama_context::graph_get_cb()',a)
    block=s[a:b]
    block=change(block,'ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));\n        ggml_backend_synchronize(backend);',
        'mana_engine41::fetch_ids(backend, ids, st.ids_data.data(), st.ids_data.size());\n        mana_engine41::release_uploads();')
    block=change(block,'ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);',
        'mana_engine41::upload(backend, src, dst, next*expert_size, (e - next)*expert_size, next*expert_size);')
    block=change(block,'ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);',
        'mana_engine41::upload(backend, src, dst, offset, size, offset);')
    s=s[:a]+block+s[b:];write(f,s)
    f='src/llama-moe-cache.cpp';s='#include "pager.h"\n#include <cmath>\n#include <cstdlib>\n#include <cstring>\n'+original(f)
    a=s.index('struct moe_cache_lru {');b=s.index('// gate, up, down',a)
    s=s[:a]+'#include \"gpu_policy.inc\"\n\n'+s[b:]
    s=change(s,'        size_t n_hit = 0;','        mana_engine41::release_uploads();\n        size_t n_hit = 0;')
    s=change(s,'        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));\n        ggml_backend_synchronize(backend);',
        '        mana_engine41::fetch_ids(backend, sel, ids.data(), ids.size());')
    s=change(s,'        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together',
        '''        std::vector<int32_t> missing;
        for (const auto & fill : fills) missing.push_back(fill.expert);
        mana_engine41::prefetch_experts(l.experts, missing);

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together''')
    a=s.index('        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together')
    b=s.index('        stats & st =',a)
    s=s[:a]+'''        std::vector<std::pair<int32_t,int32_t>> selected;
        for (const auto & fill : fills) selected.emplace_back(fill.expert,fill.slot);
        size_t bytes=0;
        for (size_t ip=0;ip<l.experts.size();++ip) {
            mana_engine41::upload_selected(backend,l.experts[ip],g.banks[ip],selected);
            bytes+=fills.size()*l.experts[ip]->nb[2];
        }

'''+s[b:]
    s=change(s,'        st.bytes  += bytes;','        st.bytes  += bytes;\n        mana_engine41::record_gpu(n_hit, fills.size(), bytes);')
    s=change(s,'        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts',"""
        const char * batch_env=std::getenv("MANA_ENGINE41_CACHE_BATCH");
        const int working_batch=batch_env?std::max(1,std::min(6,std::atoi(batch_env))):1;
        std::vector<size_t> minimum(devices.size(),0);
        if(working_batch>1)for(const group&g:groups){
            int need=std::min<int>(g.layers.size()*g.ref[0]->ne[2],working_batch*n_expert_used);
            minimum[g.id]+=alloc_size(g,need+1);
        }
        // Reserve the verification working set of every quantization group first.
        // This prevents a small mixed-precision group from falling back to streaming.
        // If the budget cannot fit it, preserve the bounded single-token policy.
        """)
    s=change(s,'            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);',"""
            const size_t device_budget=(size_t)((double)size*d.split/split_sum);
            const int need=std::min<int>(g.layers.size()*n_expert,working_batch*n_expert_used);
            const bool reserve=working_batch>1 && minimum[g.id]<=device_budget;
            const size_t budget=reserve
                ? alloc_size(g,need+1)+(size_t)((double)(device_budget-minimum[g.id])*g.host_bytes/d.host_bytes)
                : (size_t)((double)device_budget*g.host_bytes/d.host_bytes);
        """)
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import hybrid_patch
    s=hybrid_patch.cache(s)
    import route_patch,graph_route_patch
    s=graph_route_patch.cache(route_patch.cache(s))
    write(f,s)

    f='ggml/include/ggml-cpu.h';s=original(f)
    anchor='    GGML_BACKEND_API void ggml_backend_cpu_set_n_threads'
    at=s.index(anchor)
    s=s[:at]+'''    typedef const void * (*ggml_cpu_expert_acquire_fn)(const struct ggml_tensor *, int64_t, void **);
    typedef void (*ggml_cpu_expert_release_fn)(void *);
    GGML_BACKEND_API void ggml_cpu_set_expert_reader(ggml_cpu_expert_acquire_fn acquire, ggml_cpu_expert_release_fn release);
    GGML_BACKEND_API const void * ggml_cpu_acquire_expert(const struct ggml_tensor * tensor, int64_t expert, void ** handle);
    GGML_BACKEND_API void ggml_cpu_release_expert(void * handle);

'''+s[at:];write(f,s)
    f='ggml/src/ggml-cpu/ggml-cpu.c';s=original(f)
    anchor='// ggml_compute_forward_mul_mat_id\n';at=s.index(anchor)
    s=s[:at]+'''static ggml_cpu_expert_acquire_fn mana_engine_acquire = NULL;
static ggml_cpu_expert_release_fn mana_engine_release = NULL;
void ggml_cpu_set_expert_reader(ggml_cpu_expert_acquire_fn acquire, ggml_cpu_expert_release_fn release) {
    mana_engine_acquire=acquire; mana_engine_release=release;
}
const void * ggml_cpu_acquire_expert(const struct ggml_tensor * t, int64_t e, void ** h) {
    *h=NULL;
    return mana_engine_acquire ? mana_engine_acquire(t,e,h) : (const char *)t->data+e*t->nb[2];
}
void ggml_cpu_release_expert(void * h) { if(h && mana_engine_release) mana_engine_release(h); }

'''+s[at:]
    s=change(s,'        const char * src0_cur = (const char *) src0->data + cur_a * nb02;',
        '        void * expert_handle = NULL;\n        const char * src0_cur = (const char *) ggml_cpu_acquire_expert(src0, cur_a, &expert_handle);')
    s=change(s,'            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);\n        }\n    }\n}\n\n/////////////////////////////////',
        '            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);\n        }\n        ggml_cpu_release_expert(expert_handle);\n    }\n}\n\n/////////////////////////////////')
    write(f,s)
    f='ggml/src/ggml-cpu/tiled/tiled.cpp';s='#include <memory>\n#include "ggml-cpu.h"\n'+original(f)
    s=change(s,'    // MUL_MAT_ID scatters the src1 rows per routed row:',
        '''    void * expert_handle = nullptr;
    src0_cur = (const char *) ggml_cpu_acquire_expert(src0, cur_a, &expert_handle);
    std::unique_ptr<void, decltype(&ggml_cpu_release_expert)> expert_guard(expert_handle, ggml_cpu_release_expert);

    // MUL_MAT_ID scatters the src1 rows per routed row:''')
    write(f,s)
    # Also restore the CUDA files used by the rejected copy-stream experiment.
    for name in ('mmvq.cu','mmq.cu'):
        f='ggml/src/ggml-cuda/'+name;write(f,hybrid_patch.mmvq(original(f)) if name=='mmvq.cu' else hybrid_patch.mmq(original(f)))
    f='src/llama-moe-cache.h';s=original(f)
    write(f,graph_route_patch.cache_header(s))
    f='src/llama-context.h';s=original(f)
    s=s.replace('    void sched_reserve();','    void sched_reserve();\n    size_t mana_engine_phase_compute(uint32_t tokens);')
    write(f,s)
    for name,fn in (
        ('src/llama-graph.cpp',graph_route_patch.graph),
        ('src/llama-context.cpp',graph_route_patch.context),
    ):
        write(name,fn((source/name).read_text(encoding='utf-8')))
    for name,fn in (
        ('src/llama-graph.h',graph_route_patch.graph_header),
        ('ggml/src/ggml-cuda/ggml-cuda.cu',graph_route_patch.cuda),
        ('ggml/src/ggml-cuda/common.cuh',graph_route_patch.cuda_header),
    ):
        write(name,fn(original(name)))
    import prefill_supply_patch
    for name,fn in (
        ('src/llama-moe-cache.h',prefill_supply_patch.cache_header),
        ('src/llama-moe-cache.cpp',prefill_supply_patch.cache),
        ('src/llama-context.cpp',prefill_supply_patch.context),
    ):
        write(name,fn((source/name).read_text(encoding='utf-8')))
    import decode_handoff_patch
    for name,fn in (
        ('src/llama-moe-cache.h',decode_handoff_patch.cache_header),
        ('src/llama-moe-cache.cpp',decode_handoff_patch.cache),
        ('src/llama-context.cpp',decode_handoff_patch.context),
    ):
        write(name,fn((source/name).read_text(encoding='utf-8')))
    import fp8_patch
    fp8_patch.apply(source,original,write)
    # Use the upstream per-sequence state API. The runner takes checkpoints
    # only after a full prefill and always processes a suffix before drafting.
    f = 'common/speculative.cpp'
    before, marker, rest = original(f).partition('struct common_speculative_impl_draft_mtp :')
    mtp, end, after = rest.partition('\n};')
    if not marker or not end:
        raise RuntimeError('pinned MTP driver not found')
    carry = Path(__file__).with_name('mtp_boundary.inc').read_text(encoding='utf-8')
    write(f, before + marker + mtp + '\n' + carry + end + after)
    return list(originals)
