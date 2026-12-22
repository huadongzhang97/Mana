def cache(s):
    s='#include "hybrid.h"\n'+s
    def replace(a,b):
        nonlocal s
        if s.count(a)!=1:raise RuntimeError('hybrid patch anchor '+a[:60])
        s=s.replace(a,b)
    replace('    std::vector<int32_t> ids;', '    std::vector<int32_t> ids;\n    std::vector<int32_t> dispatch_slots;')
    s=s.replace('(n_slots + 1)', '(n_slots + (mana_engine41::hybrid_quota()?2:1))')
    s=s.replace('g.n_slots + 1)', 'g.n_slots + (mana_engine41::hybrid_quota()?2:1))')
    replace('bank->ne[0], bank->ne[1], g.n_slots, bank->nb[1]', 'bank->ne[0], bank->ne[1], g.n_slots+(mana_engine41::hybrid_quota()?1:0), bank->nb[1]')
    replace('        // as weights, the ops', '''        if (!model.hparams.no_alloc && mana_engine41::hybrid_quota()) {
            for (size_t il=0;il<layers.size();++il) if (layers[il].ig>=0 && std::strncmp(layers[il].experts[0]->name,"dspark.",7)!=0)
                mana_engine41::hybrid_layer((int)il,layers[il].experts,model.hparams.swiglu_clamp_exp[il]);
        }
        // as weights, the ops''')
    replace('        size_t n_hit = 0;\n        if (!g.lru.plan(il, ids.data(), ids.size(), fills, n_hit)) {', '''        std::vector<int32_t> cpu_ids, gpu_ids;
        size_t expert_bytes=0;for(auto*w:l.experts)expert_bytes+=w->nb[2];
        int misses=0;for(int e:ids)misses+=g.lru.slot_map[il][e]<0;
        const bool is_target=std::strncmp(l.experts[0]->name,"dspark.",7)!=0;\n        int quota=is_target && ids.size()==(size_t)n_expert_used?mana_engine41::hybrid_selected_quota(il,misses,expert_bytes):0;
        if(mana_engine41::hybrid_automatic()) {
            // Leave higher-ranked misses eligible for GPU admission; their demand
            // tends to repeat. Output/reduction positions remain the original ones.
            for(auto i=ids.rbegin();i!=ids.rend()&&quota>0;++i)if(g.lru.slot_map[il][*i]<0){cpu_ids.push_back(*i);--quota;}
            for(int e:ids)if(std::find(cpu_ids.begin(),cpu_ids.end(),e)==cpu_ids.end())gpu_ids.push_back(e);
        } else for(int e:ids){if(quota>0&&g.lru.slot_map[il][e]<0){cpu_ids.push_back(e);--quota;}else gpu_ids.push_back(e);}
        if(is_target)mana_engine41::hybrid_prepare(il,ids,cpu_ids);
        size_t n_hit = 0;
        if (!g.lru.plan(il, gpu_ids.data(), gpu_ids.size(), fills, n_hit)) {''')
    replace('ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));', '''dispatch_slots.assign((const int32_t*)src->data,(const int32_t*)src->data+ggml_nelements(src));
        for(int e:cpu_ids)dispatch_slots[e]=g.n_slots;
        ggml_backend_tensor_set_async(backend, dst, dispatch_slots.data(), 0, ggml_nbytes(src));''')
    replace('        std::vector<int32_t> missing;', """        if(is_target && mana_engine41::hybrid_quota() && ids.size()==(size_t)n_expert_used) {
            const ggml_tensor * activation=nullptr;
            for(int i=0;i<n_nodes;++i){auto*n=ggml_graph_node(graph,i);
                if(n->op==GGML_OP_MUL_MAT_ID && n->src[0]==bindings.at(l.experts[1]).cached){activation=n->src[1];break;}}
            GGML_ASSERT(activation != nullptr);
            mana_engine41_hybrid_early(backend,il,activation);
        }
        std::vector<int32_t> missing;""")
    replace('        stats & st =', '        mana_engine41::verify_selected(backend,l.experts,g.banks,gpu_ids,g.lru.slot_map[il]);\n        stats & st =')
    return s

def mmvq(s):
    s='''extern "C" void mana_engine41_hybrid_begin(const struct ggml_tensor*,const struct ggml_tensor*,void*);
extern "C" void mana_engine41_hybrid_end(const struct ggml_tensor*,struct ggml_tensor*,void*);
'''+s
    anchor='''    const size_t ts_src0 = ggml_type_size(src0->type);'''
    assert s.count(anchor)==1
    s=s.replace(anchor,'''    if (ids) mana_engine41_hybrid_begin(src0,src1,(void*)stream);
'''+anchor)
    anchor='''        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}'''
    assert s.count(anchor)==1
    s=s.replace(anchor,anchor[:-1]+'''    if (ids) mana_engine41_hybrid_end(src0,dst,(void*)stream);
}''')
    return s


def mmq(s):
    s='''extern "C" void mana_engine41_hybrid_begin(const struct ggml_tensor*,const struct ggml_tensor*,void*);
extern "C" void mana_engine41_hybrid_end(const struct ggml_tensor*,struct ggml_tensor*,void*);
'''+s
    a=s.index('void ggml_cuda_mul_mat_q(');b=s.index('bool ggml_cuda_should_use_mmq(',a)
    block=s[a:b]
    anchor='    cudaStream_t stream = ctx.stream();'
    assert block.count(anchor)==1
    block=block.replace(anchor,anchor+'\n    if(ids)mana_engine41_hybrid_begin(src0,src1,(void*)stream);')
    anchor='    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);\n}'
    assert block.count(anchor)==1
    block=block.replace(anchor,'    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);\n    mana_engine41_hybrid_end(src0,dst,(void*)stream);\n}')
    return s[:a]+block+s[b:]
