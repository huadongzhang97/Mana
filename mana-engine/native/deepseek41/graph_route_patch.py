# GPU-resident routing as a captured custom graph operation.
def change(s,a,b):
    if s.count(a)!=1:raise RuntimeError('graph route patch anchor: '+a[:100])
    return s.replace(a,b)

def cache(s):
    s='#include "device_route.h"\n'+s
    s=change(s,'        ggml_tensor * slot_map = nullptr;', '        ggml_tensor * graph_map = nullptr;\n        mana_engine41_graph_route route;\n        ggml_tensor * slot_map = nullptr;')
    s=change(s,'n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());','n_tensors[g.id] += g.ref.size()*(1 + g.layers.size()) + g.layers.size();')
    s=change(s,'                l.slot_map = ggml_new_tensor_2d(','''                l.graph_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.graph_map,"mana_engine41.route_map.%d",il);
                l.graph_map->extra=&l.route;
                l.slot_map = ggml_new_tensor_2d(''')
    s=change(s,'ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {','ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) {')
    a=s.index('    ggml_tensor * get_slot_map(');b=s.index('    ggml_tensor * get_experts(',a)
    block=s[a:b].replace('const layer & l = layers[il];','layer & l = layers[il];')
    block=change(block,'        return l.slot_map;', '        return graph_ready && n_tokens<=prepared_tokens ? l.graph_map : l.slot_map;')
    s=s[:a]+block+s[b:]
    s=change(s,'    std::vector<int32_t> ids;', '    bool graph_ready=false;\n    int64_t prepared_tokens=0;\n    uint64_t prepared_epoch=0;\n    std::vector<int32_t> ids;')
    method="""    void prepare_execution(int64_t n_tokens){
        uint64_t epoch=mana_engine41::graph_route_epoch();
        if(graph_ready && n_tokens==prepared_tokens && prepared_epoch==epoch)return;
        graph_ready=false;
        if(n_tokens<1||n_tokens>(mana_engine41::hybrid_batch_enabled()?6:1)||!mana_engine41::graph_route_enabled())return;
        for(const auto&l:layers)if(l.ig<0||groups[l.ig].n_slots<n_expert_used*n_tokens)return;
        for(auto&g:groups){
            std::vector<std::vector<ggml_tensor*>> weights;
            for(int il:g.layers)weights.push_back(layers[il].experts);
            for(size_t i=0;i<g.layers.size();++i){int il=g.layers[i];
                if(!mana_engine41::prepare_graph_route(layers[il].route,backend(il),weights,g.banks,g.n_slots,(int)i))return;
            }
            g.device_active=true;g.device_map_stale=true;
        }
        prepared_epoch=mana_engine41::graph_route_epoch();prepared_tokens=n_tokens;graph_ready=true;
    }

"""
    s=change(s,'    ggml_tensor * get_experts(',method+'    ggml_tensor * get_experts(')
    s+='\nvoid llama_moe_cache::prepare_execution(int64_t n_tokens){pimpl->prepare_execution(n_tokens);}\nuint64_t llama_moe_cache::graph_route_epoch() const{return mana_engine41::graph_route_epoch() | (pimpl->graph_ready ? (1ull<<63):0);}\n'
    return s


def graph(s):
    s=change(s,'build_moe_cache_slots(selected_experts, up_exps, gate_exps, down_exps, gate_up_exps, il);','build_moe_cache_slots(selected_experts, up_exps, gate_exps, down_exps, gate_up_exps, il, cur);')
    a=s.index('ggml_tensor * llm_graph_context::build_moe_cache_slots(');b=s.index('// input embeddings',a)
    block=change(s[a:b],'int   il) const {','int   il, ggml_tensor * activation) const {')
    block=change(block,'    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]', '''    ggml_tensor * slots;
    if(std::strncmp(slot_map->name,"mana_engine41.route_map.",sizeof("mana_engine41.route_map.")-1)==0){
        slots=ggml_new_tensor_2d(ctx0,GGML_TYPE_I32,1,ggml_nelements(ids));
        slots->op=GGML_OP_MAP_CUSTOM3;
        slots->src[0]=slot_map;slots->src[1]=ids;slots->src[2]=activation;
    }else slots=ggml_get_rows(ctx0,slot_map,ids);''')
    return s[:a]+block+s[b:]

def graph_header(s):
    anchor='    const llama_moe_cache        * moe_cache;'
    assert s.count(anchor)==2
    s=s.replace(anchor,anchor+'\n    uint64_t mana_engine_route_epoch = 0;',1)
    s=change(s,'    bool allow_reuse(const llm_graph_params & other) const {','    bool allow_reuse(const llm_graph_params & other) const {\n        if(mana_engine_route_epoch!=other.mana_engine_route_epoch)return false;')
    a=s.index('    ggml_tensor * build_moe_cache_slots(');b=s.index('    //',a)
    block=change(s[a:b],'int   il) const;','int   il, ggml_tensor * activation) const;')
    return s[:a]+block+s[b:]

def context(s):
    s=change(s,'    // the new graph parameters', '    if(moe_cache)moe_cache->prepare_execution(ubatch.n_tokens);\n\n    // the new graph parameters')
    return change(s,'        /*.moe_cache   =*/ moe_cache.get(),','        /*.moe_cache   =*/ moe_cache.get(),\n        /*.mana_engine_route_epoch =*/ moe_cache ? moe_cache->graph_route_epoch() : 0,')

def cache_header(s):
    return change(s,'    ggml_tensor * get_slot_map(', '    void prepare_execution(int64_t n_tokens);\n    uint64_t graph_route_epoch() const;\n    ggml_tensor * get_slot_map(')

def cuda(s):
    s='#include "device_route.h"\n#include "row_audit.h"\n'+s
    s=change(s,'                    i += nodes_to_skip;\n                    continue;', '                    i += nodes_to_skip;\n                    mana_engine41_row_node(cgraph->nodes[i],cuda_ctx->stream());\n                    continue;')
    s=change(s,'                GGML_ASSERT(ok);\n\n                if (!is_concurrent_event_active)', '                GGML_ASSERT(ok);\n                mana_engine41_row_node(node,cuda_ctx->stream());\n\n                if (!is_concurrent_event_active)')
    s=change(s,'    switch (dst->op) {','    if(mana_engine41_graph_route_node(dst)){mana_engine41_graph_route_execute(dst);return true;}\n    switch (dst->op) {')
    anchor='        case GGML_OP_OUT_PROD:\n            return op->type == GGML_TYPE_F32'
    s=change(s,anchor,'        case GGML_OP_MAP_CUSTOM3:\n            return mana_engine41_graph_route_node(op);\n'+anchor)
    s=change(s,'    graph_key = ggml_cuda_graph_get_key(cgraph);', '''    if(cuda_ctx->mana_engine_route_epoch!=mana_engine41_device_epoch()){
        cuda_ctx->cuda_graphs.clear();
        cuda_ctx->mana_engine_route_epoch=mana_engine41_device_epoch();
    }
    graph_key = ggml_cuda_graph_get_key(cgraph);''')
    return s

def cuda_header(s):
    return change(s,'    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;', '    uint64_t mana_engine_route_epoch=0;\n    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;')
