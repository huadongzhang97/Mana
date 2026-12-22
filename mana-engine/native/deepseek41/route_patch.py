def cache(s):
    def change(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    change("        moe_cache_lru lru;", "        moe_cache_lru lru;\n        bool device_active=false; bool device_map_stale=false;")
    change("        const group & g = groups[layers[b.il].ig];", "        group & g = groups[layers[b.il].ig];")
    change("        // large batches only read the cache,", """        if (g.device_active && g.device_map_stale) {
            ggml_backend_synchronize(backend);
            if(!mana_engine41::device_route_export(g.banks[0],g.layers,g.lru.slot_map,g.lru.n_expert))return 0;
            g.device_map_stale=false;
        }
        // large batches only read the cache,""")
    change("        ggml_tensor * bank = g.banks[b.ip];", "        ggml_tensor * bank = g.banks[b.ip];\n        mana_engine41::verify_prefill_cache(backend,w,bank,e,n,slots);")
    change("        stats_copy.bytes += ggml_nbytes(src_view);", "        stats_copy.bytes += ggml_nbytes(src_view);\n        mana_engine41::record_prefill_cache(ggml_nbytes(src_view));")
    change("        ids.resize(ggml_nelements(sel));", """        std::vector<std::vector<ggml_tensor*>> host_weights;
        for(int lidx:g.layers)host_weights.push_back(layers[lidx].experts);
        int local_layer=(int)(std::find(g.layers.begin(),g.layers.end(),il)-g.layers.begin());
        const ggml_tensor * device_activation=nullptr;
        if(mana_engine41::hybrid_quota())for(int i=0;i<n_nodes;++i){auto*n=ggml_graph_node(graph,i);
            if(n->op==GGML_OP_MUL_MAT_ID && n->src[0]==bindings.at(l.experts[1]).cached){device_activation=n->src[1];break;}}
        if(mana_engine41::device_route(backend,host_weights,g.banks,g.n_slots,local_layer,sel,dst,device_activation)){
            g.device_active=true;g.device_map_stale=true;return true;
        }
        if(g.device_active){
            ggml_backend_synchronize(backend);
            mana_engine41::device_route_drop(g.banks[0]);
            auto maps=g.lru.slot_map;
            g.lru.init((int)layers.size(),g.lru.n_expert,g.n_slots);
            g.lru.slot_map=maps;
            for(auto*m:maps)if(m)std::fill(m,m+g.lru.n_expert,-1);
            g.device_active=false;
        }
        ids.resize(ggml_nelements(sel));""")
    return s
