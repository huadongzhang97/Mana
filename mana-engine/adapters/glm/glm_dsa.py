"""Bounded GLM sparse prefill: reuse selected KV expansion across nearby queries.

Pool compression and chronological sparse selection retain the adapter's
rounding. No persistent expanded KV or approximate sparse selection is used.
"""


def prefill_attention(model, state, query, iq, ik, gate, head_weights, ape,
                      prefix, expanded):
    t, c = model.torch, model.config
    layer = int(prefix.split('.')[-2])
    pool, start, count = model.pool_size, model.position, query.shape[0]
    heads, qdim, vdim = (int(c[k]) for k in
                         ('num_attention_heads', 'qk_nope_head_dim', 'v_head_dim'))
    selected = []
    # Pool boundaries are causal. Never expose a future completed pool when
    # selecting rows for an earlier query in this chunk.
    for offset in range(count):
        pos = start + offset
        slot = pos % pool
        state['keys'][slot].copy_(ik[offset])
        state['gates'][slot].copy_(gate[offset])
        if slot == pool - 1:
            probs = (state['gates'].float() + ape).softmax(0).to(query.dtype)
            state['pooled'][pos // pool].copy_((probs * state['keys']).sum(0))
        if getattr(model,'verify_state',None) is not None and offset==0:
            for name in ('keys','gates'):model.verify_state.save(layer,name,state[name])
        selected.append(model._index_rows(iq[offset], head_weights[offset], state, pos + 1))
    result = []
    # Four consecutive queries share most selected pools. Unique expansion is
    # bounded by the existing workspace; size the group for the worst-case
    # disjoint selections, not the usual high-overlap case.
    row_bytes = heads * (qdim + vdim) * query.element_size()
    maximum = min(start + count, int(c['index_topk']) + pool - 1)
    from mana_engine.adapters.glm.glm_flash import workspace_bytes
    base = workspace_bytes(c, count, model.context, True,
                           element_bytes=query.element_size())
    spare = max(0, model.workspace_limit - base)
    batch = min(4, max(1, 1 + spare // max(1, 2 * row_bytes * maximum)))
    if expanded is not None:
        expanded_base = workspace_bytes(c, count, model.context, True,
            expanded_rows=expanded.shape[0], element_bytes=query.element_size())
        batch = min(4, max(1, 1 + max(0, model.workspace_limit-expanded_base)
                          // max(1, row_bytes*maximum)))
    host_rows=None
    use_reuse=expanded is None and batch>1
    if use_reuse:
        sample=selected[:batch]
        # Sample one group before paying CPU union/transfer overhead for a
        # complete block. Weak overlap retains the original per-query GEMM.
        if query.is_cuda:
            import numpy as np
            sample_host=t.cat(sample).cpu().numpy()
            use_reuse=len(np.unique(sample_host))*5 < len(sample_host)*2
            if use_reuse:
                host_rows=t.cat(selected).cpu().numpy()
                boundaries=[0]
                for rows in selected:boundaries.append(boundaries[-1]+rows.numel())
        else:
            use_reuse=t.unique(t.cat(sample)).numel()*5 < sum(row.numel() for row in sample)*2
    if expanded is None and not use_reuse:batch=1
    for begin in range(0, count, batch):
        rows = selected[begin:begin + batch]
        if expanded is None:
            if not use_reuse:
                union=inverse=None;use_union=False
            elif host_rows is None:
                union, inverse = t.unique(t.cat(rows), sorted=True, return_inverse=True)
                use_union = union.numel()*5 < sum(row.numel() for row in rows)*2
            else:
                union_host,inverse_host=np.unique(host_rows[boundaries[begin]:boundaries[begin+len(rows)]],return_inverse=True)
                use_union=len(union_host)*5 < sum(row.numel() for row in rows)*2
                union=t.from_numpy(union_host).to(query.device) if use_union else None
                inverse=t.from_numpy(inverse_host).to(query.device) if use_union else None
            shared = (model.store.linear(model._latent_read(state['latent'], union),
                                        prefix + '.kv_b_proj').reshape(-1, heads, qdim + vdim)
                      if use_union else None)
            cursor = 0
        # Keep each query's original GEMV/reduction shape. Batched strided
        # BMM materializes huge transposes and was slower at long prefixes.
        for index, chosen in enumerate(rows):
            n = chosen.numel()
            source = inverse[cursor:cursor+n] if expanded is None and use_union else chosen
            kv=(model.store.linear(model._latent_read(state['latent'],chosen),prefix+'.kv_b_proj').reshape(-1,heads,qdim+vdim)
                if expanded is None and shared is None else (shared if expanded is None else expanded).index_select(0,source))
            key,value=kv.split((qdim,vdim),dim=-1)
            scores=t.einsum('hd,shd->hs',query[begin+index],key)*(qdim**-.5)
            weights=scores.float().softmax(-1).to(query.dtype)
            result.append(t.einsum('hs,shd->hd',weights,value).unsqueeze(0))
            if expanded is None:cursor+=n
            del kv,key,value,scores,weights
        if expanded is None:
            del shared, union, inverse
    return t.cat(result)
