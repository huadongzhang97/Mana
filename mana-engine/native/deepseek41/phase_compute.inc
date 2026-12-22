// Synchronized phase boundary only: KV, output tensors and expert banks survive.
size_t llama_context::mana_engine_phase_compute(uint32_t tokens) {
    if (!tokens || tokens > cparams.n_ubatch || cparams.pipeline_parallel || opt_ctx)
        throw std::runtime_error("invalid phase compute reservation");
    synchronize();
    if(tokens<=6 && moe_cache)moe_cache->prepare_execution(1);
    size_t before=0;
    for (auto b:backend_ptrs) if(ggml_backend_dev_type(ggml_backend_get_device(b))==GGML_BACKEND_DEVICE_TYPE_GPU)
        before+=ggml_backend_sched_get_buffer_size(sched.get(),b);
    const auto original=cparams.n_ubatch;cparams.n_ubatch=tokens;sched_need_reserve=true;
    try { sched_reserve(); } catch(...) { cparams.n_ubatch=original;throw; }
    cparams.n_ubatch=original;
    size_t after=0;
    for (auto b:backend_ptrs) if(ggml_backend_dev_type(ggml_backend_get_device(b))==GGML_BACKEND_DEVICE_TYPE_GPU)
        after+=ggml_backend_sched_get_buffer_size(sched.get(),b);
    return before>after?before-after:0;
}
