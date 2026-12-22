    bool get_state(llama_seq_id seq, std::vector<uint8_t> &data) const override {
        if (is_mem_shared || n_mtp_layers != 1 || seq < 0 || size_t(seq) >= pending_h.size()) return false;
        const auto &h = pending_h[seq];
        data.resize(h.size() * sizeof(float));
        std::memcpy(data.data(), h.data(), data.size());
        return true;
    }

    void set_state(llama_seq_id seq, const std::vector<uint8_t> &data) override {
        if (is_mem_shared || n_mtp_layers != 1 || seq < 0 || size_t(seq) >= pending_h.size()) return;
        auto &h = pending_h[seq];
        if (data.empty()) std::fill(h.begin(), h.end(), 0.0f);
        else if (data.size() == h.size() * sizeof(float)) std::memcpy(h.data(), data.data(), data.size());
        else throw std::runtime_error("MTP prefix carry size mismatch");
        // The first suffix process() produces fresh verification rows; begin()
        // resets the greedy draft sampler before the first new proposal.
        verify_h_rows[seq] = 0;
        verify_h[seq].clear();
        i_last[seq] = -1;
    }
