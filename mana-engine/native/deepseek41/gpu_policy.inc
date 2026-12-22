// Derived from llama.cpp llama-moe-cache.cpp; MIT license in LICENSE.upstream.txt.
struct moe_cache_lru {
    int32_t n_expert = 0;
    int32_t n_slots  = 0;

    std::vector<int32_t *> slot_map; // [n_layer] data of the slot maps, -1 if the expert is not cached
    std::vector<int32_t>   key_of;   // [n_slots] il*n_expert + expert, -1 if empty

    // doubly linked list of the slots, head is the least recently used
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    int32_t head = -1;
    int32_t tail = -1;

    std::vector<uint32_t> seen; // [n_expert]
    uint32_t seen_gen = 0;
    uint64_t clock = 0;
    std::vector<double> reuse;
    std::vector<uint64_t> last;
    bool retained = false;

    int32_t victim(int32_t il) const {
        if (!retained) return head;
        int32_t best = -1;
        double score = 1e100;
        for (int32_t s=0; s<n_slots; ++s) {
            int32_t key = key_of[s];
            if (key < 0) return s;
            if (key/n_expert == il && seen[key%n_expert] == seen_gen) continue;
            double value = reuse[key]/(1.0 + 0.002*(clock-last[key]));
            if (value < score) { score=value; best=s; }
        }
        GGML_ASSERT(best >= 0);
        return best;
    }
    std::vector<int32_t> uniq;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        head = 0;
        tail = n_slots - 1;
        seen.assign(n_expert, 0);
        reuse.assign((size_t)n_layer*n_expert, 0);
        last.assign((size_t)n_layer*n_expert, 0);
        const char * policy = std::getenv("MANA_ENGINE41_GPU_POLICY");
        retained = policy && std::strcmp(policy, "retained") == 0;
    }

    // Prefill copies payload directly, bypassing plan(). The host victim
    // policy needs both directions of the binding, even on a GPU-only run
    // when the slot map is dispatched by the host (e.g. layer splitting).
    void erase_seed_range(int first,int last) {
        GGML_ASSERT(first>=0 && first<=last && last<=n_slots);
        for(int s=first;s<last;++s){
            int key=key_of[s];
            if(key>=0)slot_map[key/n_expert][key%n_expert]=-1;
            key_of[s]=-1;
        }
    }
    void publish_seed(int il,int expert,int s) {
        GGML_ASSERT(s>=0 && s<n_slots && expert>=0 && expert<n_expert && slot_map[il]);
        auto &previous=slot_map[il][expert];
        if(previous>=0)key_of[previous]=-1;
        erase_seed_range(s,s+1);
        previous=s;
        key_of[s]=il*n_expert+expert;
    }

    // move slot s to the tail (most recently used)
    void touch(int32_t s) {
        if (key_of[s] >= 0) {
            int32_t key = key_of[s];
            reuse[key] = std::min(128.0, reuse[key]/(1.0 + 0.002*(clock-last[key])) + 1.0);
            last[key] = clock;
        }
        if (s == tail) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head = next[s];
        }
        prev[next[s]] = prev[s];

        prev[s] = tail;
        next[s] = -1;
        next[tail] = s;
        tail = s;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids in layer il, the misses evict the least recently used experts
    // returns false if the ids select more distinct experts than there are slots
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, std::vector<fill> & fills, size_t & n_hit) {
        ++clock;
        fills.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // hits go to the tail first, so the head can be evicted below
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                touch(slots[e]);
                n_hit++;
            }
        }
        // sorted misses usually get consecutive slots, so the uploads can be merged
        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                continue;
            }
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_of[s] / n_expert][key_of[s] % n_expert] = -1;
            }
            key_of[s] = il*n_expert + e;
            slots[e] = s;
            touch(s);
            fills.push_back({ e, s });
        }
        return true;
    }
};

