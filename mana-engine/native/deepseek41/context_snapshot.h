#pragma once
#include "llama.h"
#include "speculative.h"
#include <array>
#include <cstring>
#include <string>
#include <algorithm>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// The controller owns the shared-memory lifetime. No GPU calls run on the disk thread.
template<class Transfer>
inline bool with_context_mapping(const std::string &name, size_t size, bool save, Transfer transfer) {
    if (name.size() != 37 || name.substr(0,5) != "mana_engine_" ||
        name.find_first_not_of("0123456789abcdef", 5) != std::string::npos || !size) return false;
#ifdef _WIN32
    DWORD access = save ? FILE_MAP_WRITE : FILE_MAP_READ;
    HANDLE handle = OpenFileMappingA(access, FALSE, name.c_str());
    if (!handle) return false;
    void *ptr = MapViewOfFile(handle, access, 0, 0, size);
#else
    int fd = shm_open(("/" + name).c_str(), save ? O_RDWR : O_RDONLY, 0);
    if (fd < 0) return false;
    struct stat st{};
    void *ptr = nullptr;
    if (fstat(fd,&st)==0 && uint64_t(st.st_size)>=size) {
        ptr = mmap(nullptr,size,save ? PROT_READ|PROT_WRITE : PROT_READ,MAP_SHARED,fd,0);
        if (ptr == MAP_FAILED) ptr = nullptr;
    }
#endif
    bool ok = false;
    if (ptr) {
        ok = transfer(static_cast<uint8_t *>(ptr));
#ifdef _WIN32
        UnmapViewOfFile(ptr);
#else
        munmap(ptr,size);
#endif
    }
#ifdef _WIN32
    CloseHandle(handle);
#else
    close(fd);
#endif
    return ok;
}

// The two KV sequences and the hidden row that bridges prefill batches are
// stored in one cache entry. Publication happens only after all three succeed.
struct context_checkpoint {
    llama_context *target, *draft;
    common_speculative *spec;
    size_t tokens;
    std::vector<uint8_t> carry;
    using header = std::array<uint64_t,5>; // format, prefix length, target, draft, carry
    header parts{};
    static constexpr uint64_t format = 0x3150544d564bULL; // KVMTP1

    bool at_boundary() const {
        const auto pos = llama_pos(tokens - 1);
        return llama_memory_seq_pos_max(llama_get_memory(target),0) == pos &&
               (!draft || llama_memory_seq_pos_max(llama_get_memory(draft),0) == pos);
    }
    size_t capture_size() {
        if (!at_boundary()) return 0;
        size_t a = llama_state_seq_get_size(target,0);
        if (!draft) return a;
        size_t b = llama_state_seq_get_size(draft,0);
        if (!a || !b || !common_speculative_get_state(spec,0,carry) || carry.empty()) return 0;
        parts = {format,tokens,a,b,carry.size()};
        return sizeof(parts) + a + b + carry.size();
    }
    bool transfer(const std::string &name, size_t size, bool save) {
        return with_context_mapping(name,size,save,[&](uint8_t *p) {
            auto sequence = [save](llama_context *ctx, uint8_t *buf, size_t n) {
                return n == (save ? llama_state_seq_get_data(ctx,buf,n,0)
                                  : llama_state_seq_set_data(ctx,buf,n,0));
            };
            if (!draft) return sequence(target,p,size) && at_boundary();
            if (size <= sizeof(parts)) return false;
            if (save) std::memcpy(p,parts.data(),sizeof(parts));
            else std::memcpy(parts.data(),p,sizeof(parts));
            const size_t payload = size-sizeof(parts);
            const auto a=parts[2], b=parts[3], h=parts[4];
            const auto row_bytes = size_t(llama_model_n_embd_out(llama_get_model(draft)))*sizeof(float);
            if (parts[0]!=format || parts[1]!=tokens || !a || a>=payload ||
                !b || b>=payload-a || h!=payload-a-b || h!=row_bytes) return false;
            p += sizeof(parts);
            if (!sequence(target,p,a) || !sequence(draft,p+a,b) || !at_boundary()) return false;
            if (save) std::memcpy(p+a+b,carry.data(),h);
            else {
                carry.assign(p+a+b,p+a+b+h);
                common_speculative_set_state(spec,0,carry);
            }
            return true;
        });
    }
};
