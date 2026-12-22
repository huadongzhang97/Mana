#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>
namespace mana_engine_storage {
// Buffered mode keeps the identical expert cache, ranges, leases and queue.
// It isolates the OS read path, not the entire mmap-based native executor.
inline bool direct_io() {
    const char* value=std::getenv("MANA_ENGINE_EXPERT_IO_MODE");
    if(!value||std::string(value)=="direct")return true;
    if(std::string(value)=="buffered")return false;
    throw std::runtime_error("MANA_ENGINE_EXPERT_IO_MODE must be direct or buffered");
}
inline bool expert_prefetch() {
    const char* value=std::getenv("MANA_ENGINE_EXPERT_PREFETCH");
    if(!value||std::string(value)=="1")return true;
    if(std::string(value)=="0")return false;
    throw std::runtime_error("MANA_ENGINE_EXPERT_PREFETCH must be 0 or 1");
}
}
