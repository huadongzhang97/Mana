#pragma once
#ifdef __linux__
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace mana_engine_linux {
// Page-cache charges count towards a cgroup's limit. Size new allocations
// against the tighter of host availability and uncharged cgroup capacity.
inline size_t available_ram() {
    size_t available = SIZE_MAX;
    std::ifstream mem("/proc/meminfo");
    std::string line, key;
    while (std::getline(mem, line)) {
        std::istringstream fields(line);
        size_t kib;
        if (fields >> key >> kib && key == "MemAvailable:") {
            available = kib * 1024;
            break;
        }
    }
    std::ifstream membership("/proc/self/cgroup");
    const std::filesystem::path root("/sys/fs/cgroup");
    while (std::getline(membership, line)) {
        if (line.compare(0, 4, "0::/") != 0) continue;
        const std::filesystem::path member(line.substr(4));
        if (std::find(member.begin(), member.end(), "..") != member.end()) break;
        auto path = root / member;
        for (;;) {
            size_t limit, used;
            std::ifstream maximum(path / "memory.max"), current(path / "memory.current");
            if (maximum >> limit && current >> used)
                available = std::min(available, limit - std::min(limit, used));
            if (path == root || path == path.root_path()) break;
            path = path.parent_path();
        }
        break;
    }
    return available;
}
}
#endif
