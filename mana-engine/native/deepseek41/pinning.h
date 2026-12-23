#pragma once
#include <cstddef>

extern "C" bool mana_engine41_pin_host(void *pointer, std::size_t bytes, const char **error = nullptr);
extern "C" void mana_engine41_unpin_host(void *pointer);
