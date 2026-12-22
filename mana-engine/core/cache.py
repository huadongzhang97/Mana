"""Byte-accounted caches with leases and generation-checked publication."""
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

Key = Tuple[int, int]


@dataclass
class Entry:
    key: Key
    size: int
    generation: int
    value: Any = None
    ready: bool = False
    pins: int = 0
    prefetched: bool = False
    used: bool = False
    reservation: Any = None


class TierCache:
    def __init__(self, budget: int, score: Callable, dispose=None, quotas=None,
                 memory=None, tier="ram", category="expert_cache"):
        if budget < 0:
            raise ValueError("negative cache budget")
        self.budget = budget
        self.score = score
        self.dispose = dispose or (lambda value: None)
        self.quotas = quotas
        self.memory, self.tier, self.category = memory, tier, category
        self.entries: Dict[Key, Entry] = {}
        self.bytes = 0
        self.peak = 0
        self.generation = 0
        self.evictions = 0
        self.wasted_prefetch_bytes = 0
        self.lock = threading.RLock()

    def acquire(self, key) -> Optional[Entry]:
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None:
                entry.pins += 1
                entry.used = True
            return entry

    def _victims(self, same_layer, key):
        return sorted((e for e in self.entries.values()
                       if e.pins == 0 and e.ready and (not same_layer or e.key[0] == key[0])),
                      key=lambda e: (self.score(e.key), e.generation))

    def reserve(self, key, size, pin=False, prefetch=False) -> Optional[Entry]:
        with self.lock:
            if size <= 0:
                raise ValueError("cache entry size must be positive")
            old = self.entries.get(key)
            if old is not None:
                if old.size != size:
                    raise ValueError("existing cache key has a different allocation size")
                if pin:
                    old.pins += 1
                    old.used = True
                return old
            limit = self.budget
            same_layer = self.quotas is not None
            if same_layer:
                limit = self.quotas.get(key[0], 0)
            if size > limit:
                return None
            def occupied():
                return sum(e.size for e in self.entries.values() if e.key[0] == key[0]) if same_layer else self.bytes
            need = max(0, occupied() + size - limit, self.bytes + size - self.budget)
            if self.memory is not None:
                need = max(need, size - self.memory.available(self.tier))
            selected = []
            freed = 0
            # Do not construct an eviction ordering while capacity is available.
            for victim in self._victims(same_layer, key) if need else ():
                if freed >= need:
                    break
                # Speculative admission must earn the capacity it displaces.
                if prefetch and self.score(key) <= self.score(victim.key):
                    return None
                selected.append(victim)
                freed += victim.size
            if freed < need:
                return None
            for victim in selected:
                self._remove(victim)
            reservation = self.memory.try_reserve(self.tier, size, self.category) if self.memory is not None else None
            if self.memory is not None and reservation is None:
                return None
            self.generation += 1
            entry = Entry(key, size, self.generation, pins=int(pin), prefetched=prefetch, used=pin,
                          reservation=reservation)
            self.entries[key] = entry
            self.bytes += size
            self.peak = max(self.peak, self.bytes)
            assert self.bytes <= self.budget
            return entry

    def publish(self, entry, value):
        with self.lock:
            current = self.entries.get(entry.key)
            if current is not entry or current.generation != entry.generation:
                self.dispose(value)
                return False
            entry.value = value
            entry.ready = True
            return True

    def release(self, entry):
        with self.lock:
            if self.entries.get(entry.key) is not entry or entry.pins <= 0:
                raise RuntimeError("invalid cache lease release")
            entry.pins -= 1

    def abort(self, entry):
        with self.lock:
            if self.entries.get(entry.key) is entry:
                if entry.pins or (not entry.ready and hasattr(entry.value, "done") and not entry.value.done()):
                    raise RuntimeError("cannot abort a leased or in-flight cache entry")
                self._remove(entry)

    def _remove(self, entry):
        # A failing disposer must retain ownership and its reservation for retry.
        if entry.value is not None:
            self.dispose(entry.value)
            entry.value = None
        del self.entries[entry.key]
        self.bytes -= entry.size
        self.evictions += 1
        if entry.prefetched and not entry.used:
            self.wasted_prefetch_bytes += entry.size
        if entry.reservation is not None:
            entry.reservation.close()

    def close(self):
        with self.lock:
            if any(e.pins for e in self.entries.values()):
                raise RuntimeError("closing a cache with live leases")
            if any(not e.ready and hasattr(e.value, "done") and not e.value.done() for e in self.entries.values()):
                raise RuntimeError("closing a cache with in-flight loads")
            for entry in list(self.entries.values()):
                self._remove(entry)
