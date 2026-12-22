"""Reference RAM policies for the small-model path; no future routing information."""
import math
import time


class ResidencyPolicy:
    def __init__(self, sizes, layers, experts, budget, eviction="cost", retention="none", fraction=.75, alpha=.5, handoff=False):
        if eviction not in ("cost", "lru", "lfu", "decayed-lfu") or retention not in ("none", "previous", "reuse", "presence"):
            raise ValueError("invalid residency policy")
        if not math.isfinite(fraction) or not 0 <= fraction <= 1 or not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("invalid retention budget or smoothing")
        self.sizes, self.layers, self.experts, self.limit = sizes, layers, experts, int(budget * fraction)
        self.eviction, self.retention, self.alpha, self.handoff = eviction, retention, alpha, handoff
        self.clock, self.frequency, self.last = 0, {}, {}
        self.updates, self.added, self.removed, self.ms = 0, 0, 0, 0.
        self.reset()

    def reset(self):
        self.rates, self.seen, self.preferred = {}, set(), set()
        self.decoding = False

    def observe(self, layer, tokens, counts, excluded=()):
        if self.retention == "none":
            return
        started = time.perf_counter()
        for expert in range(self.experts):
            key = (layer, expert)
            value = float(counts.get(key, 0) > 0) if self.retention == "presence" else counts.get(key, 0) / tokens
            self.rates[key] = ((1 - self.alpha) * self.rates.get(key, 0.) + self.alpha * value
                               if layer in self.seen and self.retention != "previous" else value)
        self.seen.add(layer)
        exclude = set(excluded)
        candidates = sorted((k for k, v in self.rates.items() if v > 0 and k not in exclude), key=lambda k: (-self.rates[k], k))
        preferred, used = set(), 0
        for key in candidates:
            if used + self.sizes[key] <= self.limit:
                preferred.add(key)
                used += self.sizes[key]
        self.added += len(preferred - self.preferred)
        self.removed += len(self.preferred - preferred)
        self.preferred = preferred
        self.updates += 1
        self.ms += (time.perf_counter() - started) * 1000

    def begin_decode(self):
        if not self.decoding:
            self.decoding = True
            if not self.handoff:
                self.preferred.clear()

    def touch(self, key):
        self.clock += 1
        frequency = self.frequency.get(key, 0.)
        if self.eviction == "decayed-lfu":
            frequency *= 2 ** (-(self.clock - self.last.get(key, 0)) / 4096.)
        self.frequency[key], self.last[key] = frequency + 1, self.clock

    def score(self, key, original):
        last = self.last.get(key, 0)
        if self.eviction == "lru":
            value = last
        elif self.eviction == "lfu":
            value = self.frequency.get(key, 0.)
        elif self.eviction == "decayed-lfu":
            value = self.frequency.get(key, 0.) * 2 ** (-(self.clock - last) / 4096.)
        else:
            value = original(key)
        return key in self.preferred, value, last

    def metrics(self):
        return dict(eviction_policy=self.eviction, retention=self.retention, retention_limit_bytes=self.limit,
                    retention_updates=self.updates, retention_added=self.added, retention_removed=self.removed,
                    retention_ms=self.ms, retention_alpha=self.alpha, retention_handoff=self.handoff)
