"""Thread-safe admission accounting for declared managed allocations.

Reservations precede allocation and include queued/in-flight work. This is not
an OS process limiter: Python, libraries, drivers and file caches are external.
"""
import math
import threading
from types import MappingProxyType
from dataclasses import dataclass

from mana_engine.core.weights import byte_count


class BudgetExceeded(MemoryError):
    pass


def size_bytes(value, unit=1):
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError("budget must be finite and nonnegative")
    byte_count(unit, "unit", True)
    scaled = value * unit
    if not math.isfinite(scaled):
        raise ValueError("budget byte count overflow")
    return int(scaled)


@dataclass(frozen=True)
class BudgetComponent:
    name: str
    tier: str
    nbytes: int

    def __post_init__(self):
        if self.tier not in ("ram", "gpu") or not self.name:
            raise ValueError("budget component requires a name and ram/gpu tier")
        byte_count(self.nbytes)


class Reservation:
    def __init__(self, owner, component):
        self._owner, self.component, self._closed = owner, component, False

    def close(self):
        with self._owner._lock:
            if not self._closed:
                self._owner._release(self.component)
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class BudgetManager:
    def __init__(self, ram_bytes, gpu_bytes, scope="managed allocations"):
        self.limits = MappingProxyType({"ram": byte_count(ram_bytes), "gpu": byte_count(gpu_bytes)})
        self.scope = scope
        self._lock = threading.RLock()
        self._current = dict(ram=0, gpu=0)
        self._peak = dict(ram=0, gpu=0)
        self._categories = {}

    def available(self, tier):
        with self._lock:
            return self.limits[tier] - self._current[tier]

    def reserve(self, tier, nbytes, category):
        component = BudgetComponent(category, tier, nbytes)
        with self._lock:
            if nbytes > self.available(tier):
                raise BudgetExceeded("%s %s needs %d bytes; %d available" %
                                     (tier, category, nbytes, self.available(tier)))
            self._current[tier] += nbytes
            self._peak[tier] = max(self._peak[tier], self._current[tier])
            key = (tier, category)
            self._categories[key] = self._categories.get(key, 0) + nbytes
            return Reservation(self, component)

    def try_reserve(self, tier, nbytes, category):
        try:
            return self.reserve(tier, nbytes, category)
        except BudgetExceeded:
            return None

    def reserve_many(self, components):
        """Validate the entire placement before charging any tier or category."""
        components = tuple(components)
        with self._lock:
            for tier in self.limits:
                needed = sum(c.nbytes for c in components if c.tier == tier)
                if needed > self.available(tier):
                    raise BudgetExceeded("%s placement needs %d bytes; %d available" %
                                         (tier, needed, self.available(tier)))
            return tuple(self.reserve(c.tier, c.nbytes, c.name) for c in components)

    def _release(self, component):
        self._current[component.tier] -= component.nbytes
        self._categories[(component.tier, component.name)] -= component.nbytes

    def snapshot(self):
        with self._lock:
            return dict(scope=self.scope, accounting="reserved capacity, not measured process usage",
                        limits=dict(self.limits), current=dict(self._current), peak=dict(self._peak),
                        categories={tier: {name: value for (t, name), value in self._categories.items() if t == tier}
                                    for tier in self.limits})


def slot_capacity(groups, budget_bytes, tier="gpu"):
    """Conservative bridge for executors using a fixed-stride slot arena."""
    byte_count(budget_bytes)
    if tier not in ("ram", "gpu"):
        raise ValueError("unknown memory tier")
    groups = tuple(groups)
    if not groups:
        raise ValueError("no weight groups")
    stride = max(g.device_bytes if tier == "gpu" else g.host_bytes for g in groups)
    slots = min(sum(g.count for g in groups), budget_bytes // stride)
    return dict(slots=slots, stride_bytes=stride, reserved_bytes=slots*stride,
                unused_bytes=budget_bytes-slots*stride)
