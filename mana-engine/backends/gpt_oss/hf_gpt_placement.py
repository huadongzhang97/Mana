"""Causal, byte-bounded GPU admission for idle GPT-OSS decode epochs.

This module predicts from completed decode routes only. It never examines a
future trace or allocates a second expert bank. Applying a plan requires the
caller to have drained and released every native resident epoch.
"""
from collections import Counter, deque
from dataclasses import dataclass
import math
import time


@dataclass(frozen=True)
class GpuAdmission:
    key: tuple
    victim: object
    encoded_bytes: int
    expected_uses: float
    displaced_uses: float
    copy_seconds: float
    net_seconds: float


@dataclass(frozen=True)
class GpuPlacementPlan:
    resident_keys: frozenset
    admissions: tuple
    observed_tokens: int
    horizon_tokens: int
    copy_bytes: int
    estimated_net_seconds: float
    reason: str

    @property
    def evictions(self):
        return tuple(a.victim for a in self.admissions if a.victim is not None)


@dataclass(frozen=True)
class GpuPlacementResult:
    admitted: tuple
    evicted: tuple
    copy_bytes: int
    seconds: float


class GpuPlacementError(RuntimeError):
    """A failed admission; completed migrations remain valid and observable."""
    def __init__(self, message, result, *, held_pins=()):
        super().__init__(message)
        self.result = result
        # If a CUDA drain fails, these entries stay pinned. The caller must
        # stop the model rather than silently reuse their potentially live slots.
        self.held_pins = tuple(held_pins)


class GptGpuPlacement:
    """Choose GPU swaps when predicted CPU work pays for their migration.

    A recent token window supplies frequency estimates. The confidence discount
    penalizes small samples, and the explicit remaining-token horizon prevents
    paying a transfer near the end of a request. Every proposed source must
    already be ready in RAM. The copy budget is an independent hard byte cap.
    """
    def __init__(self, layers, experts, topk, expert_bytes, *, window_tokens=32,
                 min_observed_tokens=4, min_uses=2, confidence_discount=.5,
                 cpu_seconds_per_expert=.0004, gpu_seconds_per_expert=.0001,
                 copy_bytes_per_second=12*2**30, copy_fixed_seconds=.00005,
                 migration_margin=1.25, default_copy_budget_bytes=4*2**30):
        if (any(type(x) is not int or x <= 0 for x in
                (layers, experts, topk, window_tokens, min_observed_tokens, min_uses))
                or topk > experts or min_observed_tokens > window_tokens):
            raise ValueError('invalid GPU placement geometry/history window')
        self.layers, self.experts, self.topk = layers, experts, topk
        keys = {(layer, expert) for layer in range(layers) for expert in range(experts)}
        if type(expert_bytes) is int:
            sizes = {key: expert_bytes for key in keys}
        else:
            sizes = dict(expert_bytes)
        if set(sizes) != keys or any(type(n) is not int or n <= 0 for n in sizes.values()):
            raise ValueError('encoded byte sizes must cover every expert')
        values = (confidence_discount, cpu_seconds_per_expert, gpu_seconds_per_expert,
                  copy_bytes_per_second, copy_fixed_seconds, migration_margin)
        if (any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values)
                or copy_bytes_per_second <= 0 or migration_margin < 1
                or cpu_seconds_per_expert <= gpu_seconds_per_expert
                or type(default_copy_budget_bytes) is not int or default_copy_budget_bytes < 0):
            raise ValueError('invalid GPU placement cost model')
        self.sizes = sizes
        self.window_tokens, self.min_observed_tokens, self.min_uses = window_tokens, min_observed_tokens, min_uses
        self.confidence_discount = float(confidence_discount)
        self.saved_seconds_per_use = cpu_seconds_per_expert-gpu_seconds_per_expert
        self.copy_bandwidth = float(copy_bytes_per_second)
        self.copy_fixed_seconds, self.migration_margin = float(copy_fixed_seconds), float(migration_margin)
        self.default_copy_budget_bytes = default_copy_budget_bytes
        self.recent = deque()
        self.counts = Counter()
        self.total_observed_tokens = 0

    def observe_successful(self, traces):
        """Record complete committed token routes; validate before mutation."""
        batches = []
        for routes in traces:
            if len(routes) != self.layers:
                raise ValueError('GPU placement trace must cover every layer')
            keys = []
            for layer, ids in enumerate(routes):
                if (len(ids) != self.topk or any(type(e) is not int or not 0 <= e < self.experts for e in ids)
                        or len(set(ids)) != len(ids)):
                    raise ValueError('GPU placement trace has invalid expert IDs')
                keys.extend((layer, expert) for expert in ids)
            batches.append(tuple(keys))
        for keys in batches:
            self.recent.append(keys)
            self.counts.update(keys)
            self.total_observed_tokens += 1
            if len(self.recent) > self.window_tokens:
                for key in self.recent.popleft():
                    remaining = self.counts[key]-1
                    if remaining:
                        self.counts[key] = remaining
                    else:
                        del self.counts[key]

    def _future_uses(self, key, horizon):
        count = self.counts.get(key, 0)
        if count < self.min_uses:
            return 0.
        observed = len(self.recent)
        return max(0., count-self.confidence_discount*math.sqrt(count))*horizon/observed

    def plan(self, resident_keys, host_ready_keys, slot_count, expected_tokens,
             copy_budget_bytes=None):
        """Return swaps from past routes, with one GPU slot per encoded expert.

        Slots are fixed stride in ExpertArena, even when payload lengths differ.
        Copy bytes count the original encoded payload rather than the stride.
        """
        resident, host = frozenset(resident_keys), frozenset(host_ready_keys)
        if (any(key not in self.sizes for key in resident|host)
                or type(slot_count) is not int or slot_count < len(resident)
                or type(expected_tokens) is not int or expected_tokens < 0):
            raise ValueError('invalid GPU placement snapshot or horizon')
        budget = self.default_copy_budget_bytes if copy_budget_bytes is None else copy_budget_bytes
        if type(budget) is not int or budget < 0:
            raise ValueError('copy budget must be nonnegative bytes')
        def empty(reason):
            return GpuPlacementPlan(resident, (), len(self.recent), expected_tokens, 0, 0., reason)
        if len(self.recent) < self.min_observed_tokens:
            return empty('insufficient_decode_history')
        if not expected_tokens:
            return empty('no_remaining_tokens')
        if not budget or not slot_count:
            return empty('no_copy_capacity')
        # Admit in descending predicted saving per byte; fixed slot capacity is
        # handled by pairing each arrival with the least useful existing slot.
        # Unobserved/subthreshold sources have zero predicted benefit and can
        # never be admitted. Score the bounded recent working set rather than
        # every RAM-resident expert; large host banks do not create evidence.
        uses = {key: self._future_uses(key, expected_tokens)
                for key, count in self.counts.items()
                if count >= self.min_uses and (key in resident or key in host)}
        candidates = sorted((key for key in uses if key in host and key not in resident),
                            key=lambda k: (-uses[k]/self.sizes[k], -uses[k], k))
        # The cost model assumes a displaced expert can fall back to CPU. A
        # GPU-only copy has an additional SSD refill cost, so keep it until a
        # separate storage-aware policy explicitly accounts for that cost.
        victims = sorted(resident & host, key=lambda k: (uses.get(k, 0.), k))
        free, victim_pos, copied, selected = slot_count-len(resident), 0, 0, []
        for key in candidates:
            if not uses[key]:
                continue
            size = self.sizes[key]
            if copied+size > budget:
                continue
            victim = None if free else victims[victim_pos] if victim_pos < len(victims) else None
            if not free and victim is None:
                break
            displaced = 0. if victim is None else uses.get(victim, 0.)
            transfer = size/self.copy_bandwidth+self.copy_fixed_seconds
            net = (uses[key]-displaced)*self.saved_seconds_per_use-transfer*self.migration_margin
            if net <= 0:
                continue
            selected.append(GpuAdmission(key, victim, size, uses[key], displaced, transfer, net))
            copied += size
            if free:
                free -= 1
            else:
                victim_pos += 1
        return GpuPlacementPlan(resident, tuple(selected), len(self.recent), expected_tokens,
                                copied, sum(a.net_seconds for a in selected),
                                'profitable_migrations' if selected else 'migration_not_amortized')

    def apply(self, store, plan):
        """Apply a validated plan at a drained, released native epoch boundary.

        No mathematical operation runs here. Existing arena slots and ordinary
        encoded uploads are used. All surviving GPU entries and RAM sources
        stay leased throughout migration, preventing an unrelated eviction.
        """
        if not isinstance(plan, GpuPlacementPlan):
            raise TypeError('expected a GPU placement plan')
        started = time.perf_counter()
        admitted, evicted, pins = [], [], []
        before_upload = getattr(store, 'upload_bytes', 0)
        gpu, host = store.gpu.cache.cache, store.host.cache.cache
        def result():
            return GpuPlacementResult(tuple(admitted), tuple(evicted),
                                      getattr(store, 'upload_bytes', before_upload)-before_upload,
                                      time.perf_counter()-started)
        # The caller owns store serialization. Quiesce queued ordinary expert
        # leases before checking for epoch ownership, never forcibly unpin it.
        store.reap(force=True)
        store.uploader.flush()
        hybrid = getattr(store, '_hybrid', None)
        if hybrid is not None:
            hybrid._wait_output_dma()
        with gpu.lock, host.lock:
            if frozenset(gpu.entries) != plan.resident_keys:
                raise ValueError('stale GPU placement resident set')
            if any(e.pins or not e.ready for raw in (gpu, host) for e in raw.entries.values()):
                raise RuntimeError('GPU placement requires released resident epochs')
            arrivals = [a.key for a in plan.admissions]
            victims = plan.evictions
            if (len(set(arrivals)) != len(arrivals) or len(set(victims)) != len(victims)
                    or any(k in gpu.entries or k not in self.sizes for k in arrivals)
                    or any(k not in gpu.entries for k in victims)
                    or len(gpu.entries)-len(victims)+len(arrivals) > store.gpu.slots
                    or sum(self.sizes[k] for k in arrivals) != plan.copy_bytes
                    or any(a.encoded_bytes != self.sizes[a.key] for a in plan.admissions)):
                raise ValueError('invalid GPU placement plan')
            if any(k not in host.entries or not host.entries[k].ready for k in arrivals+list(victims)):
                raise ValueError('GPU placement source is no longer ready in RAM')
            if any(sum(t.nbytes for t in store.index.groups[k].values()) != self.sizes[k]
                   for k in arrivals):
                raise ValueError('GPU placement encoded sizes disagree with the loaded checkpoint')
            # Pin existing ownership without turning snapshots into demand.
            for raw, keys in ((gpu, plan.resident_keys-set(victims)), (host, arrivals)):
                for key in keys:
                    original = raw.entries[key]
                    used = original.used
                    entry = raw.acquire(key)
                    entry.used = used
                    pins.append((raw, entry))
        try:
            for admission in plan.admissions:
                if admission.victim is not None:
                    gpu.abort(gpu.entries[admission.victim])
                    evicted.append(admission.victim)
                with store.expert(*admission.key):
                    pass
                store.reap(force=True)
                store.uploader.flush()
                with gpu.lock:
                    entry = gpu.acquire(admission.key)
                    if entry is None or not entry.ready:
                        if entry is not None:
                            gpu.release(entry)
                        raise RuntimeError('GPU admission did not publish a ready expert')
                    pins.append((gpu, entry))
                admitted.append(admission.key)
        except BaseException as error:
            try:
                store.reap(force=True)
                store.uploader.flush()
            except BaseException as drain_error:
                raise GpuPlacementError('GPU admission failed and drain could not be confirmed',
                                        result(), held_pins=pins) from drain_error
            for raw, entry in reversed(pins):
                raw.release(entry)
            raise GpuPlacementError('GPU admission failed; completed moves remain valid', result()) from error
        for raw, entry in reversed(pins):
            raw.release(entry)
        return result()
