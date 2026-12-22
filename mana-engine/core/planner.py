"""Shared causal cost model. No policy receives future actual router selections."""
import math
import threading
from dataclasses import asdict, dataclass


@dataclass
class Strategies:
    cache: bool = True
    prefetch: bool = True
    dispatch: bool = True
    batching: bool = True

    @classmethod
    def named(cls, name):
        if name == "all":
            return cls()
        if name == "baseline":
            return cls(False, False, False, False)
        if name not in ("cache", "prefetch", "dispatch", "batching"):
            raise ValueError("unknown strategy: " + name)
        values = {k: k == name for k in asdict(cls()).keys()}
        return cls(**values)


class CostModel:
    def __init__(self):
        # Bootstrapping estimates only; replaced by live observations.
        self.io_ms_mb = 0.4
        self.h2d_ms_mb = 0.12
        self.cpu_ms_row = 0.45
        self.gpu_ms_row = 0.12
        self.layer_ms = 3.0
        self.samples = {}
        self.lock = threading.Lock()

    def observe(self, name, value):
        if not math.isfinite(value) or value <= 0:
            return
        with self.lock:
            n = self.samples.get(name, 0)
            setattr(self, name, value if n == 0 else 0.85 * getattr(self, name) + 0.15 * value)
            self.samples[name] = n + 1

    def snapshot(self):
        with self.lock:
            return {n: getattr(self, n) for n in
                    ("io_ms_mb", "h2d_ms_mb", "cpu_ms_row", "gpu_ms_row", "layer_ms")}


class Planner:
    def __init__(self, strategies, layers, sizes, cpu_workers=2):
        self.strategies = strategies
        self.layers = layers
        self.sizes = sizes
        self.cpu_workers = cpu_workers
        self.cost = CostModel()
        self.history = {}
        self.hints = {}
        self.tick = 0
        self.current_layer = 0
        self.lock = threading.RLock()
        self.acceptance = 0.55
        self.window_observations = 0
        self.last_window_ms = 0.0
        self.last_window_width = 1

    def touch(self, key, reuse=1):
        with self.lock:
            self.tick += 1
            count, time = self.history.get(key, (0.0, self.tick))
            self.history[key] = (count * 0.995 ** (self.tick - time) + reuse, self.tick)

    def hint(self, key, probability):
        with self.lock:
            self.hints[key] = (min(1.0, max(0.0, probability)), self.tick)

    def score(self, key, tier):
        with self.lock:
            count, time = self.history.get(key, (0.0, self.tick))
            frequency = count * 0.995 ** (self.tick - time)
            if not self.strategies.cache:
                return frequency
            p, when = self.hints.get(key, (0.0, self.tick))
            p *= 0.90 ** (self.tick - when)
            distance = (key[0] - self.current_layer) % self.layers
            soon = 1.0 / (1.0 + distance)
            mb = self.sizes[key] / 2**20
            avoided = mb * self.cost.io_ms_mb if tier == "ram" else self.cost.cpu_ms_row + mb * self.cost.h2d_ms_mb
            return (frequency + 2 * p * soon) * avoided / self.sizes[key]

    def quotas(self, budget):
        """Layer-fixed baseline for the local reference executor."""
        slot = max(self.sizes.values())
        slots = budget // slot
        return {layer: (slots // self.layers + int(layer < slots % self.layers)) * slot
                for layer in range(self.layers)}

    def placements(self, groups, gpu_resident, gpu_enabled):
        cpu = [0.0] * self.cpu_workers
        gpu = 0.0
        result = {}
        order = sorted(groups, key=lambda k: (-len(groups[k]), k))
        for i, key in enumerate(order):
            rows = len(groups[key])
            lane = min(range(len(cpu)), key=cpu.__getitem__)
            cpu_finish = cpu[lane] + self.cost.cpu_ms_row * rows
            transfer = 0.0 if key in gpu_resident else self.cost.h2d_ms_mb * self.sizes[key] / 2**20
            gpu_finish = gpu + transfer + self.cost.gpu_ms_row * rows
            if not gpu_enabled:
                place = "cpu"
            elif key in gpu_resident:
                place = "gpu"
            elif self.strategies.dispatch:
                place = "gpu" if gpu_finish < cpu_finish else "cpu"
            else:
                place = "gpu" if i % 2 == 0 else "cpu"
            result[key] = place
            if place == "gpu":
                gpu = gpu_finish
            else:
                cpu[lane] = cpu_finish
        return result

    def prefetch_candidates(self, predictions, pending, max_requests=2):
        if not self.strategies.prefetch:
            return []
        choices = []
        for key, probability, layers_ahead in predictions:
            self.hint(key, probability)
            transfer = self.sizes[key] / 2**20 * self.cost.io_ms_mb
            deadline = max(1, layers_ahead) * self.cost.layer_ms
            arrival = (pending + 1) * transfer
            if arrival > deadline or probability < 0.15:
                continue
            utility = probability * transfer / self.sizes[key]
            choices.append((utility, key))
        return [key for _, key in sorted(choices, reverse=True)[:max_requests]]

    def width(self, maximum, remaining):
        if not self.strategies.batching:
            return 1
        # Bounded probes let an improving drafter recover after early misses.
        if self.window_observations and self.window_observations % 8 == 0:
            return min(2, maximum, remaining)
        candidates = range(1, min(maximum, remaining) + 1)
        def utility(width):
            expected = sum(self.acceptance ** i for i in range(width))
            # Measured window overhead + diminishing reuse. Wider windows pay for rejected work.
            base = self.last_window_ms / max(1, self.last_window_width) if self.window_observations else self.cost.layer_ms * self.layers
            cost = base * (1.0 + 0.52 * (width - 1))
            return expected / max(cost, 1e-6)
        return max(candidates, key=utility)

    def observe_window(self, width, accepted, elapsed_ms):
        if width > 1:
            ratio = (accepted - 1) / (width - 1)
            self.acceptance = 0.8 * self.acceptance + 0.2 * ratio
        self.last_window_ms = elapsed_ms
        self.last_window_width = width
        self.window_observations += 1
