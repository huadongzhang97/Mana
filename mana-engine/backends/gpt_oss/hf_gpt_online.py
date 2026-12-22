"""Research-only causal placement inside drained native decode windows.

Prompt routes are an expiring prior; completed current-generation routes are
the only subsequent observations. No future routes or duplicate weight bank.
"""
from dataclasses import replace
import math

from mana_engine.backends.gpt_oss.hf_gpt_placement import GptGpuPlacement


def prompt_tail_traces(last_routes, layers, topk, experts, tail=8):
    """Transpose the already-computed prompt tail; invalid/incomplete => cold.

    Never partially seed history: a missing layer, inconsistent row count or
    malformed route invalidates the entire prior. Validation of decode traces
    remains strict in the ordinary controller.
    """
    try:
        if len(last_routes) != layers:
            return []
        rows = {}
        for item in last_routes:
            layer, routes = item['layer'], item['experts']
            if type(layer) is not int or not 0 <= layer < layers or layer in rows:
                return []
            rows[layer] = list(routes)
        n = len(rows[0])
        if not n or any(len(rows[layer]) != n for layer in range(layers)):
            return []
        traces = [[list(rows[layer][row]) for layer in range(layers)]
                  for row in range(max(0, n-tail), n)]
        for trace in traces:
            for ids in trace:
                if (len(ids) != topk or len(set(ids)) != topk
                        or any(type(e) is not int or not 0 <= e < experts for e in ids)):
                    return []
        return traces
    except (KeyError, TypeError, ValueError, IndexError):
        return []


class GptOnlinePlacement(GptGpuPlacement):
    """Conservative generation-local policy with one cumulative byte budget.

    CPU kernel time may overlap GPU work. Only `cpu_critical_fraction` of the
    configured CPU-vs-GPU difference is credited; a publication/planning reserve
    is paid once per admitted batch. Actual wall time and copied bytes remain
    separately observable and are never replaced by predicted savings.
    """
    def __init__(self, *args, cpu_critical_fraction=.5,
                 boundary_seconds=.002, prediction_horizon_tokens=None,
                 max_window_tokens=128, **kwargs):
        if (type(cpu_critical_fraction) not in (int, float)
                or not math.isfinite(cpu_critical_fraction)
                or not 0 < cpu_critical_fraction <= 1
                or type(boundary_seconds) not in (int, float)
                or not math.isfinite(boundary_seconds) or boundary_seconds < 0):
            raise ValueError('invalid online placement critical-path costs')
        super().__init__(*args, **kwargs)
        if prediction_horizon_tokens is None:
            prediction_horizon_tokens = self.window_tokens
        if (type(prediction_horizon_tokens) is not int
                or not 1 <= prediction_horizon_tokens <= self.window_tokens
                or type(max_window_tokens) is not int or max_window_tokens < 32):
            raise ValueError('invalid online placement prediction/check window')
        self.saved_seconds_per_use *= cpu_critical_fraction
        self.boundary_seconds = float(boundary_seconds)
        # A recent routing frequency is evidence for a short horizon. The old
        # policy multiplied it by the entire generation remainder, paying for
        # large copies on an unsupported assumption of stationary routing.
        self.prediction_horizon_tokens = prediction_horizon_tokens
        self.max_window_tokens = max_window_tokens
        self.observed_boundary_seconds = 0.
        self.observed_copy_bytes_per_second = None
        self.boundary_observations = 0
        self.prompt_tokens = 0
        self.prompt_anchors = frozenset()
        self.copy_budget_bytes = self.copied_bytes = 0
        self.successful_decode_tokens = 0
        self._empty_boundaries = 0
        self._last_rejected_snapshot = self._last_rejected_counts = None
        self._last_rejected_horizon = self._last_rejected_budget = None
        self._minimum_expert_bytes = min(self.sizes.values())

    def begin_request(self, max_tokens, copy_budget_bytes, prior=()):
        if (type(max_tokens) is not int or max_tokens < 1
                or type(copy_budget_bytes) is not int or copy_budget_bytes < 0):
            raise ValueError('invalid online request budget')
        # A different request cannot train the current request's initial plan.
        self.recent.clear()
        self.counts.clear()
        self.total_observed_tokens = 0
        self.prompt_tokens = self.successful_decode_tokens = self.copied_bytes = 0
        self.copy_budget_bytes = copy_budget_bytes
        self._empty_boundaries = 0
        self._last_rejected_snapshot = self._last_rejected_counts = None
        self._last_rejected_horizon = self._last_rejected_budget = None
        prior = list(prior)
        if prior:
            super().observe_successful(prior)
            self.prompt_tokens = len(prior)
            self.prompt_anchors = frozenset((layer, expert)
                for layer, ids in enumerate(prior[-1]) for expert in ids)
        else:
            self.prompt_anchors = frozenset()

    def observe_successful(self, traces):
        traces = list(traces)
        super().observe_successful(traces)
        self.successful_decode_tokens += len(traces)

    def boundary_plan(self, resident, ready, slots, remaining_tokens):
        if type(remaining_tokens) is not int or remaining_tokens < 0:
            raise ValueError('invalid remaining online token budget')
        # Protect last-prompt-token residency until at least eight committed
        # decode inputs provide a fresh causal signal. The prior itself expires
        # naturally from the same bounded recent-token window.
        resident, ready = frozenset(resident), frozenset(ready)
        if type(slots) is not int or slots < len(resident):
            raise ValueError('invalid GPU placement snapshot or horizon')
        protected = self.prompt_anchors & resident if self.successful_decode_tokens < 8 else ()
        ready = ready-set(protected)
        horizon = min(remaining_tokens, self.prediction_horizon_tokens)
        budget = max(0, self.copy_budget_bytes-self.copied_bytes)
        boundary_cost = max(self.boundary_seconds, self.observed_boundary_seconds)
        snapshot = resident, frozenset(ready), slots, self.copy_bandwidth, boundary_cost
        # Identical observations, resources and measured costs reproduce an
        # already rejected plan. Avoid rescoring until an actual input changes.
        if (snapshot == self._last_rejected_snapshot
                and self.counts == self._last_rejected_counts
                and horizon == self._last_rejected_horizon
                and budget == self._last_rejected_budget):
            self._empty_boundaries += 1
            return self._empty_plan(resident, horizon, 'unchanged_unprofitable_history')
        plan = self.plan(resident, ready, slots, horizon, budget)
        if plan.admissions and plan.estimated_net_seconds <= boundary_cost:
            plan = replace(plan, admissions=(), copy_bytes=0,
                           estimated_net_seconds=0., reason='boundary_not_amortized')
        else:
            plan = replace(plan, estimated_net_seconds=max(0., plan.estimated_net_seconds-boundary_cost))
        if plan.admissions:
            self._empty_boundaries = 0
            self._last_rejected_snapshot = self._last_rejected_counts = None
            self._last_rejected_horizon = self._last_rejected_budget = None
        else:
            self._empty_boundaries += 1
            self._last_rejected_snapshot = snapshot
            self._last_rejected_counts = self.counts.copy()
            self._last_rejected_horizon, self._last_rejected_budget = horizon, budget
        return plan

    def _empty_plan(self, resident, horizon, reason):
        from mana_engine.backends.gpt_oss.hf_gpt_placement import GpuPlacementPlan
        return GpuPlacementPlan(frozenset(resident), (), len(self.recent), horizon, 0, 0., reason)

    def next_window_tokens(self, remaining_tokens, base_interval):
        """Choose the next native segment using completed observations only.

        Failed opportunities back off checks up to max_window_tokens. Once the
        generation-total budget cannot buy even one payload, stop returning to
        Python for placement; generation/EOS/cancellation still run natively.
        """
        if (type(remaining_tokens) is not int or remaining_tokens < 1
                or type(base_interval) is not int or base_interval not in (8, 16, 32)):
            raise ValueError('invalid adaptive online window')
        if self.copy_budget_bytes-self.copied_bytes < self._minimum_expert_bytes:
            return remaining_tokens
        window = min(self.max_window_tokens, base_interval*(1 << min(self._empty_boundaries, 4)))
        return min(remaining_tokens, window)

    def record_boundary_cost(self, seconds, plan, result=None):
        """Learn actual drained-boundary cost, never predicted savings.

        Wall time includes snapshot/planning/publication. result.seconds is the
        measured migration duration and is charged per byte by commit; only the
        remainder belongs to the fixed per-boundary reserve. Conservative high
        watermarks prevent a later fast sample hiding previously measured cost.
        Hardware cost samples can survive request reset; route history cannot.
        """
        if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0):
            raise ValueError('invalid measured online boundary time')
        migration = 0. if result is None else float(result.seconds)
        if not math.isfinite(migration) or migration < 0:
            raise ValueError('invalid measured online migration time')
        self.observed_boundary_seconds = max(self.observed_boundary_seconds, max(0., seconds-migration))
        self.boundary_observations += 1

    def commit(self, result, plan):
        if (result.copy_bytes != plan.copy_bytes
                or result.copy_bytes < 0
                or result.copy_bytes > self.copy_budget_bytes-self.copied_bytes):
            raise RuntimeError('online migration exceeded its generation byte budget')
        if (type(result.seconds) not in (int, float)
                or not math.isfinite(result.seconds) or result.seconds < 0):
            raise ValueError('invalid measured online migration time')
        self.copied_bytes += result.copy_bytes
        if result.copy_bytes and result.seconds:
            bandwidth = result.copy_bytes/result.seconds
            self.observed_copy_bytes_per_second = (bandwidth
                if self.observed_copy_bytes_per_second is None else
                min(self.observed_copy_bytes_per_second, bandwidth))
            # The migration model must include source lookup, staging, upload,
            # descriptor publication and drains measured by replace_gpu.
            self.copy_bandwidth = min(self.copy_bandwidth, bandwidth)
