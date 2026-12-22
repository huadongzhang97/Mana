"""Historical expert residency and bounded FIFO waits for GPT-OSS prefill."""
import time
from mana_engine.backends.gpt_oss.hf_gpt_prefill import GptPrefillResidency

def checked_ranking(profile, layers, experts, topk=4, expert_bytes=13236480):
    geometry = profile.get('geometry', {})
    if (geometry.get('layers'), geometry.get('experts'), geometry.get('topk'), geometry.get('expert_bytes')) != (layers, experts, topk, expert_bytes):
        raise ValueError('Prior geometry must match original GPT expert representation')
    ranking = profile.get('ranking', [])
    (keys, counts) = ([], [])
    for row in ranking:
        (l, e, n) = (row.get('layer'), row.get('expert'), row.get('observed_uses'))
        if type(l) is not int or type(e) is not int or type(n) is not int or (not 0 <= l < layers) or (not 0 <= e < experts) or (n < 0):
            raise ValueError('Invalid historical expert rank')
        keys.append((l, e))
        counts.append(n)
    if len(keys) != layers * experts or len(set(keys)) != len(keys):
        raise ValueError('Prior must rank the complete original expert universe once')
    if list(zip(keys, counts)) != sorted(zip(keys, counts), key=lambda x: (-x[1], x[0])):
        raise ValueError('Prior ordering differs from frozen frequency/tie rule')
    return tuple(keys)

class GlobalPriorResidency(GptPrefillResidency):

    def __init__(self, model, tail_tokens=8, *, profile):
        super().__init__(model, tail_tokens)
        c = model.config
        self.use_prior = profile is not None
        ranked = ()
        if self.use_prior:
            sizes = {sum(spec.nbytes for spec in group.values()) for group in self.store.index.groups.values()}
            if len(sizes) != 1:
                raise ValueError('GPT prior requires uniform original expert sizes')
            ranked = checked_ranking(profile, c['num_hidden_layers'], c['num_local_experts'],
                                     c['num_experts_per_tok'], sizes.pop())
        self.retained_order = ranked[:self.capacity]
        self.retained = frozenset(self.retained_order)
        self._planned = set()
        self._active = False
        self._seed_complete = False
        self.seed_calls = self.seed_missing_experts = self.seed_existing_experts = 0
        self.seed_seconds = 0.0
        self.finish_checks = 0
        self.finish_ready_keys = []

    def _start_chunk(self):
        if self._active:
            return
        started = time.perf_counter()
        self._active = True
        self.selected = {l: set() for l in range(self.model.config['num_hidden_layers'])}
        for (l, e) in self.retained_order:
            self.selected[l].add(e)
        try:
            self.store.reap(force=True)
            for (l, e) in self.retained_order:
                entry = self.store.gpu.cache.entries.get((l, e))
                if entry is not None and entry.ready:
                    self.hold(l, e)
                    self.seed_existing_experts += 1
            for (l, e) in self.retained_order:
                if (l, e) not in self.held:
                    self.before_acquire()
                    with self.store.expert(l, e):
                        self.hold(l, e)
                    self.seed_missing_experts += 1
            self.store.reap(force=True)
            if self.held != self.retained or len(self.pins) != len(self.retained):
                raise RuntimeError('The actual protected cache differs from the frozen prior')
            self.seed_calls += 1
            self._seed_complete = True
        except BaseException:
            self.finish()
            raise
        finally:
            self.seed_seconds += time.perf_counter() - started

    def plan(self, layer, routes, uses):
        if not self.use_prior:
            return super().plan(layer, routes, uses)
        if type(layer) is not int or not 0 <= layer < self.model.config['num_hidden_layers']:
            raise ValueError('Invalid original layer')
        if layer in self._planned:
            raise RuntimeError('Layer planned twice in one prefill chunk')
        self._start_chunk()
        self._planned.add(layer)
        (counts, last, tail) = ({}, {}, {})
        first = max(0, len(routes) - self.tail_tokens)
        for (row, experts) in enumerate(routes):
            for expert in experts:
                counts[expert] = counts.get(expert, 0) + 1
                last[expert] = row
                if row >= first:
                    tail[expert] = tail.get(expert, 0) + 1
        return sorted(uses.items(), key=lambda item: (item[0] in self.selected[layer], tail.get(item[0], 0), last[item[0]], counts[item[0]], -item[0]))

    def finish(self):
        try:
            if self._seed_complete:
                actual = sorted((k for (k, v) in self.store.gpu.cache.entries.items() if v.ready))
                if not self.retained <= set(actual):
                    raise RuntimeError('An actual protected expert disappeared during prefill')
                self.finish_ready_keys = actual
                self.finish_checks += 1
        finally:
            try:
                super().finish()
            finally:
                self._planned.clear()
                self._active = self._seed_complete = False

    def stats(self):
        return dict(super().stats(), prefill_prior_variant=int(self.use_prior), prefill_prior_retained=len(self.retained), prefill_prior_seed_calls=self.seed_calls, prefill_prior_seed_missing_experts=self.seed_missing_experts, prefill_prior_seed_existing_experts=self.seed_existing_experts, prefill_prior_seed_seconds=self.seed_seconds, prefill_prior_finish_checks=self.finish_checks, prefill_prior_finish_ready_keys=self.finish_ready_keys, prefill_prior_live_pins=len(self.pins), prefill_prior_planned_layers=len(self._planned))

class CreditResidency(GlobalPriorResidency):

    def __init__(self, *args, credit_variant=0, **kwargs):
        if type(credit_variant) is not int or credit_variant not in (0, 1, 2):
            raise ValueError('Credit variant must be0,1,2')
        super().__init__(*args, **kwargs)
        self.credit_variant = credit_variant
        self.protected_slots = set()
        self.credit_checks = self.credit_wait_calls = self.credit_events_waited = 0
        self.credit_wait_seconds = 0.0

    def hold(self, layer, expert):
        previous = len(self.pins)
        super().hold(layer, expert)
        if len(self.pins) > previous:
            slot = self.pins[-1][1].value['slot']
            if slot in self.protected_slots:
                raise RuntimeError('Two protected entries alias one GPU slot')
            self.protected_slots.add(slot)

    def _free_slots(self):
        if len(self.protected_slots) != len(self.pins):
            raise RuntimeError('Protected ownership accounting mismatch')
        transient = {lease.value['slot'] for (_, lease) in self.store.pending if lease.value['slot'] not in self.protected_slots}
        return self.store.gpu.slots - getattr(self.store.gpu,'loan_slots',0) - len(self.protected_slots) - len(transient)

    def ensure_capacity(self, needed):
        if type(needed) is not int or not 1 <= needed <= self.store.gpu.slots - getattr(self.store.gpu,'loan_slots',0) - len(self.protected_slots):
            raise ValueError('Requested transient credit exceeds arena capacity')
        self.credit_checks += 1
        self.store.reap()
        if self._free_slots() >= needed:
            return
        self.credit_wait_calls += 1
        started = time.perf_counter()
        try:
            if self.credit_variant == 1:
                self.store.reap(force=True)
            elif self.credit_variant == 2:
                while self._free_slots() < needed:
                    if not self.store.pending:
                        raise RuntimeError('No pending owner can supply the requested credit')
                    (event, lease) = self.store.pending[0]
                    event.synchronize()
                    self.credit_events_waited += 1
                    self.store.reap()
                    if self.store.pending and self.store.pending[0][1] is lease:
                        raise RuntimeError('Synchronized FIFO owner did not become reapable')
            else:
                raise RuntimeError('Original mode must use its original capacity path')
            if self._free_slots() < needed:
                raise RuntimeError('Required transient credit was not recovered')
        finally:
            self.credit_wait_seconds += time.perf_counter() - started

    def before_acquire(self):
        if self.credit_variant == 0:
            return super().before_acquire()
        return self.ensure_capacity(1)

    def finish(self):
        try:
            if self._seed_complete:
                actual = {entry.value['slot'] for (_, entry) in self.pins}
                if actual != self.protected_slots:
                    raise RuntimeError('Cached protected slots differ from actual owners')
        finally:
            try:
                super().finish()
            finally:
                self.protected_slots.clear()

    def stats(self):
        return dict(super().stats(), prefill_credit_variant=self.credit_variant, prefill_credit_checks=self.credit_checks, prefill_credit_wait_calls=self.credit_wait_calls, prefill_credit_events_waited=self.credit_events_waited, prefill_credit_wait_seconds=self.credit_wait_seconds, prefill_credit_wait_instrumented=int(self.credit_variant != 0), prefill_credit_wait_scope='Capacity-helper host waits only; excludes seed/drain/other synchronization. Mode0 original waits are not instrumented.', prefill_credit_cached_protected_slots=len(self.protected_slots))
