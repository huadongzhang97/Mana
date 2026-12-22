"""GPU retention using gradually aged routed demand, including prefill reuse."""
import math
from mana_engine.core.weight_runtime import BoundedCache


class ReuseRetention(BoundedCache):
    """Same leases and capacity as BoundedCache; a different demand estimate.

    Prefill loads an expert once even when many input positions select it.
    Account for those known positions as sequential, exponentially aged route
    observations. Predictions never change which experts the model executes.
    """
    def __init__(self,*args,decay=.98,**kwargs):
        if not math.isfinite(decay) or not 0<decay<=1:raise ValueError('invalid route-history decay')
        super().__init__(*args,**kwargs)
        self.decay=decay;self.observations={};self.chunk_tokens=1

    def observe_routes(self,layer,rows):
        n=len(rows)
        if n<=1:return
        self.chunk_tokens=n
        for i,experts in enumerate(rows):
            weight=self.decay**(n-i)
            for expert in experts:
                key=layer,expert
                self.observations[key]=self.observations.get(key,0.)+weight

    def freeze_retention(self):
        if self.observations:
            factor=self.decay**self.chunk_tokens
            for key in self.history:
                # acquire() counted one physical use for each grouped expert.
                # Replace it with the known per-position routed demand.
                self.history[key]=(self.history[key]-int(key in self.observations))*factor+self.observations.get(key,0.)
            self.observations.clear()
        else:
            for key in self.history:self.history[key]*=self.decay
        self.step_counts.clear()
        self._select_reuse()

    def _select_reuse(self):
        capacity=max(0,self.capacity-2*self.max_entry_bytes)
        chosen=set();used=0
        for key in sorted(self.history,key=lambda k:(self.history[k],self.last[k]),reverse=True):
            size=self.sizes[key]
            if used+size<=capacity:chosen.add(key);used+=size
        self.retained=chosen;self.cache.rebuild()


    def _materialize_retention(self):
        self._select_reuse()

    def record_fixed_resident_steps(self, steps):
        """Age in the same order, but sort/rebuild once per frozen native window."""
        if self.observations or self._fixed_resident_batch:
            raise RuntimeError('reuse batch requires committed prefill and an idle ledger')
        raw=self.cache
        with raw.lock:
            if any(not e.ready or e.pins<=0 for e in raw.entries.values()):
                raise RuntimeError('reuse bookkeeping requires a pinned resident epoch')
            steps=[tuple(step) for step in steps]
            if any(raw.entries.get(e.key) is not e for step in steps for e in step):
                raise ValueError('reuse batch references a stale entry')
            if not steps:return
            self._fixed_resident_batch=True
            self._retention_dirty=True
            try:
                for step in steps:
                    for entry in step:
                        key=entry.key
                        self.max_entry_bytes=max(self.max_entry_bytes,entry.size)
                        self.sizes[key]=entry.size
                        self.history[key]=self.history.get(key,0)+1
                        self.clock+=1;self.last[key]=self.clock
                        self.hits+=1;entry.used=True
                    # Preserve every original multiply and its rounding order.
                    for key in self.history:self.history[key]*=self.decay
                    self.step_counts.clear()
            finally:
                try:
                    self._select_reuse()
                    self._retention_dirty=False
                finally:self._fixed_resident_batch=False
