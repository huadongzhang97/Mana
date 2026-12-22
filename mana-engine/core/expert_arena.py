"""Bounded encoded expert arenas shared by model execution backends."""
import os
from mana_engine.core.weight_runtime import BoundedCache
from mana_engine.core.virtual_arena import VirtualArena


class ExpertArena:
    def __init__(self, torch, budget, tier, capacity, stride, policy):
        self.torch, self.tier, self.stride = torch, tier, stride
        self.slots = capacity // stride
        if self.slots < 2:
            raise MemoryError('expert arena needs at least two slots')
        self.reservation=budget.reserve(tier,self.slots*stride,tier+' expert arena')
        self.virtual=None
        try:
            if tier=='ram' and os.name in ('nt','posix'):
                self.virtual=VirtualArena(self.slots*stride)
                self.data=torch.frombuffer(self.virtual.buffer,dtype=torch.uint8).reshape(self.slots,stride)
            else:
                self.data=torch.empty((self.slots,stride),dtype=torch.uint8,device='cuda' if tier=='gpu' else 'cpu')
        except BaseException:
            if self.virtual:self.virtual.close()
            self.reservation.close()
            raise
        self.free=list(range(self.slots-1,-1,-1))
        cls=BoundedCache
        if policy=='reuse':
            from mana_engine.core.gpu_cache import ReuseRetention
            cls=ReuseRetention
        self.cache=cls(budget,tier,self.slots*stride,tier+' encoded experts',
            dispose=self.dispose,adaptive=policy in ('retained','reuse'),external_capacity=True,fill_resident=True)
        self.policy=policy

    def dispose(self, value):
        # Consumers are fenced by their execution ticket before releasing a lease.
        self.free.append(value['slot'])

    def acquire(self, key, loader):
        def load():
            slot=self.free.pop()
            try:
                if self.virtual:self.virtual.commit_through((slot+1)*self.stride)
                payload=loader(self.data[slot])
                return dict(slot=slot,data=self.data[slot],payload=payload)
            except BaseException:
                self.free.append(slot)
                raise
        return self.cache.acquire(key,self.stride,load)

    def retain(self):
        if self.policy in ('retained','reuse'):
            self.cache.freeze_retention()

    def close(self):
        self.cache.close()
        self.data=None
        if self.virtual:self.virtual.close()
        self.reservation.close()

