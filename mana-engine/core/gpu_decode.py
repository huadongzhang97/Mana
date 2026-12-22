"""Leased decode submission without a host fence after every expert batch.

All expert results remain in their original order. CUDA events own weight
leases until device consumption completes, including exception paths.
"""
from mana_engine.core.execution import WeightLease, submit_expert


class DecodePipeline:
    def __init__(self,store,executor,torch,backend):
        self.store,self.executor,self.torch,self.backend=store,executor,torch,backend
        self.mode='async'
        self.pending=[]

    def drain(self):
        while self.pending:
            self.pending[0].close();self.pending.pop(0)

    def _submit(self,layer,experts,block,inputs):
        leases=[]
        try:
            for expert in experts:
                _,lease=self.store.acquire(layer,expert);leases.append(lease)
            owner=WeightLease(leases,lambda:[lease.close() for lease in leases])
            ticket=submit_expert(self.executor,block,owner,inputs,'cuda')
            self.pending.append(ticket)
            return ticket.completion.value
        except BaseException:
            self.torch.cuda.current_stream().synchronize()
            for lease in leases:lease.close()
            raise

    def run(self,layer,experts,block,x,weights=None):
        # The next gate's CPU route extraction has already fenced the previous
        # layer, allowing leases to retire without stalling GPU work here.
        self.drain()
        self.executor.asynchronous=True
        try:
            return self._submit(layer,experts,block,x if weights is None else (x,weights))
        except BaseException:
            self.drain()
            raise

    def close(self):
        self.drain()
