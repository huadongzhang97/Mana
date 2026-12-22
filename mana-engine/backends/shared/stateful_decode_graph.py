"""CUDA graph segment with a one-time transaction for capture warmup.

The graph mutates persistent CUDA state in place. Warmup must not advance that
state: its original bytes are restored before the first real replay. Subsequent
replays require no state copies. Owners must keep the state addresses stable.
"""
from mana_engine.backends.shared.hf_decode_graph import CudaGraphSegment


class StatefulCudaGraphSegment(CudaGraphSegment):
    def __init__(self, torch, function, states, *, commit_first_replay=True, **kwargs):
        super().__init__(torch, function, **kwargs)
        self.states = tuple(states)
        self.commit_first_replay = bool(commit_first_replay)
        self.state_identity = tuple((x.data_ptr(), tuple(x.shape), x.dtype) for x in self.states)
        if not self.states or any(not x.is_cuda for x in self.states):
            raise ValueError('stateful graph requires persistent CUDA state')

    def __call__(self, *inputs):
        if tuple((x.data_ptr(), tuple(x.shape), x.dtype) for x in self.states) != self.state_identity:
            raise RuntimeError('stateful graph storage changed')
        if self.graph is not None:
            return super().__call__(*inputs)
        snapshots = tuple(x.clone() for x in self.states)
        try:
            # The ordinary segment performs warmup and its first replay. Their
            # state changes are discarded; only the replay below is committed.
            super().__call__(*inputs)
        except BaseException:
            # Warmup may have queued mutations on a side stream before raising.
            self.torch.cuda.synchronize(self.states[0].device)
            raise
        finally:
            for state, snapshot in zip(self.states, snapshots):
                state.copy_(snapshot)
        try:
            self.graph.replay()
        finally:
            if not self.commit_first_replay:
                # Compiled owners need valid outputs for subsequent capture,
                # but no state advancement while building the program. Reuse
                # the warmup snapshot instead of holding a second state bank.
                for state, snapshot in zip(self.states, snapshots):
                    state.copy_(snapshot)
        return self.outputs

    def close(self, synchronize=True):
        super().close(synchronize)
        self.states = ()
