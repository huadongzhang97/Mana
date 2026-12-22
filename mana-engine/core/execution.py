"""Weight lifetime contract shared by synchronous and asynchronous executors.

A backend must reject unsupported layouts before submission. submit() either
returns a Completion owning all pending work, or raises with no pending work.
Completion.done() must remain false until every device consumer has stopped,
including on error; a host enqueue acknowledgement is not a completion event.
"""
import threading
import time
from typing import Protocol

from mana_engine.core.weights import WeightBlock


def cuda_context_failed(error):
    """CUDA reports these asynchronous failures again on subsequent calls.

    Match the runtime diagnostic, not recoverable allocation failures, host
    timeouts, or an ordinary exception from a completion callback.
    """
    if not isinstance(error, RuntimeError):
        return False
    message = str(error).lower()
    return 'cuda error:' in message and any(reason in message for reason in (
        'an illegal memory access was encountered', 'device-side assert triggered',
        'unspecified launch failure', 'the launch timed out and was terminated',
    ))


class Completion(Protocol):
    def result(self, timeout=None): ...
    def done(self) -> bool: ...


class ExpertExecutor(Protocol):
    def supports(self, block: WeightBlock, device: str) -> bool: ...
    def submit(self, block: WeightBlock, value, inputs, device: str) -> Completion: ...


class CudaCompletion:
    """GPU tensor usable on the issuing stream; lease stays live until event.

    Access to value only enqueues dependent GPU work. result() is the host
    completion boundary required by ExecutionTicket; done() never means merely
    that the kernel was submitted.
    """
    def __init__(self,torch,value):
        self.value=value
        self.event=torch.cuda.Event()
        self.event.record(torch.cuda.current_stream())

    def done(self):return self.event.query()

    def result(self,timeout=None):
        if timeout is not None:
            deadline=time.monotonic()+max(0,timeout)
            while not self.done():
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('CUDA event has not completed; lease retained')
                time.sleep(min(.001,remaining))
        self.event.synchronize()
        return self.value


class WeightLease:
    def __init__(self, value, release):
        self.value, self._release = value, release
        self._busy = self._closed = False
        self._lock = threading.RLock()

    def close(self):
        with self._lock:
            if self._busy:
                raise RuntimeError("weight lease is still used by an execution")
            if not self._closed:
                self._release()
                self.value = None
                self._closed = True

    def _claim(self):
        with self._lock:
            if self._closed or self._busy:
                raise RuntimeError("weight lease is closed or already submitted")
            self._busy = True

    def _finish(self):
        with self._lock:
            self._busy = False
            self.close()


class ExecutionTicket:
    def __init__(self, completion, lease, inputs):
        self.completion, self.lease, self.inputs = completion, lease, inputs
        self._lock = threading.Lock()

    def result(self, timeout=None):
        try:
            value = self.completion.result(timeout)
        except BaseException as error:
            # A poisoned event cannot be queried. Preserve the original error
            # and keep its input and weight lease quarantined.
            if not cuda_context_failed(error):
                self._release_if_done()
            raise
        else:
            self._release_if_done()
            return value

    def _release_if_done(self):
        if self.completion.done():
            with self._lock:
                if self.lease is not None:
                    self.lease._finish()
                    self.lease = self.inputs = None

    def close(self):
        self.result()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def submit_expert(executor, block, lease, inputs, device="cpu"):
    """Transfer a lease to a ticket. Unsupported formats leave it with caller."""
    if not executor.supports(block, device):
        raise ValueError("executor does not support weight block %s on %s" % (block.key, device))
    lease._claim()
    try:
        completion = executor.submit(block, lease.value, inputs, device)
    except BaseException:
        lease._finish()
        raise
    return ExecutionTicket(completion, lease, inputs)
