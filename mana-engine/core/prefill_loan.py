"""Scoped activation storage for the layer-major Torch expert executors.

Only use rows that are idle for this layer. A live decoder, active lease or
missing host mirror disqualifies a warm row. No encoded expert is discarded.
"""
from contextlib import contextmanager, nullcontext
from mana_engine.core.execution import cuda_context_failed
import math
import os


class WindowLoan:
    def __init__(self, store, layer, *, limit=None):
        self.store, self.layer = store, layer
        self.gpu = getattr(store, 'gpu', None)
        self.host = getattr(store, 'host', None)
        self.rows = []
        self.offset = 0
        self.limit = limit

    def __enter__(self):
        gpu = self.gpu
        if (not hasattr(gpu, 'free') or not hasattr(self.host, 'free')
                or getattr(gpu, 'loan_slots', 0) or os.environ.get('MANA_ENGINE_PREFILL_REUSE') == '0'):
            self.limit = 0
            return self
        # Leave enough unpinned rows for demand and the two staging buffers.
        maximum = min(gpu.slots//4, max(0, self.host.slots//4), 16)
        groups = getattr(getattr(self.store, 'index', None), 'groups', None)
        # Layer-packed indexes (MiniMax) have one group per layer. HF
        # and DeepSeek original weights have one group per expert.
        total = getattr(self.store, 'expert_rows', None)
        if total is None and groups:
            total = len(groups)
        if total and gpu.slots >= total:
            maximum = 0
        self.limit = maximum if self.limit is None else min(maximum, self.limit)
        return self

    def _take(self, count):
        gpu, host = self.gpu, self.host
        if count > self.limit - len(self.rows):
            return False
        cache, mirror = gpu.cache.cache, host.cache.cache
        with cache.lock, mirror.lock:
            # Keep whole rows and a byte-contiguous extent. Never assemble
            # a tensor across a pinned, in-flight or currently routed row.
            if count == 1 and gpu.free:
                start = gpu.free[-1]
                available = {start: (None, None)}
            else:
                available = {slot: (None, None) for slot in gpu.free}
                start = None
                if count > 1:
                    for slot in reversed(gpu.free):
                        if all(i in available for i in range(slot, slot+count)):
                            start = slot
                            break
                if start is None:
                    for entry in cache.entries.values():
                        if entry.key[0] == self.layer or entry.pins or not entry.ready:
                            continue
                        original = mirror.entries.get(entry.key)
                        if (original is None or not original.ready or original.pins
                                or original.size != gpu.stride):
                            continue
                        slot = entry.value['slot']
                        available[slot] = (entry, original)
                        if count == 1:
                            start = slot
                            break
                    if count > 1:
                        run = 0
                        for slot in range(gpu.slots):
                            run = run+1 if slot in available else 0
                            if run == count:
                                start = slot+1-count
                                break
                if start is None:
                    return False
            for slot in range(start, start+count):
                entry, original = available[slot]
                if entry is None:
                    if gpu.free[-1] == slot:
                        gpu.free.pop()
                    else:
                        gpu.free.remove(slot)
                    cache.budget -= gpu.stride
                else:
                    # Pin both copies without changing the eviction order.
                    used, old = entry.used, original.used
                    cache.acquire(entry.key)
                    mirror.acquire(original.key)
                    entry.used, original.used = used, old
                self.rows.append((slot, entry, original))
            gpu.loan_slots = len(self.rows)
            self.offset = 0
            return True

    def _on_device(self, torch, device):
        target = torch.device(device)
        owner = self.gpu.data.device
        if target.type == 'cuda' and target.index is None:
            return owner.type == 'cuda' and owner.index == torch.cuda.current_device()
        return target == owner

    def empty(self, torch, shape, device, dtype, *, zero=False, fallback=True):
        size = math.prod(shape) * dtype.itemsize if self.limit else 0
        value = None
        if size and self.gpu.stride % 256 == 0 and self._on_device(torch, device):
            stride = self.gpu.stride
            count = (size + stride - 1)//stride
            if (self.rows and self.offset + size <= stride) or self._take(count):
                slot = self.rows[-count][0]
                raw = self.gpu.data.narrow(0, slot, count).view(-1)
                value = raw[self.offset:self.offset+size].view(dtype).reshape(shape)
                self.offset += (size + 255) & ~255
                self.offset -= (count-1)*stride
        if value is None:
            if not fallback:
                return None
            value = torch.empty(shape, device=device, dtype=dtype)
        return value.zero_() if zero else value

    def boundary(self, torch, template):
        if not self.limit:
            return None
        dst = self.empty(torch, template.shape, template.device, template.dtype, fallback=False)
        if dst is not None:
            self.gpu.loan_boundary_bytes = (getattr(self.gpu, 'loan_boundary_bytes', 0)
                                            + dst.numel() * dst.element_size())
        return dst

    def residual(self, torch, left, right):
        """Keep an attention boundary live alongside routed expert payloads.

        Addition writes directly to its final slice. The following FFN consumes
        this slice and creates an independent layer output before loan return.
        """
        if (not self.limit or left.shape != right.shape or left.dtype != right.dtype
                or left.device != right.device or left.requires_grad or right.requires_grad):
            return left + right
        dst = self.boundary(torch, left)
        if dst is None:
            return left + right
        torch.add(left, right, out=dst)
        return dst

    def __exit__(self, exc_type, exc, tb):
        # Never republish a row after a failed device fence. Only process
        # teardown can reclaim the quarantined storage in this case.
        if not self.rows or cuda_context_failed(exc):
            return
        gpu, host = self.gpu, self.host
        # The output reduction runs on the current stream. The upload stream
        # may immediately claim a returned row, so finish the reduction first.
        gpu.torch.cuda.current_stream(gpu.data.device).synchronize()
        error = None
        warm = 0
        for slot, entry, original in reversed(self.rows):
            if entry is None:
                gpu.free.append(slot)
                gpu.cache.cache.budget += gpu.stride
            else:
                try:
                    gpu.data[slot].copy_(original.value['data'], non_blocking=False)
                except BaseException as failure:
                    # Never publish activation bytes under an expert key.
                    gpu.cache.cache.release(entry)
                    gpu.cache.cache.abort(entry)
                    error = error or failure
                    continue
                finally:
                    host.cache.cache.release(original)
                gpu.cache.cache.release(entry)
                warm += 1
        gpu.loan_slots = 0
        gpu.loan_peak_bytes = max(getattr(gpu, 'loan_peak_bytes', 0), len(self.rows)*gpu.stride)
        gpu.loan_restored_bytes = getattr(gpu, 'loan_restored_bytes', 0) + warm*gpu.stride
        self.rows.clear()
        if error is not None:
            raise error


@contextmanager
def routed_inputs(store, layer, x, maximum, *, owner=None):
    """Gather each expert's input on the consuming stream. No returned view
    survives the expert loop. Keep single-token and autograd runs untouched.
    """
    if (x.shape[0] <= 1 or not getattr(x, 'is_cuda', False) or x.requires_grad
            or not hasattr(getattr(store, 'gpu', None), 'free')):
        yield lambda rows: x[rows]
        return
    t = store.gpu.torch
    with (nullcontext(owner) if owner is not None else WindowLoan(store, layer)) as loan:
        # Reuse the same area for every ordered expert in the current layer.
        # Do not add a fallback slab on top of the ordinary allocator.
        if not loan.limit or maximum * x[0].numel() * x.element_size() > loan.limit*store.gpu.stride:
            yield lambda rows: x[rows]
            return
        block = loan.empty(t, (maximum, *x.shape[1:]), x.device, x.dtype, fallback=False)
        if block is None:
            yield lambda rows: x[rows]
            return
        def gather(rows):
            return t.index_select(x, 0, rows, out=block[:len(rows)])
        yield gather
