"""GPU-only descriptor replacement at a drained native window boundary."""
import ctypes
import time

from mana_engine.backends.shared.hf_expert_descriptor import CachedExpertPayload
from mana_engine.backends.gpt_oss.hf_gpt_placement import GpuPlacementError, GpuPlacementPlan, GpuPlacementResult


def replace_gpu(epoch, plan, invalidate, publish):
    """Retain the complete CPU epoch; mutate only named GPU slot owners.

    `invalidate` must reject work in flight and make native begin fail BEFORE
    any descriptor's weight storage can be overwritten. `publish` patches the
    existing device table, synchronizes its stream, and re-enables begin only
    on success. Any failure is fail-closed, with all remaining/new epoch pins
    retained for the caller's normal native-drain-before-epoch-close path.
    """
    if not isinstance(plan, GpuPlacementPlan):
        raise TypeError('expected a GPU placement plan')
    epoch.validate()
    store = epoch.store
    gpu, host = store.gpu.cache.cache, store.host.cache.cache
    started = time.perf_counter()
    before = store.upload_bytes
    admitted, evicted = [], []
    def result():
        return GpuPlacementResult(tuple(admitted), tuple(evicted),
            store.upload_bytes-before, time.perf_counter()-started)
    if not plan.admissions:
        return result()
    victims = plan.evictions
    incoming = tuple(a.key for a in plan.admissions)
    with gpu.lock, host.lock:
        if (frozenset(gpu.entries) != plan.resident_keys
                or frozenset(epoch.gpu_keys) != plan.resident_keys):
            raise ValueError('stale resident GPU placement plan')
        if (len(set(victims)) != len(victims) or len(set(incoming)) != len(incoming)
                or set(victims) & set(incoming)
                or len(gpu.entries)-len(victims)+len(incoming) > store.gpu.slots):
            raise ValueError('invalid bounded GPU replacement set')
        for admission in plan.admissions:
            key = admission.key
            if (key in epoch.gpu_keys or key not in epoch.cpu_keys
                    or admission.encoded_bytes != sum(s.nbytes for s in store.index.groups[key].values())):
                raise ValueError('GPU admission requires an owned original encoded RAM expert')
        for key in victims:
            if key not in epoch.cpu_keys or gpu.entries[key].pins != 1:
                raise ValueError('GPU victim must have a CPU fallback and exactly its epoch pin')
        if plan.copy_bytes != sum(a.encoded_bytes for a in plan.admissions):
            raise ValueError('invalid GPU replacement copy accounting')
    clear = (ctypes.c_int32*len(victims))(*(l*epoch.experts+e for l, e in victims))
    slots = (ctypes.c_int32*len(incoming))(*(l*epoch.experts+e for l, e in incoming))
    rows = (ctypes.c_uint64*(9*len(incoming)))()
    try:
        store.reap(force=True)
        store.uploader.flush()
        hybrid = getattr(store, '_hybrid', None)
        if hybrid is not None:
            hybrid._wait_output_dma()
        epoch.validate()
        # Keep patch source buffers reachable even if publication's CUDA fence
        # fails. No native token is allowed until the commit has succeeded.
        epoch._gpu_patch_owners = (clear, slots, rows)
        invalidate()
        epoch._admission_failed = True
        for key in victims:
            entry, _, _ = epoch._entries['gpu'][key]
            with gpu.lock:
                pin = next(i for i, (raw, owned) in enumerate(epoch._pins)
                           if raw is gpu and owned is entry)
                gpu.release(entry)
                epoch._pins.pop(pin)  # Commit each release before another may fail.
                gpu.abort(entry)
                del epoch._entries['gpu'][key]
                epoch.gpu_keys.remove(key)
            offset = (key[0]*epoch.experts+key[1])*9
            epoch.gpu_table[offset:offset+9] = (0,)*9
            evicted.append(key)
        for index, key in enumerate(incoming):
            with store.expert(*key) as payload:
                with gpu.lock:
                    original = gpu.entries.get(key)
                    if original is None or not original.ready:
                        raise RuntimeError('GPU admission has no published encoded entry')
                    used = original.used
                    entry = gpu.acquire(key)
                    if entry is not None:
                        entry.used = used  # Ownership does not add a second route hit.
                    if entry is not original:
                        if entry is not None:
                            gpu.release(entry)
                        raise RuntimeError('GPU generation changed while pinning admission')
                    try:
                        epoch._pins.append((gpu, entry))
                    except BaseException:
                        gpu.release(entry)
                        raise
                # Ownership precedes projection creation and native publication.
                epoch._entries['gpu'][key] = (entry, entry.generation, entry.value)
                epoch.gpu_keys.add(key)
                if not isinstance(payload, CachedExpertPayload):
                    payload = CachedExpertPayload(payload)
                gate = store.kernels._cached_projection(payload, 'gate_up_proj')
                down = store.kernels._cached_projection(payload, 'down_proj')
                if ((gate.rows, gate.columns, gate.bits) != (2*epoch.intermediate, epoch.hidden, 4)
                        or (down.rows, down.columns, down.bits) != (epoch.hidden, epoch.intermediate, 4)
                        or gate.device != down.device or gate.device.type != 'cuda'):
                    raise ValueError('incompatible GPU admission projection')
                pointers = tuple(gate.pointers)*2+tuple(down.pointers)
                if (len(pointers) != 9 or any(type(p) is not int or not 0 <= p < 2**64 for p in pointers)
                        or any(not pointers[i] for i in (0, 1, 3, 4, 6, 7))):
                    raise ValueError('invalid GPU admission pointers')
                rows[index*9:index*9+9] = pointers
                offset = (key[0]*epoch.experts+key[1])*9
                epoch.gpu_table[offset:offset+9] = pointers
                admitted.append(key)
        # All expert uploads can share one final fence. Never fence per expert.
        store.reap(force=True)
        store.uploader.flush()
        for tier, raw in (('cpu', host), ('gpu', gpu)):
            with raw.lock:
                if tier == 'cpu' and (raw.generation, len(raw.entries)) != epoch._versions[tier]:
                    raise RuntimeError('CPU epoch changed during GPU-only replacement')
                if tier == 'gpu' and set(raw.entries) != epoch.gpu_keys:
                    raise RuntimeError('unexpected GPU entry appeared during replacement')
                for key, (entry, generation, value) in epoch._entries[tier].items():
                    if (raw.entries.get(key) is not entry or entry.generation != generation
                            or entry.value is not value or not entry.ready or entry.pins <= 0):
                        raise RuntimeError('resident owner changed during GPU-only replacement')
        if store.upload_bytes-before != plan.copy_bytes:
            raise RuntimeError('GPU replacement copied an unexpected number of bytes')
        epoch._versions['gpu'] = (gpu.generation, len(gpu.entries))
        publish(clear, len(victims), slots, rows, len(incoming))
        epoch._admission_failed = False
        epoch._gpu_patch_owners = ()
        return result()
    except BaseException as exc:
        # A projection failure or uncertain CUDA drain must not turn an old
        # descriptor into a dangling live table. Native invalidation and the
        # epoch guard both remain set until close/reset drains and rebuilds.
        epoch._admission_failed = True
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise GpuPlacementError('resident GPU admission failed: '+str(exc), result()) from exc
