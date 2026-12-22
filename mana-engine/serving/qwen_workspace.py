"""Size the interactive long-context MTP working set on the selected device."""
import os
import subprocess


def free_device_bytes():
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0].strip()
    try:
        reply = subprocess.run(['nvidia-smi', '-i', device, '--query-gpu=memory.free',
                                '--format=csv,noheader,nounits'], timeout=5, check=True,
                               capture_output=True, text=True,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return int(reply.stdout.strip()) * 2**20
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def load_model(factory, path, **options):
    context = options['context']
    cap = options['gpu_gib']
    if not options.get('mtp_model') or options['gpu_mode'] != 'single' or context <= 8192 or cap is None:
        return factory(path, **options)
    # Bound the context x prefill-batch working set as the configured window grows.
    chunk = max(128, (8192 * 4096 // context) // 128 * 128)
    options['chunk'] = min(4096, chunk)
    before = free_device_bytes()
    if before is None:
        return factory(path, **options)
    gib = 2**30
    probe = min(1.0, cap)
    model = factory(path, **dict(options, gpu_gib=probe))
    try:
        free = free_device_bytes()
        if free is not None:
            reserve = model.plan['gpu_reserve_bytes']
            probe_bytes = int(probe * gib)
            # Both the target and draft are now resident. Honor the user's cap
            # across allocations and leave dedicated space for the active graph.
            extra = min(free - reserve, int(cap * gib) - max(0, before-free))
            quantum = 256 * 2**20
            selected = min(cap, (probe_bytes + max(0, extra)) // quantum * quantum / gib)
            if selected > probe:
                model.close()
                try:
                    model = factory(path, **dict(options, gpu_gib=selected))
                except (MemoryError,RuntimeError) as exc:
                    if not isinstance(exc,MemoryError) and not any(s in str(exc).lower()
                            for s in ('allocation','out of memory','headroom')):
                        raise
                    model = factory(path, **dict(options, gpu_gib=probe))
                else:
                    remaining = free_device_bytes()
                    if remaining is not None and remaining < reserve:
                        model.close()
                        model = factory(path, **dict(options, gpu_gib=probe))
        model.capacity_plan.update(requested_gpu_upper_bytes=int(cap*gib),
                                   prefill_batch_tokens=options['chunk'],
                                   gpu_cache_sizing='target_and_draft_loaded')
        return model
    except BaseException:
        model.close()
        raise
