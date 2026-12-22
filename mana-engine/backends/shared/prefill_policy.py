"""Choose the largest graph to allocate. Per-request scheduling lives in the runner."""
MIB = 1 << 20


def layer_free_floor():
    """Conservative pre-load floor. Final allocation uses the worker's CUDA devices."""
    import os
    import subprocess
    try:
        result = subprocess.run(['nvidia-smi','--query-gpu=memory.free',
                                 '--format=csv,noheader,nounits'],
                                capture_output=True,text=True,timeout=10,check=True,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        values = [int(value) for value in result.stdout.splitlines() if value.strip()]
        return min(values)*MIB if values and min(values)>0 else None
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def graph_width(base, *, context, free, dense, cache, reserve, auto_gpu, expert_bytes, hidden,
                layers, eligible):
    """Conservative workspace admission. Explicit widths bypass this estimate."""
    if not eligible or not free or not 8192 <= context <= 20480 or base != 4096:
        return base
    if min(hidden, layers, expert_bytes) <= 0:
        return base
    # Leave room for encoded dense weights, the device cache, and an expanded
    # graph. The executor also probes the actual footprint before committing
    # automatic cache space. Large banks benefit from a narrower multi-pass graph.
    large = expert_bytes >= 96 * 1024 * MIB
    if large and context > 12288:
        return base
    floor_mib = 22816 if context > 12288 else 22720 if large else 22560
    bank = min(expert_bytes, max(3072*MIB, expert_bytes//16)) if auto_gpu else cache
    scratch = 8192*hidden*32 + context*layers*hidden*2
    if free < max(floor_mib*MIB, dense+bank+scratch+reserve):
        return base
    return 8192


def checkpoint_limit(*, context, free, plan):
    """Account for device and host snapshots together, including mutable roots.

    Size against the narrow graph as auto width can shrink for long prompts.
    Allow the entire snapshot to spill, without spending the RAM reserve or
    borrowing the expert cache budget. A limit does not allocate any storage.
    """
    gib = 1024 * MIB
    headroom = max(0, free - plan['ram_cache_bytes'] - plan['ram_headroom_bytes'])
    chunks = (context + 4095) // 4096
    return max(gib, min(4 * gib, headroom, chunks * gib))
