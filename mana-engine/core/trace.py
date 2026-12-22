"""Fixed-route replay. Acceptance/window counterfactuals are deliberately not invented."""
import json
from pathlib import Path

from mana_engine.core.cache import TierCache
from mana_engine.core.planner import Planner, Strategies


def read_trace(path):
    with Path(path).open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    metadata = next((row for row in rows if row.get("type") == "metadata"), None)
    if not metadata or metadata.get("schema") not in ("mana_engine-live-v1", "mana-live-v1"):
        raise ValueError("unsupported trace schema")
    return metadata, [row for row in rows if row.get("type") == "layer"]


def replay(path, strategy="all", ram_bytes=32*2**20, gpu_bytes=16*2**20,
           profile=None, cpu_workers=2, io_workers=2):
    meta, rows = read_trace(path)
    if not rows:
        raise ValueError("empty routing trace")
    layers = max(row["layer"] for row in rows) + 1
    size = int(meta["expert_bytes"])
    keys = {(row["layer"], int(e)) for row in rows for ids in row["ids"] for e in ids}
    strategies = Strategies.named(strategy)
    planner = Planner(strategies, layers, {k: size for k in keys}, cpu_workers)
    if profile:
        for name, value in profile.items():
            if name in planner.cost.snapshot():
                planner.cost.observe(name, float(value))
    ram = TierCache(ram_bytes, lambda k: planner.score(k, "ram"),
                    quotas=None if strategies.cache else planner.quotas(ram_bytes))
    gpu = TierCache(gpu_bytes, lambda k: planner.score(k, "gpu"),
                    quotas=None if strategies.cache else planner.quotas(gpu_bytes))
    cpu_lanes = [0.0]*cpu_workers
    io_lanes = [0.0]*io_workers
    stage_lanes = [0.0]*io_workers
    copy_lane, gpu_lane, now = 0.0, 0.0, 0.0
    read_bytes = hits_ram = hits_gpu = prefetches = useful = late = 0
    history = {}
    def disk(earliest):
        lane = min(range(io_workers), key=io_lanes.__getitem__)
        done = max(earliest, io_lanes[lane]) + size/2**20*planner.cost.io_ms_mb
        io_lanes[lane] = done
        return done
    for row in rows:
        layer = row["layer"]
        planner.current_layer = layer
        for entry in ram.entries.values():
            if entry.value <= now:
                entry.ready = True
        predictions = [((layer+1, e), 0.6, 1) for e in history.get(layer+1, ())
                       if (layer+1, e) in keys]
        for key in planner.prefetch_candidates(predictions, 0):
            if key in ram.entries:
                continue
            entry = ram.reserve(key, size, prefetch=True)
            if entry:
                entry.value = disk(now)
                read_bytes += size
                prefetches += 1
        groups = {}
        for token, ids in enumerate(row["ids"]):
            for expert in ids:
                groups.setdefault((layer, int(expert)), []).append(token)
        for key, tokens in groups.items():
            planner.touch(key, len(tokens))
        history[layer] = [key[1] for key in groups]
        places = planner.placements(groups, set(gpu.entries), gpu_bytes >= size)
        leases = []
        finishes = []
        for key, tokens in groups.items():
            ge = gpu.acquire(key) if places[key] == "gpu" else None
            re = None
            staging = None
            if ge:
                hits_gpu += 1
                ready = now
            else:
                re = ram.acquire(key)
                if re:
                    hits_ram += 1
                    ready = max(now, re.value)
                    if re.prefetched and not getattr(re, "consumed", False):
                        useful += 1
                        late += int(re.value > now)
                        re.consumed = True
                else:
                    re = ram.reserve(key, size, pin=True)
                    if re:
                        re.value = disk(now)
                        ready = re.value
                    else:
                        staging = min(range(io_workers), key=stage_lanes.__getitem__)
                        ready = disk(max(now, stage_lanes[staging]))
                    read_bytes += size
            place = places[key]
            if place == "gpu" and ge is None:
                ge = gpu.reserve(key, size, pin=True)
                if ge:
                    copy_lane = max(copy_lane, ready) + size/2**20*planner.cost.h2d_ms_mb
                    ready = copy_lane
                    gpu.publish(ge, ready)
                else:
                    place = "cpu"
            if place == "gpu":
                done = max(gpu_lane, ready) + len(tokens)*planner.cost.gpu_ms_row
                gpu_lane = done
            else:
                lane = min(range(cpu_workers), key=cpu_lanes.__getitem__)
                done = max(cpu_lanes[lane], ready) + len(tokens)*planner.cost.cpu_ms_row
                cpu_lanes[lane] = done
            if staging is not None:
                stage_lanes[staging] = done
            leases.append((re, ge))
            finishes.append(done)
        now = max([now]+finishes)
        for re, ge in leases:
            if re:
                re.ready = True
                ram.release(re)
            if ge:
                gpu.release(ge)
    return {"measurement": "simulation", "strategy": strategy,
            "simulated_expert_path_ms": now, "expert_read_bytes": read_bytes,
            "ram_hits": hits_ram, "gpu_hits": hits_gpu, "prefetch_issued": prefetches,
            "prefetch_used": useful, "prefetch_late": late,
            "ram_cache_peak_bytes": ram.peak, "gpu_cache_peak_bytes": gpu.peak,
            "staging_reserved_bytes": size*io_workers,
            "cost_model": planner.cost.snapshot(),
            "limitations": ["Fixed recorded routing and grouping; no counterfactual MTP or chunk resizing.",
                            "Excludes attention, dense layers, host overhead, and prediction compute.",
                            "Transfer/compute durations are estimates; use live ablations to confirm.",
                            "RAM/GPU arguments are expert-cache capacities, unlike run's total managed budgets."]}
