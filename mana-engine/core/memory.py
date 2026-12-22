"""Process measurements are separate from algorithm-managed allocation budgets."""
import ctypes
import os


def available_memory():
    """Available physical and commit bytes, without changing process limits."""
    snapshot = physical_memory_status()
    return {key: snapshot[key] for key in ("physical", "commit")}


def physical_memory_status():
    """Host-visible RAM capacity and current headroom in bytes."""
    if os.name == 'nt':
        class Status(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[
                (n,ctypes.c_ulonglong) for n in ('total_physical','available_physical','total_commit',
                    'available_commit','total_virtual','available_virtual','available_extended')]
        value=Status();value.length=ctypes.sizeof(value)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):raise ctypes.WinError()
        return dict(total_bytes=value.total_physical,physical=value.available_physical,commit=value.available_commit)
    from pathlib import Path
    values={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    available=values.get('MemAvailable',values['MemFree'])
    total=values['MemTotal']
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if not line.startswith("0::/"):
            continue
        member = Path(line[4:])
        if ".." in member.parts:
            break
        scope = root / member
        while True:
            try:
                limit = (scope / "memory.max").read_text().strip()
                if limit != "max":
                    total = min(total, int(limit))
                    used = int((scope / "memory.current").read_text())
                    available = min(available, max(0, int(limit) - used))
            except FileNotFoundError:
                pass
            if scope == root:
                break
            scope = scope.parent
        break
    # This Linux planning value is conservative resident headroom.
    return dict(total_bytes=total,physical=available,commit=available)


def parse_gib(value):
    """CLI capacity: a finite nonnegative GiB count or automatic selection."""
    import math
    if value.lower()=='auto':return None
    result=float(value)
    if not math.isfinite(result) or result<0:raise ValueError('expected nonnegative GiB or auto')
    return result


def dedicated_free_memory(torch, free):
    """Clamp CUDA free bytes to the dedicated-device reading, also under WSL."""
    import subprocess
    import shutil
    from pathlib import Path
    try:
        device=str(torch.cuda.current_device())
        visible=os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible:device=visible.split(',')[int(device)].strip()
        binary=shutil.which('nvidia-smi') or 'nvidia-smi'
        if os.name!='nt' and binary=='nvidia-smi' and Path('/usr/lib/wsl/lib/nvidia-smi').exists():
            binary='/usr/lib/wsl/lib/nvidia-smi'
        result=subprocess.run([binary,'--query-gpu=memory.free','--format=csv,noheader,nounits',
            '-i',device],capture_output=True,text=True,timeout=5,check=True,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return min(free,int(result.stdout.strip())*2**20)
    except (OSError,ValueError,subprocess.SubprocessError):
        if os.name=='nt':raise RuntimeError('Cannot determine dedicated free VRAM; specify an explicit GPU cache capacity')
        return free


def inference_capacity(torch,ram_gib,gpu_gib,*,receipt=None):
    """None selects currently available capacity; no allocator/process hard cap.

    Arena capacity remains finite and accounted. Unused host slots are only
    virtually reserved. WDDM needs space for late native/allocator allocations
    and desktop activity across requests, beyond the budgeted operator workspace.
    """
    from mana_engine.core.budget import size_bytes
    torch.cuda.init();free,total=torch.cuda.mem_get_info()
    cuda_free=free;driver=None;reserve=256*2**20;memory=None
    if gpu_gib is None:
        # WDDM's CUDA free count may include space occupied by other processes
        # that the OS can page out. Stay within actual dedicated free memory.
        free=dedicated_free_memory(torch,free)
        dedicated_free=free
        if os.name=='nt':
            from mana_engine.core.windows_gpu import query_budget
            driver=query_budget(torch.cuda.current_device())
            if driver['available']:
                free=min(free,max(0,driver['budget_bytes']-driver['usage_bytes']))
            # Conservative automatic policy, not an allocation hard limit.
            # Reserve up to 4 GiB on desktop cards for repeated prefills with
            # retained native graph state; this is headroom, not a driver guarantee.
            reserve=max(2**30,min(4*2**30,total//6))
        else:reserve=512*2**20
        # Restore PyTorch's default if an earlier model in this process used
        # a smaller explicit fraction. This adds no limit below device size.
        torch.cuda.set_per_process_memory_fraction(1.0)
        gpu=max(0,free-reserve)
    else:
        dedicated_free=None
        gpu=size_bytes(gpu_gib,2**30)
        if gpu>free-256*2**20:raise MemoryError('VRAM budget exceeds currently available memory minus 256 MiB headroom')
        torch.cuda.set_per_process_memory_fraction(gpu/total)
    if ram_gib is None:
        memory=available_memory()
        # WDDM GPU allocations also consume system commit. Capacity is chosen
        # before model tensors are allocated, so reserve their backing here;
        # physical RAM and commit are independent constraints.
        commit_reserve=gpu if os.name=='nt' else 0
        ram=max(0,min(memory['physical'],memory['commit']-commit_reserve)-8*2**30)
    else:ram=size_bytes(ram_gib,2**30)
    if receipt is not None:
        receipt.update(policy='automatic-capacity-v2',ram_auto=ram_gib is None,gpu_auto=gpu_gib is None,
            ram_bytes=ram,gpu_bytes=gpu,cuda_free_bytes=cuda_free,gpu_total_bytes=total,
            dedicated_free_bytes=dedicated_free,admissible_free_bytes=free,
            gpu_headroom_bytes=reserve,windows_budget=driver,host_available=memory,
            scope='managed capacity; external allocations and background applications can change after this snapshot')
    return ram,gpu


def process_memory(handle=None):
    if os.name != "nt":
        from pathlib import Path
        proc = Path("/proc") / ("self" if handle is None else str(int(handle))) / "status"
        fields = {"VmHWM:": "process_peak_working_set_bytes", "VmRSS:": "process_working_set_bytes",
                  "RssAnon:": "process_anonymous_resident_bytes", "VmSwap:": "process_swap_bytes"}
        result = {}
        for line in proc.read_text().splitlines():
            parts = line.split()
            if parts and parts[0] in fields:
                result[fields[parts[0]]] = int(parts[1]) * 1024
        return result
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage",
            "PeakPagefileUsage", "PrivateUsage")]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    lib = ctypes.WinDLL("psapi", use_last_error=True)
    lib.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    if not lib.GetProcessMemoryInfo(ctypes.c_void_p(-1 if handle is None else handle), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"process_peak_working_set_bytes": counters.PeakWorkingSetSize,
            "process_peak_commit_bytes": counters.PeakPagefileUsage,
            "process_current_private_bytes": counters.PrivateUsage}
