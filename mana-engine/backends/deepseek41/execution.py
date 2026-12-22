"""Resolve native execution switches without changing the parent environment."""
import math

GIB=2**30
MIB=2**20
PREFILL_FLAGS=('MANA_ENGINE_PREFILL_PIPELINE','MANA_ENGINE_PREFILL_GPU_FILTER','MANA_ENGINE_PREFILL_WORKSET','MANA_ENGINE_PREFILL_PAGED_ROWS','MANA_ENGINE_PREFILL_REUSE')
MAPPING_FLAGS=('MANA_ENGINE_MANAGED_UNMAP',)
OPTIONAL_PREFILL_FLAGS=('MANA_ENGINE_PREFILL_AHEAD','MANA_ENGINE_PREFILL_FULL_WINDOW')
SUPPLY_FLAGS=('MANA_ENGINE41_SUPPLY_MAILBOX','MANA_ENGINE41_PIN_RECYCLE','MANA_ENGINE41_PREFILL_HANDOFF')


def resolve_execution(plan, *, mode, full_expert_bytes, cpu_experts, prepared_supported,
                      free_ram, environ, cpu_cache_mib=None, prepare_ms=None, short_prefix_supported=False,max_cpu_experts=6,architecture=None,shared_qwen_pager=False):
    if mode not in ('auto','manual'):
        raise ValueError('optimization must be auto or manual')
    for value,name,maximum in ((cpu_cache_mib,'CPU execution cache MiB',262144),
                               (prepare_ms,'CPU preparation milliseconds',60000)):
        if value is not None and (isinstance(value,bool) or not math.isfinite(value) or value<0 or value>maximum):
            raise ValueError('invalid '+name)
    if cpu_cache_mib is not None and int(cpu_cache_mib)!=cpu_cache_mib:
        raise ValueError('CPU execution cache MiB must be integral')
    resident=plan['ram_cache_bytes']>=full_expert_bytes
    flags={}
    if mode=='auto':
        flags={name:'1' for name in ('MANA_ENGINE41_GRAPH_ROUTE','MANA_ENGINE41_DEVICE_ROUTE',
            'MANA_ENGINE41_ORDERED_COPY','MANA_ENGINE41_CPU_PHASED','MANA_ENGINE41_BATCH_HYBRID',
            'MANA_ENGINE41_STABLE_TOPK','MANA_ENGINE41_PREPARED_WEIGHTED_ROWS','MANA_ENGINE41_PHASE_CACHE',
            'MANA_ENGINE41_CPU_ACQUIRE_PARALLEL','MANA_ENGINE41_HOST_JOINT_SUPPLY')}
        flags.update({name:'1' for name in PREFILL_FLAGS})
        # Size-class reuse and decode-only evidence are qualified together:
        # prefill scans must not replace decode popularity when reuse constrains victims.
        flags.update(MANA_ENGINE_EXPERT_SIZE_REUSE='1',MANA_ENGINE_EXPERT_DEMAND_HISTORY='1',MANA_ENGINE_EXPERT_PREFIX_HOST_SEED='1',MANA_ENGINE_EXPERT_PREFILL_COMPLEMENT='1')
        # Supply notification and allocation reuse preserve placement. Prefill
        # seeding changes CPU/GPU assignment and remains specific to GPU experts.
        flags.update({name:'1' for name in SUPPLY_FLAGS})
        # Under host pressure, a GPU-served copy is a cheaper eviction candidate.
        # This preserves full host occupancy and lease/protection checks; it does
        # not proactively delete duplicates. Host demand clears the stale hint.
        flags['MANA_ENGINE41_HOST_GPU_DUPLICATE_PRIORITY']='1' if not resident and plan.get('gpu_cache_bytes',0)>0 else '0'
        # Large V4.1 expert projections exceed the old 512 MiB read window.
        # The native pager also caps this window at one quarter of host capacity.
        if architecture=='deepseek41' and not resident:flags['MANA_ENGINE_EXPERT_READAHEAD_MIB']='2048'
        if architecture=='deepseek41' or shared_qwen_pager:flags.update({name:'1' for name in MAPPING_FLAGS})
        flags['MANA_ENGINE41_PREFILL_HANDOFF']='1' if cpu_experts==0 else '0'
        flags['MANA_ENGINE41_JOINT_FEEDBACK']='2' if cpu_experts!=0 else '0'
        if cpu_experts is None:flags['MANA_ENGINE41_AUTO_CPU_MAX']=str(max_cpu_experts)
        # Qualified persistent delivery; the row team sleeps between FFNs.
        if (architecture=='deepseek41' or shared_qwen_pager) and cpu_experts is None:
            flags.update(MANA_ENGINE41_EARLY_CPU='1',MANA_ENGINE41_PERSISTENT_CPU='1',MANA_ENGINE41_SPIN_TEAM='0')
        surplus=max(0,free_ram-full_expert_bytes-plan['ram_headroom_bytes'])
        auto_cache=min(8192,surplus//MIB) if resident and prepared_supported and cpu_experts!=0 else 0
        flags['MANA_ENGINE41_CPU_PREPARED_MIB']=str(auto_cache)
        flags['MANA_ENGINE41_PREPARE_MS']='100'
        flags['MANA_ENGINE41_PREFIX_MICROBATCH']='1' if prepared_supported and short_prefix_supported and cpu_experts!=0 else '0'
    overrides={k:v for k,v in environ.items() if k.startswith(('MANA_ENGINE41_','MANA_ENGINE_EXPERT_')) or k in PREFILL_FLAGS+OPTIONAL_PREFILL_FLAGS+MAPPING_FLAGS}
    flags.update(overrides)
    if 'MANA_ENGINE_PREFILL_SNAPSHOTS' in environ:
        snapshots=environ['MANA_ENGINE_PREFILL_SNAPSHOTS']
        if snapshots not in ('auto','pinned','pageable'):
            raise ValueError('MANA_ENGINE_PREFILL_SNAPSHOTS must be auto, pinned or pageable')
        flags['MANA_ENGINE_PREFILL_SNAPSHOTS']=snapshots
    # Qualified for bounded V4.1 demand reads. Resident weights retain their
    # existing transfer path. CPU consumers need the early-ready protocol to
    # overlap with progressive GPU delivery; GPU-only execution also qualifies.
    if (mode=='auto' and (architecture=='deepseek41' or shared_qwen_pager) and not resident
            and plan.get('gpu_cache_bytes',0)>0
            and (cpu_experts==0 or flags.get('MANA_ENGINE41_EARLY_CPU')=='1')):
        flags.setdefault('MANA_ENGINE41_PROGRESSIVE_GATHER','1')
    if flags.get('MANA_ENGINE41_PROGRESSIVE_GATHER')=='1' and flags.get('MANA_ENGINE41_SUPPLY_MAILBOX')!='1':
        if environ.get('MANA_ENGINE41_PROGRESSIVE_GATHER')=='1':
            raise ValueError('progressive gather requires persistent supply')
        flags['MANA_ENGINE41_PROGRESSIVE_GATHER']='0'

    for name in PREFILL_FLAGS+OPTIONAL_PREFILL_FLAGS+SUPPLY_FLAGS+MAPPING_FLAGS+('MANA_ENGINE41_HOST_GPU_DUPLICATE_PRIORITY',)+('MANA_ENGINE_EXPERT_DEMAND_HISTORY','MANA_ENGINE_EXPERT_SIZE_REUSE','MANA_ENGINE_EXPERT_PREFIX_HOST_SEED','MANA_ENGINE_EXPERT_PREFILL_COMPLEMENT','MANA_ENGINE_EXPERT_RESULT_MODE'):
        if name in flags and flags[name] not in ('0','1'):
            raise ValueError(name+' must be 0 or 1')
    for name in ('MANA_ENGINE41_EARLY_CPU','MANA_ENGINE41_OUTPUT_OVERLAP','MANA_ENGINE41_SPIN_TEAM','MANA_ENGINE41_PERSISTENT_CPU'):
        if name in flags and flags[name] not in ('0','1'):raise ValueError(name+' must be 0 or 1')
    if 'MANA_ENGINE41_PROGRESSIVE_GATHER' in flags and flags['MANA_ENGINE41_PROGRESSIVE_GATHER'] not in ('0','1'):
        raise ValueError('progressive gather must be 0 or 1')
    window=flags.get('MANA_ENGINE_EXPERT_READAHEAD_MIB')
    if window is not None and (not str(window).isdigit() or not 1<=int(window)<=4096):
        raise ValueError('expert read-ahead must be an integer MiB value in 1..4096')
    if flags.get('MANA_ENGINE41_PERSISTENT_CPU')=='1':
        if any(flags.get(k)!='1' for k in ('MANA_ENGINE41_GRAPH_ROUTE','MANA_ENGINE41_DEVICE_ROUTE','MANA_ENGINE41_SUPPLY_MAILBOX','MANA_ENGINE41_EARLY_CPU')):
            if environ.get('MANA_ENGINE41_PERSISTENT_CPU')=='1':
                raise ValueError('persistent CPU service requires graph routing, device routing, supply mailbox and early CPU')
            flags['MANA_ENGINE41_PERSISTENT_CPU']='0'
    if cpu_cache_mib is not None:flags['MANA_ENGINE41_CPU_PREPARED_MIB']=str(int(cpu_cache_mib))
    if prepare_ms is not None:flags['MANA_ENGINE41_PREPARE_MS']=str(float(prepare_ms))
    if mode=='auto' and flags.get('MANA_ENGINE41_DEVICE_ROUTE')=='0':
        flags['MANA_ENGINE41_GRAPH_ROUTE']='0'
    # Opt-in phase resource reuse: the additional GPU cache is bounded by
    # workspace actually reclaimed after prefill, not by the primary cache cap.
    # Keep this explicit until more architectures and resource points qualify.
    elastic=flags.get('MANA_ENGINE41_ELASTIC_VICTIM_MIB','0')
    if not str(elastic).isascii() or not str(elastic).isdigit() or not 0<=int(elastic)<=16384:
        raise ValueError('elastic victim cache must be an integer MiB value in 0..16384')
    for name in ('MANA_ENGINE41_VICTIM_HOST_AWARE','MANA_ENGINE41_VICTIM_DISPATCH','MANA_ENGINE41_RAM_READY_CPU'):
        if name in flags and flags[name] not in ('0','1'):
            raise ValueError(name+' must be 0 or 1')
    if any(k in flags for k in ('MANA_ENGINE41_READY_DISPATCH','MANA_ENGINE41_READY_COST')):
        raise ValueError('retired research flags: use MANA_ENGINE41_RAM_READY_CPU for the qualified readiness path')
    if flags.get('MANA_ENGINE41_RAM_READY_CPU')=='1':
        if not int(elastic) or flags.get('MANA_ENGINE41_VICTIM_HOST_AWARE')!='1' or cpu_experts is not None:
            raise ValueError('RAM-ready CPU dispatch requires automatic CPU placement, elastic cache and host residency hints')
    if int(elastic):
        if (architecture!='deepseek41' and not shared_qwen_pager) or resident or plan.get('gpu_cache_bytes',0)<=0:
            raise ValueError('elastic victim cache requires a bounded supported shared pager with a GPU expert cache')
        if any(flags.get(k)!='1' for k in ('MANA_ENGINE41_GRAPH_ROUTE','MANA_ENGINE41_DEVICE_ROUTE')):
            raise ValueError('elastic victim cache requires graph and device routing')
    if mode=='auto' and flags.get('MANA_ENGINE41_CPU_PHASED')=='0' and cpu_cache_mib is None and 'MANA_ENGINE41_CPU_PREPARED_MIB' not in overrides:
        flags['MANA_ENGINE41_CPU_PREPARED_MIB']='0'
    try:
        maximum=int(flags.get('MANA_ENGINE41_AUTO_CPU_MAX','2'))
        cache=int(flags.get('MANA_ENGINE41_CPU_PREPARED_MIB','0'))
        budget=float(flags.get('MANA_ENGINE41_PREPARE_MS','0'))
    except ValueError as exc:
        raise ValueError('invalid native CPU execution-cache setting') from exc
    if not 1<=maximum<=max_cpu_experts:raise ValueError('automatic CPU expert maximum outside architecture range')
    if cache<0 or cache>262144 or not math.isfinite(budget) or not 0<=budget<=60000:
        raise ValueError('invalid native CPU execution-cache setting')
    return dict(mode=mode,environment=flags,expert_residency_possible=resident,
                automatic_cpu_expert_max=maximum if cpu_experts is None else None,
                cpu_execution_cache_bytes=cache*MIB,cpu_prepare_budget_ms=budget,
                prepared_kernel_supported=prepared_supported,short_prefix_supported=short_prefix_supported,
                cpu_experts='auto' if cpu_experts is None else cpu_experts,
                environment_overrides=sorted(overrides),
                scope='Execution cache is additional RAM. Residency and SSD fallback are decided natively at synchronized boundaries.')


def qwen_arena_slack(budget, environment):
    """Bytes reserved inside the fixed registered arena by enable_pinned_ram."""
    if budget <= 2 * 2**30 or int(environment.get('MANA_ENGINE_QWEN_PINNED_ARENA', '0')) <= 0:
        return 0
    slack_mib = int(environment.get('MANA_ENGINE_QWEN_ARENA_SLACK_MIB', '2048'))
    return max(128, min(2048, slack_mib)) * 2**20


def qwen_auto_ram_ceiling(payload, environment):
    # Native host admission rounds the gross budget down in 64 MiB steps.
    quantum = 64 * 2**20
    gross = payload + qwen_arena_slack(payload, environment)
    return (gross + quantum - 1) // quantum * quantum


def qwen_environment(*, automatic, adaptive_ram, ram_bytes, cpu_experts, expert_execution, environ):
    """Compose Qwen controls while preserving dependencies for ablations."""
    flags={name:'1' for name in ('PERSISTENT_SUPPLY','EARLY_CPU','OUTPUT_OVERLAP','SPIN_TEAM','DEMAND_HISTORY','PREFILL_GPU_FILTER','PREFILL_COMPLEMENT')}
    flags['PERSISTENT_CPU']='1' if cpu_experts is None and expert_execution!='cpu' else '0'
    # Seeding the decode cache from partially returned banks changes which
    # experts miss and therefore which run on CPU under a fixed quota.
    flags['GPU_HANDOFF']='1' if cpu_experts in (None,0) else '0'
    flags.update(PREFIX_TAIL='32',PREFIX_HOST_SEED='1',ARENA_SLACK_MIB='512',COLD_PREFIX='256',
                 PINNED_ARENA='1' if not adaptive_ram and ram_bytes>2*2**30 else '0')
    result={'MANA_ENGINE_QWEN_'+k:v for k,v in flags.items()} if automatic else {}
    result.update({k:v for k,v in environ.items() if k.startswith('MANA_ENGINE_QWEN_')})
    if result.get('MANA_ENGINE_QWEN_GPU_HANDOFF','1') not in ('0','1'):
        raise ValueError('MANA_ENGINE_QWEN_GPU_HANDOFF must be 0 or 1')
    for legacy,canonical in (('MANA_ENGINE_QWEN_DEMAND_HISTORY','MANA_ENGINE_EXPERT_DEMAND_HISTORY'),('MANA_ENGINE_QWEN_PREFIX_HOST_SEED','MANA_ENGINE_EXPERT_PREFIX_HOST_SEED'),('MANA_ENGINE_QWEN_PREFILL_COMPLEMENT','MANA_ENGINE_EXPERT_PREFILL_COMPLEMENT')):
        if legacy in environ and canonical not in environ:
            if environ[legacy] not in ('0','1'):raise ValueError(legacy+' must be 0 or 1')
            result[canonical]=environ[legacy]
    if adaptive_ram and result.get('MANA_ENGINE_QWEN_PINNED_ARENA')=='1':
        raise ValueError('fixed pinned arena requires adaptive_ram=False; dynamic mode uses recyclable registration')
    qwen_ready=all(result.get('MANA_ENGINE_QWEN_'+k)=='1' for k in ('EARLY_CPU','PERSISTENT_SUPPLY'))
    route_ready=all(environ.get('MANA_ENGINE41_'+k,'1' if automatic else '0')=='1' for k in ('GRAPH_ROUTE','DEVICE_ROUTE'))
    if result.get('MANA_ENGINE_QWEN_PERSISTENT_CPU')=='1' and not (qwen_ready and route_ready):
        if environ.get('MANA_ENGINE_QWEN_PERSISTENT_CPU')=='1':
            raise ValueError('persistent CPU service requires early CPU, persistent supply, graph routing and device routing')
        result['MANA_ENGINE_QWEN_PERSISTENT_CPU']='0'
    return result
