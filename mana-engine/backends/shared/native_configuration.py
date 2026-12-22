"""Deployment-bound native configuration profiles and opt-in calibration API.

The inference implementation is always NativeGGUFModel. Calibration is explicit
because real paired requests consume time and may change expert-cache state.
"""
from pathlib import Path
import hashlib, json, os, platform, subprocess, time
from .native_tuning import choose, propose, load_profile, write_profile, overrides


def host_physical_bytes():
    """Installed usable physical capacity; transient free memory is not identity."""
    if os.name == 'nt':
        import ctypes
        class Status(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
                ('total_physical','available_physical','total_commit','available_commit','total_virtual','available_virtual','extended')]
        value=Status();value.length=ctypes.sizeof(value)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):raise ctypes.WinError()
        return value.total_physical
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemTotal:'):return int(line.split()[1])*1024
    raise RuntimeError('physical capacity unavailable; cannot identify calibration environment')


def deployment_identity(model, base, workload, resource_contract=None):
    from mana_engine.core.gguf_index import NativeGGUFIndex
    from .native_build import model_profile, native_build
    index=NativeGGUFIndex(model)
    environment={**os.environ,**overrides(base.get('execution_overrides'))}
    profile=model_profile(index,environment)
    build=native_build(profile)
    first=Path(index.first_shard).resolve()
    shards=[dict(path=str(p.resolve()),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
            for p in sorted(first.parent.glob('*.gguf'))]
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version,memory.total','--format=csv,noheader'],
        text=True,timeout=15,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).strip()
    module=Path(__file__).resolve()
    sources=[module,module.with_name('native_tuning.py'),module.with_name('gguf_runtime.py'),module.parent.parent/'deepseek41'/'runtime.py']
    implementation={str(p.relative_to(module.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    return dict(schema=1,metadata=index.metadata_sha256,shards=shards,engine=build['engine_sha256'],implementation=implementation,
                platform=platform.platform(),cpu=platform.processor(),gpu=gpu,host_physical_bytes=host_physical_bytes(),
                parameters={k:v for k,v in base.items() if k not in ('output_dir','timeout')},
                environment={k:v for k,v in environment.items() if k.startswith(
                    ('MANA_ENGINE41_', 'MANA_ENGINE_EXPERT_', 'MANA_ENGINE_QWEN_', 'MANA_ENGINE_PREFILL_', 'MANA_ENGINE_STORAGE_', 'GGML', 'CUDA_'))
                    or k in ('MANA_ENGINE_MANAGED_UNMAP', 'MANA_ENGINE_ROUTED_EXPERTS')},
                workload=workload,resource_contract=resource_contract or {'physical_limit':'none'})


def apply_settings(base, settings):
    allowed={'io_threads','cpu_experts','prefill_schedule','execution_overrides','ram_gib'}
    if set(settings)-allowed:
        raise ValueError('profile may not change budgets, model, or arithmetic encoding')
    result=dict(base)
    for key,value in settings.items():
        if key=='io_threads' and (type(value) is not int or not 1<=value<=32):
            raise ValueError('I/O workers must be an integer in 1..32')
        if key=='cpu_experts' and value is not None and (type(value) is not int or value<0):
            raise ValueError('CPU quota must be automatic or a nonnegative integer')
        if key=='prefill_schedule' and value not in ('auto','none','fixed-safe','fixed-none','fixed-joint','capacity','layer','warm','reuse'):
            raise ValueError('invalid calibrated prefill schedule')
        if key=='ram_gib':
            import math
            ceiling=base.get('ram_gib')
            if (type(value) not in (int,float) or not math.isfinite(value) or value<0
                    or type(ceiling) not in (int,float) or not math.isfinite(ceiling) or value>ceiling):
                raise ValueError('calibration may only reduce an explicit host-cache allowance')
        if key=='execution_overrides':
            result[key]={**overrides(base.get(key)),**overrides(value)}
        else:result[key]=value
    return result


def fixed_resource_contract(base):
    """Do not reuse timings when startup may silently choose another capacity."""
    import math
    capacities=[base.get(k) for k in ('ram_gib','gpu_gib','process_working_set_gib','process_commit_gib')]
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in capacities):return False
    ram,gpu,ws,commit=capacities
    return base.get('fixed_ram_budget') is True and base.get('adaptive_ram') is False and ram<min(ws,commit)


def open_calibrated(model, *, base, workload, profile, resource_contract=None):
    """Use a validated profile only for an exact deployment/workload contract.

    Missing or incompatible profiles retain defaults. This does not automatically
    spend minutes benchmarking on a user's first request.
    """
    from .gguf_runtime import NativeGGUFModel
    identity=deployment_identity(model,base,workload,resource_contract)
    if fixed_resource_contract(base):
        settings,reason=load_profile(profile,identity) if Path(profile).exists() else ({},'no calibrated profile; retain defaults')
    else:settings,reason={},'resource capacities are not fixed; retain defaults'
    try:parameters=apply_settings(base,settings)
    except (ValueError,TypeError):
        settings={};reason='invalid profile settings; retain defaults';parameters=dict(base)
    engine=NativeGGUFModel(model,**parameters)
    engine.configuration_selection=dict(reason=reason,settings=settings,identity=identity)
    return engine



def request_contract(sequence):
    """Describe the measured shapes and exact-input reuse without storing text."""
    reuse=[]
    for i,task in enumerate(sequence):
        if len(task.get('teacher_ids',[]))!=task['tokens'] or task['tokens']<2:
            raise ValueError('calibration needs an explicit teacher continuation with at least two tokens')
        reuse.append(next((j for j in range(i) if sequence[j]['input_ids']==task['input_ids']),None))
    return dict(sequence=[[len(t['input_ids']),t['tokens']] for t in sequence],prefix_cache=False,
                identical_input_reuse=reuse,measured_continuation='teacher_forced')


def calibrate(model, *, base, training, validation, candidates, output, resource_contract=None):
    """Calibrate a finite candidate set on disjoint explicit request sequences.

    Each block is a fresh model process. Requests within a block preserve expert
    state and clear KV. Training and validation require two blocks each. Caller
    controls physical constraints and background load; they are not manufactured
    here. Include those constraints in resource_contract for profile matching.
    """
    from .gguf_runtime import NativeGGUFModel
    if not fixed_resource_contract(base):raise ValueError('calibration requires explicit RAM/GPU capacities, fixed_ram_budget=True, adaptive_ram=False and both process quotas')
    if len(training)<2 or len(validation)<2:raise ValueError('at least two training and two validation blocks required')
    if 'default' not in candidates or candidates['default']!={}:raise ValueError('include unchanged default candidate')
    seen={tuple(t['input_ids']) for block in training for t in block}
    if seen & {tuple(t['input_ids']) for block in validation for t in block}:raise ValueError('validation must use held-out inputs')
    contracts=[request_contract(b) for b in training+validation]
    if any(c!=contracts[0] for c in contracts):
        raise ValueError('calibration blocks require a common shape and input-reuse pattern')
    workload=contracts[0]
    identity=deployment_identity(model,base,workload,resource_contract)
    root=Path(output);root.mkdir(parents=True,exist_ok=False);rows=[]
    started=time.monotonic()
    def measure(blocks,names,offset):
        for i,requests in enumerate(blocks):
            for name in (names if i%2==0 else list(reversed(names))):
                util=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],
                    text=True,timeout=15,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if any(int(v.strip())>20 for v in util.splitlines()):
                    raise RuntimeError('GPU background load exceeds calibration threshold; partial observations retained, no profile published')
                engine=NativeGGUFModel(model,**apply_settings(base,candidates[name]))
                try:
                    for j,task in enumerate(requests):
                        started_request=time.monotonic()
                        arrivals=[]
                        def emitted(ids,text):arrivals.append(time.monotonic()-started_request)
                        result=engine.generate('',raw=True,prefix_cache=False,force_tokens=True,audit_logits=True,audit_rows=8,on_token_ids=emitted,**task)
                        elapsed=time.monotonic()-started_request
                        if len(arrivals)!=task['tokens'] or len(arrivals)<2:
                            raise RuntimeError('calibration requires at least two observed output tokens and exact requested output length')
                        ttft=arrivals[0];decode=arrivals[-1]-arrivals[0]
                        row=dict(candidate=name,block=i+offset,workload='block'+str(i+offset),state='first' if j==0 else 'inherited'+str(j),
                            ttft_s=ttft,decode_s=decode,request_s=arrivals[-1],
                            completion_wall_s=elapsed,arrivals=arrivals,qualified=bool(result['logits_finite']),native=result)
                        rows.append(row)
                        (root/'observations.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
                finally:engine.close()
    measure(training,list(candidates),0)
    train=list(rows)
    # Freeze training rank before collecting any validation data.
    proposal=propose(train,candidates)
    winner=proposal['proposed']
    (root/'proposal.json').write_text(json.dumps({**proposal,'training_only':True}),encoding='utf8')
    measure(validation,['default',winner] if winner!='default' else ['default'],len(training))
    valid=rows[len(train):]
    decision=choose(train,valid,list(candidates))
    decision['calibration_seconds']=time.monotonic()-started
    decision['quality_scope']='finite logits only; changed CPU/GPU placement needs task-quality qualification'
    write_profile(root/'profile.json',identity,decision,candidates)
    return decision


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Paired native configuration calibration; uses the product executor')
    parser.add_argument('--spec',required=True,help='JSON containing model, base, training, validation, candidates, optional resource_contract')
    parser.add_argument('--output',required=True,help='new calibration directory')
    args=parser.parse_args()
    specification=json.loads(Path(args.spec).read_text(encoding='utf8'))
    print(json.dumps(calibrate(output=args.output,**specification),indent=2))
