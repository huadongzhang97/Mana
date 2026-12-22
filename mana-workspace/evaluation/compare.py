"""Conservative gates: mismatched, partial or noisy data cannot silently pass."""
import json
import math
import random
import statistics
from pathlib import Path
from .protocol import write_json
from .quality import aggregate


def distribution(values):
    mean=statistics.mean(values)
    return dict(n=len(values),median=statistics.median(values),mean=mean,
                cv=statistics.stdev(values)/abs(mean) if len(values)>1 and mean else 0,
                minimum=min(values),maximum=max(values))


def ratio_interval(a,b):
    """Deterministic paired-repeat bootstrap median ratio, not a hardware guarantee."""
    rng=random.Random(1701)
    ratios=[y/x for x,y in zip(a,b)]
    samples=sorted(statistics.median(rng.choices(ratios,k=len(ratios))) for _ in range(2000))
    return dict(ratio=statistics.median(ratios),ci95=[samples[49],samples[1949]])


def load_run(folder):
    folder=Path(folder)
    def read(name):return json.loads((folder/name).read_text(encoding='utf-8'))
    return dict(path=str(folder.resolve()),result=read('result.json'),environment=read('environment.json'),
                weights=read('weights.json'),supervisor=read('supervisor.json'),source=read('source.json'))


def expected_rows(protocol):
    return {(c['id'],i) for c in protocol['cases'] for i in range(protocol['measurement']['repeats'])}


def capacity_signature(row):
    raw=row.get('raw_result',{})
    keys=('ram_cache_budget_bytes','gpu_cache_budget_bytes','resident_arena_bytes',
          'managed_ram_budget_bytes','managed_gpu_budget_bytes')
    result={k:raw[k] for k in keys if k in raw}
    for section in ('plan','before','after_prefill'):
        data=raw.get(section) or {}
        for key in ('ram_cache_limit_bytes','ram_cache_bytes','gpu_cache_bytes',
                    'ram_expert_capacity','gpu_expert_capacity'):
            if key in data:result[section+'.'+key]=data[key]
    return result


def compare_runs(a,b,mode='regression'):
    if mode not in ('regression','executor','quantization'):raise ValueError('invalid comparison mode')
    pa,pb=a['result']['protocol'],b['result']['protocol']
    gates=pa['gates']  # Baseline owns thresholds; candidate cannot weaken them.
    errors,failures,uncertain,checks=[],[],[],[]
    if a.get('path')==b.get('path'):errors.append('cannot compare an experiment to itself')
    if pa['suite_sha256']!=pb['suite_sha256']:errors.append('different suites or scoring references')
    if pa['model']['family']!=pb['model']['family']:errors.append('different model families')
    if mode=='quantization':
        identity=pa['model'].get('checkpoint_id')
        if not identity or identity!=pb['model'].get('checkpoint_id'):
            errors.append('quantization comparison requires identical declared checkpoint_id')
    if mode!='quantization':
        if a['weights']['sha256']!=b['weights']['sha256']:errors.append('different weight manifests')
    if mode=='regression':
        if pa['model']['format']!=pb['model']['format']:errors.append('different formats')
        if pa['model']['settings']!=pb['model']['settings']:errors.append('different resource/execution settings')
        if pa['measurement']!=pb['measurement']:errors.append('different measurement protocols')
        if gates['require_same_model_path'] and pa['model']['path']!=pb['model']['path']:
            errors.append('different model storage paths')
        if a['environment'].get('os')!=b['environment'].get('os') or a['environment'].get('processor')!=b['environment'].get('processor'):
            errors.append('different host OS/CPU')
        for key in ('python','thread_environment'):
            if a['environment'].get(key)!=b['environment'].get(key):errors.append('different environment: '+key)
        def gpu_identity(run):
            return [(g['uuid'],g['driver'],g['total_mib']) for g in run['environment']['snapshot']['gpus']]
        if gpu_identity(a)!=gpu_identity(b):errors.append('different GPUs/drivers')
        if pa['model']['settings'].get('gpu_gib') is None:
            ga=a['environment']['snapshot']['gpus'];gb=b['environment']['snapshot']['gpus']
            if len(ga)==len(gb) and any(abs(x.get('used_mib',0)-y.get('used_mib',0))>gates.get('max_idle_gpu_memory_difference_mib',256) for x,y in zip(ga,gb)):
                uncertain.append('different available GPU memory with automatic budgets')
        if pa['model']['settings'].get('ram_gib') is None:
            ma=a['environment']['snapshot'].get('available_memory',{});mb=b['environment']['snapshot'].get('available_memory',{})
            if any(k in ma and k in mb and abs(ma[k]-mb[k])>gates.get('max_available_ram_difference_gib',2)*2**30 for k in ('physical','commit')):
                uncertain.append('different available RAM/commit with automatic budgets')
        for label,run in [('baseline',a),('candidate',b)]:
            if not run['environment']['snapshot']['gpus'] and pa['model']['family']!='reference':
                uncertain.append(label+': missing GPU telemetry')
            if any(g['utilization']>gates['max_idle_gpu_utilization'] for g in run['environment']['snapshot']['gpus']):
                uncertain.append(label+': GPU active before loading model')
    tables=[]
    for label,run,p in [('baseline',a,pa),('candidate',b,pb)]:
        rows=[r for r in run['result']['rows'] if r['phase']=='measured']
        table={(r['case_id'],r['repeat']):r for r in rows}
        tables.append(table)
        if len(table)!=len(rows):errors.append(label+': duplicate measurements')
        if set(table)!=expected_rows(p):errors.append(label+': missing/extra measurements')
        if run['result']['status']!='completed' or run['supervisor']['status']!='completed':
            errors.append(label+': incomplete/failed run')
        if any(r['status']!='completed' for r in rows):errors.append(label+': failed or unsupported cases')
    if mode=='regression' and not any(c.get('performance',not c.get('metric')) and c['kind']=='generate' for c in pa['cases']):
        uncertain.append('suite contains no generation performance cases')
    if errors:
        return dict(schema_version=1,mode=mode,status='not_comparable',errors=errors,failures=[],uncertain=uncertain,checks=[])
    ta,tb=tables
    if set(ta)!=set(tb):
        return dict(schema_version=1,mode=mode,status='not_comparable',errors=['different repeat sets'],failures=[],uncertain=uncertain,checks=[])
    if not pa['cases']:errors.append('empty suite')
    for case in pa['cases']:
        keys=sorted(k for k in ta if k[0]==case['id'])
        aa=[ta[k] for k in keys];bb=[tb[k] for k in keys]
        case_id=case['id']
        if mode=='regression' and any(capacity_signature(x)!=capacity_signature(y) for x,y in zip(aa,bb)):
            errors.append(case_id+': different actual expert cache capacities')
        if case['kind']=='likelihood':
            if any(x.get('likelihood',{}).get('token_ids')!=y.get('likelihood',{}).get('token_ids') for x,y in zip(aa,bb)):
                errors.append(case_id+': different tokenization; perplexities not comparable')
                continue
            if any('likelihood' not in r for r in aa+bb):errors.append(case_id+': missing likelihood')
            else:
                la=sum(r['likelihood']['nll_sum'] for r in aa)/sum(r['likelihood']['token_count'] for r in aa)
                lb=sum(r['likelihood']['nll_sum'] for r in bb)/sum(r['likelihood']['token_count'] for r in bb)
                ratio=math.exp(lb-la) if lb-la<709 else float('inf')
                checks.append(dict(case=case_id,metric='perplexity_ratio',ratio=ratio if math.isfinite(ratio) else None))
                if ratio>1+gates['ppl_increase']:failures.append(case_id+': perplexity increased')
                if mode=='executor':
                    delta=max(abs(x-y) for ar,br in zip(aa,bb) for x,y in zip(ar['likelihood']['token_nll'],br['likelihood']['token_nll']))
                    checks.append(dict(case=case_id,metric='max_token_nll_difference',value=delta))
                    if delta>gates.get('nll_abs_tolerance',.001):failures.append(case_id+': token likelihood differs')
            continue
        if any(x.get('messages_sha256')!=y.get('messages_sha256') for x,y in zip(aa,bb)):
            errors.append(case_id+': different actual prompts')
            continue
        if case.get('metric'):
            if any('quality' not in r for r in aa+bb):
                errors.append(case_id+': missing quality scores')
            else:
                qa=statistics.mean(r['quality']['score'] for r in aa)
                qb=statistics.mean(r['quality']['score'] for r in bb)
                checks.append(dict(case=case_id,metric='quality_score',baseline=qa,candidate=qb,delta=qb-qa))
                if qa-qb>gates['quality_drop']:failures.append(case_id+': quality score dropped')
        if mode!='quantization' and gates['require_token_match']:
            if any(r.get('token_ids') is None for r in aa+bb):
                uncertain.append(case_id+': missing generated token IDs')
            elif any(x['token_ids']!=y['token_ids'] for x,y in zip(aa,bb)):
                failures.append(case_id+': generated token IDs differ')
        if mode!='regression' or not case.get('performance',not case.get('metric')):continue
        if len(keys)<gates['min_repeats']:
            uncertain.append(case_id+': insufficient repeats')
            continue
        if any(x['metrics']['input_tokens']!=y['metrics']['input_tokens'] or x['metrics']['output_tokens']!=y['metrics']['output_tokens'] for x,y in zip(aa,bb)):
            errors.append(case_id+': unequal actual input/output counts')
            continue
        if any(x['metrics'].get('reused_prompt_tokens')!=y['metrics'].get('reused_prompt_tokens') for x,y in zip(aa,bb)):
            errors.append(case_id+': different prefix reuse')
            continue
        metrics=[('decode_tokens_per_second','decode_drop',True),('ttft_ms','ttft_increase',False),
                 ('expert_read_bytes','read_increase',False),('process_peak_commit_bytes','memory_increase',False)]
        for metric,gate,higher_better in metrics:
            def value(r):
                if metric=='process_peak_commit_bytes':
                    return r.get('raw_result',{}).get(metric,r.get('native_process',r.get('process',{})).get(metric))
                return r['metrics'].get(metric)
            av,bv=[value(r) for r in aa],[value(r) for r in bb]
            if any(v is None for v in av+bv):
                checks.append(dict(case=case_id,metric=metric,status='unavailable'))
                uncertain.append(case_id+': missing '+metric)
                continue
            if any(type(v) not in (float,int) or not math.isfinite(v) or v<0 for v in av+bv):
                errors.append(case_id+': invalid metric '+metric);continue
            if metric=='expert_read_bytes':
                floor=gates['read_floor_bytes']
                if statistics.median(bv)>max(floor,statistics.median(av)*(1+gates[gate])):
                    failures.append(case_id+': decode SSD reads increased')
                checks.append(dict(case=case_id,metric=metric,baseline=distribution(av),candidate=distribution(bv)))
                continue
            if any(v<=0 for v in av):
                uncertain.append(case_id+': nonpositive baseline '+metric);continue
            stats=ratio_interval(av,bv)
            row=dict(case=case_id,metric=metric,baseline=distribution(av),candidate=distribution(bv),**stats)
            checks.append(row)
            if max(row['baseline']['cv'],row['candidate']['cv'])>gates['max_cv']:
                uncertain.append(case_id+': noisy '+metric)
            boundary=1-gates[gate] if higher_better else 1+gates[gate]
            low,high=stats['ci95']
            if (high<boundary if higher_better else low>boundary):
                failures.append(case_id+': '+metric+' regressed beyond tolerance')
            elif low<boundary<high:
                uncertain.append(case_id+': '+metric+' confidence interval crosses tolerance')
    return dict(schema_version=1,mode=mode,status='not_comparable' if errors else 'fail' if failures else 'inconclusive' if uncertain else 'pass',
                errors=errors,failures=failures,uncertain=uncertain,checks=checks,
                baseline_quality=aggregate(a['result']['rows']),candidate_quality=aggregate(b['result']['rows']),
                thresholds=gates,threshold_owner='baseline',
                scope='regression pass means no detected regression within configured tolerances, not full quality certification')


def compare_paths(baseline,candidate,output,mode):
    result=compare_runs(load_run(baseline),load_run(candidate),mode)
    path=Path(output)
    if path.exists():raise ValueError('comparison output already exists')
    write_json(path,result)
    lines=['# Mana 对照结果','',f"模式：{mode}；判定：{result['status']}",'']
    for category in ('errors','failures','uncertain'):
        lines += [category+': '+item for item in result[category]]
    lines+=['','| Case | Metric | Baseline | Candidate | Ratio / difference |','|---|---|---:|---:|---:|']
    for row in result['checks']:
        def show(v):
            if isinstance(v,dict):v=v.get('median')
            return str(v) if v is not None else '—'
        lines.append('| '+' | '.join([row['case'],row['metric'],show(row.get('baseline')),show(row.get('candidate')),show(row.get('ratio',row.get('delta',row.get('status'))))])+' |')
    lines+=['','完整统计与阈值见同名 JSON；pass 不等于完整模型质量认证。']
    path.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return 0 if result['status']=='pass' else 1 if result['status']=='fail' else 2
