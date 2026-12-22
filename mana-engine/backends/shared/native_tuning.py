"""Measured configuration selection for the canonical native executor.

Selections are conditional on a deployment and workload contract. Timing used
to choose candidates must be disjoint from timing used to authorize deployment.
No component timers are added: concurrent stages are judged by wall time.
"""
from pathlib import Path
import hashlib
import itertools
import json
import math
import statistics


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def delivery_regime(*, decode_seconds, read_bytes, io_wait_seconds, cpu_work_seconds, intervals):
    """Observable delivery symptoms, not a causal partition of overlapping work."""
    values=(decode_seconds,read_bytes,io_wait_seconds,cpu_work_seconds,intervals)
    if any(not math.isfinite(v) or v<0 for v in values) or decode_seconds<=0 or intervals<=0:
        return dict(regime='insufficient_observation')
    exposed=io_wait_seconds/decode_seconds
    resident=read_bytes/intervals<65536
    regime='resident_or_low_read' if resident else 'supply_wait' if exposed>=.5 else 'mixed_execution'
    return dict(regime=regime,read_mib_per_interval=read_bytes/intervals/2**20,
                io_wait_fraction=exposed,cpu_work_fraction=cpu_work_seconds/decode_seconds,
                scope='overlapping counters; fractions must not be summed and do not measure hardware bandwidth')


def overrides(values):
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError('execution_overrides must be a dictionary')
    result = {}
    for key, value in values.items():
        if key == 'MANA_ENGINE41_ELASTIC_VICTIM_MIB':
            if (not isinstance(value,str) or not value.isascii() or not value.isdigit()
                    or len(value)>5 or int(value)>16384):
                raise ValueError('invalid elastic victim cache MiB')
        elif (not isinstance(key, str) or not key.startswith('MANA_ENGINE_')
                or not isinstance(value, str) or len(value) > 128
                or any(c in key + value for c in '\r\n\x00')):
            raise ValueError('invalid native execution override')
        result[key] = value
    return result


def _paired(rows, candidate, reference):
    # Repeated measurements must identify the same workload, state, and block.
    table = {}
    for row in rows:
        if row['candidate'] not in (candidate, reference):
            continue
        key = (row['candidate'], row['block'], row['workload'], row['state'])
        if key in table:
            raise ValueError('duplicate paired observation')
        for name in ('request_s', 'ttft_s', 'decode_s'):
            if not math.isfinite(row[name]) or row[name] <= 0:
                raise ValueError('non-positive or non-finite timing')
        if not row.get('qualified', False):
            raise ValueError('unqualified observation cannot select a configuration')
        table[key] = row
    keys = {k[1:] for k in table if k[0] == candidate}
    if keys != {k[1:] for k in table if k[0] == reference}:
        raise ValueError('unmatched workloads or repeats')
    return [(table[(reference,) + k], table[(candidate,) + k]) for k in sorted(keys)]


def compare(rows, candidate, reference='default', minimum_gain=.03, stage_tolerance=.05):
    pairs = _paired(rows, candidate, reference)
    if not pairs:
        return dict(accepted=False, reason='no paired evidence')
    gains = {name: [a[name] / b[name] for a, b in pairs]
             for name in ('request_s', 'ttft_s', 'decode_s')}
    blocks = {a['block'] for a, _ in pairs}
    gm = {name: math.exp(statistics.mean(map(math.log, values))) for name, values in gains.items()}
    # Optimize the declared session, rather than weighting a short inherited
    # request as heavily as a long first request. Every block must improve;
    # individual request/stage guards still prevent hiding a large regression.
    session_gains = []
    for block in sorted(blocks):
        subset = [(a, b) for a, b in pairs if a['block'] == block]
        session_gains.append(sum(a['request_s'] for a, _ in subset) /
                             sum(b['request_s'] for _, b in subset))
    session_speedup = sum(a['request_s'] for a, _ in pairs) / sum(b['request_s'] for _, b in pairs)
    stable = len(blocks) >= 2 and min(session_gains) >= 1 + minimum_gain
    stages = all(min(gains[name]) >= 1 / (1 + stage_tolerance) for name in gains)
    return dict(accepted=stable and stages, pairs=len(pairs), blocks=len(blocks),
                session_speedup=session_speedup, block_session_speedups=session_gains,
                geometric_speedups=gm, minimum_speedups={k: min(v) for k, v in gains.items()},
                reason='qualified' if stable and stages else 'insufficient repetition, unstable gain, or stage regression')


def propose(training, candidates, reference='default'):
    """Freeze a training-only winner, rejecting known regressions first."""
    ranking = []
    for candidate in sorted(set(candidates) - {reference}):
        evidence = compare(training, candidate, reference, minimum_gain=0)
        ranking.append(dict(candidate=candidate, **evidence))
    ranking.sort(key=lambda r: (-r.get('session_speedup', 0), r['candidate']))
    qualified = [r for r in ranking if r['accepted'] and r['session_speedup'] > 1]
    return dict(proposed=qualified[0]['candidate'] if qualified else reference,
                training_ranking=ranking)


def choose(training, validation, candidates, reference='default'):
    """Rank on training only, then validate that single frozen choice.

    Trying the runner-up on the same held-out data would leak validation into
    selection. A rejected winner returns the reference, with no second search.
    """
    train_ids = {(r['block'], r['workload']) for r in training}
    if train_ids & {(r['block'], r['workload']) for r in validation}:
        raise ValueError('training/validation overlap')
    proposal = propose(training, candidates, reference)
    proposed = proposal['proposed']
    if proposed == reference:
        return dict(selected=reference, accepted=False, **proposal, reason='no stable training improvement')
    check = compare(validation, proposed, reference)
    return dict(selected=proposed if check['accepted'] else reference,
                **proposal, accepted=check['accepted'], validation=check,
                scope='best measured training candidate, subject to independent paired validation; not a global optimum')


def factorial(cells, factors, metric='request_s'):
    """Conditional one-factor effects plus log-time factorial interactions.

    cells maps a bit string to positive wall time. All 2**N cells are required;
    a missing cell is not silently imputed. Positive speedup favors enabling.
    """
    n = len(factors)
    keys = [''.join(map(str, bits)) for bits in itertools.product((0, 1), repeat=n)]
    if set(cells) != set(keys):
        raise ValueError('factorial requires every cell')
    times = {k: float(cells[k][metric]) for k in keys}
    if any(not math.isfinite(t) or t <= 0 for t in times.values()):
        raise ValueError('invalid factorial timing')
    result = {}
    for i, name in enumerate(factors):
        conditional = {k: times[k] / times[k[:i] + '1' + k[i+1:]] for k in keys if k[i] == '0'}
        result[name] = dict(conditional_speedups=conditional,
                            geometric_speedup=math.exp(statistics.mean(map(math.log, conditional.values()))))
    interactions = {}
    for i, j in itertools.combinations(range(n), 2):
        values = []
        for k in keys:
            if k[i] == k[j] == '0':
                a=list(k);a[i]='1';b=list(k);b[j]='1';c=list(k);c[i]=c[j]='1'
                values.append(times[''.join(a)] * times[''.join(b)] / (times[k] * times[''.join(c)]))
        interactions[factors[i] + '*' + factors[j]] = math.exp(statistics.mean(map(math.log, values)))
    allocation={}
    for i,name in enumerate(factors):
        contribution=0.0
        for k in keys:
            if k[i]=='0':
                count=k.count('1')
                weight=math.factorial(count)*math.factorial(n-count-1)/math.factorial(n)
                contribution+=weight*math.log(times[k]/times[k[:i]+'1'+k[i+1:]])
        allocation[name]=math.exp(contribution)
    return dict(effects=result, interactions=interactions,
                total_speedup=times['0'*n]/times['1'*n],
                shapley_log_allocation=allocation,
                allocation_scope='average over enable orders in log time; an accounting convention for interactions, not uniquely independent physics',
                scope='conditional effects in this factorial; ratios are not independent additive savings')


def write_profile(path, identity, decision, settings):
    selected = decision['selected']
    if selected != 'default' and not decision.get('accepted'):
        raise ValueError('cannot publish an unvalidated configuration')
    payload = dict(schema=1, identity=identity, identity_sha256=digest(identity),
                   decision=decision, settings=settings[selected])
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_suffix(p.suffix+'.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False),encoding='utf8');temporary.replace(p)
    return payload


def load_profile(path, identity):
    try:
        data=json.loads(Path(path).read_text(encoding='utf8'))
        if not isinstance(data,dict) or not isinstance(data.get('decision'),dict) or not isinstance(data.get('settings'),dict):
            return {}, 'invalid profile; retain defaults'
    except (OSError,ValueError,TypeError):
        return {}, 'unreadable profile; retain defaults'
    if data.get('schema') != 1 or data.get('identity_sha256') != digest(identity) or data.get('identity') != identity:
        return {}, 'deployment or workload changed; retain defaults'
    decision=data['decision']
    if not isinstance(decision.get('selected'),str):
        return {}, 'invalid profile decision; retain defaults'
    if decision['selected'] != 'default' and decision.get('accepted') is not True:
        return {}, 'unvalidated profile; retain defaults'
    if decision['selected']=='default' and data['settings']:
        return {}, 'invalid default profile; retain defaults'
    return data['settings'], decision['selected']
