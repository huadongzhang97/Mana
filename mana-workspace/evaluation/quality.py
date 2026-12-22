"""Deterministic scoring. Model-generated text is never executed."""
import json
import math
import unicodedata
from collections import defaultdict


def normalize(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def score(text, metric, reference):
    if metric == 'exact':
        answers = reference if isinstance(reference, list) else [reference]
        passed = any(normalize(text) == normalize(answer) for answer in answers)
    elif metric == 'contains_all':
        passed = all(normalize(item) in normalize(text) for item in reference)
    elif metric == 'number':
        try:
            actual = float(text.strip())
            passed = math.isfinite(actual) and math.isclose(actual, reference['value'],
                        rel_tol=reference.get('rtol', 0), abs_tol=reference.get('atol', 0))
        except ValueError:
            passed = False
    elif metric == 'json':
        try:
            value = json.loads(text, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            passed = json.dumps(value, sort_keys=True, ensure_ascii=False) == json.dumps(reference, sort_keys=True, ensure_ascii=False)
        except (ValueError, TypeError):
            passed = False
    else:
        raise ValueError('unknown metric: ' + metric)
    return dict(score=float(passed), passed=bool(passed), metric=metric)


def aggregate(rows):
    """Macro-average cases, not repetitions; token-weighted perplexity."""
    grouped = defaultdict(list)
    for row in rows:
        if row.get('phase') == 'measured':
            grouped[row['case_id']].append(row)
    categories = defaultdict(list)
    nll, count, errors = 0.0, 0, 0
    for values in grouped.values():
        scored = [r['quality']['score'] for r in values if 'quality' in r]
        if scored:
            categories[values[0]['category']].append(sum(scored)/len(values))
        errors += sum(r.get('status') != 'completed' for r in values)
        likelihoods = [r['likelihood'] for r in values if 'likelihood' in r]
        if likelihoods:
            nll += sum(r['nll_sum'] for r in likelihoods)/len(likelihoods)
            count += sum(r['token_count'] for r in likelihoods)/len(likelihoods)
    means = {k: sum(v)/len(v) for k, v in categories.items()}
    all_scores = [v for group in categories.values() for v in group]
    loss = nll/count if count else None
    return dict(case_macro_score=sum(all_scores)/len(all_scores) if all_scores else None,
                categories=means, scored_cases=len(all_scores), request_errors=errors,
                nll_sum=nll if count else None, scored_tokens=count,
                perplexity=math.exp(loss) if loss is not None and loss < 709 else None,
                scope='observed cases only; incomplete coverage is never a passing gate')
