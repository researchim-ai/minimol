"""Task-separated proper scores, selective risk and paired cluster intervals."""
from __future__ import annotations

import numpy as np

from minimol.decision_lora import score_predictions


def evaluate(records, predictions):
    result = score_predictions(records, predictions)
    lookup = {p['id']: p for p in predictions}
    for name, metrics in result.items():
        subset = [r for r in records if r.track+'/'+r.task == name]
        confidence, correct, ordinal_errors = [], [], []
        refusal_n = refusal_wrong = semantic_refusals = violations = constrained = 0
        for record in subset:
            p = lookup[record.id]['probabilities']
            selected = int(np.argmax(p))
            value = record.options[selected].value
            gold_index = [o.code for o in record.options].index(record.answer)
            confidence.append(max(p))
            correct.append(selected == gold_index)
            semantic_refusals += value == 'abstain'
            if record.options[gold_index].value == 'abstain':
                refusal_n += 1
                refusal_wrong += value != 'abstain'
            if record.kind == 'ordinal_score':
                ordinal_errors.append(abs(record.ordinal_bins.index(value)-record.ordinal_bins.index(record.options[gold_index].value)))
            if record.track == 'synthetic_policy' and record.task == 'constrained_choice':
                constrained += 1
                state = record.state
                chosen = next((c for c in state['candidates'] if c['id'] == value), None)
                violations += bool(chosen is not None and (chosen['toxicity'] is None or chosen['toxicity'] > state['toxicity_limit']))
        order = np.argsort(-np.array(confidence), kind='stable')
        ok = np.array(correct)[order]
        metrics['risk_coverage'] = {str(c): {'n': max(1, int(len(ok)*c)),
            'risk': float(1-ok[:max(1, int(len(ok)*c))].mean())} for c in (1., .75, .5)}
        metrics['semantic_abstain_rate'] = semantic_refusals/len(subset)
        metrics['abstain_required_n'] = refusal_n
        metrics['abstain_required_error_rate'] = refusal_wrong/refusal_n if refusal_n else None
        metrics['ordinal_index_mae'] = float(np.mean(ordinal_errors)) if ordinal_errors else None
        metrics['toxicity_constraint_violation_rate'] = violations/constrained if constrained else None
        gaps = []
        for i in range(10):
            ids = [j for j, c in enumerate(confidence) if i/10 <= c <= (i+1)/10 and (i == 0 or c > i/10)]
            if ids:
                gaps.append(len(ids)/len(subset)*abs(np.mean([confidence[j] for j in ids])-np.mean([correct[j] for j in ids])))
        metrics['ece_10_bins'] = float(sum(gaps))
    return result


def paired_comparison(records, predictions, baseline, *, replicates=2000, seed=11):
    """Bootstrap original groups, keeping every question from a group together."""
    score_predictions(records, predictions)
    score_predictions(records, baseline)
    if replicates < 100:
        raise ValueError('use at least 100 bootstrap replicates')
    lookups = [{p['id']: p for p in values} for values in (predictions, baseline)]
    rng = np.random.default_rng(seed)
    result = {}
    for task in sorted({r.track+'/'+r.task for r in records}):
        groups = {}
        for record in records:
            if record.track+'/'+record.task != task:
                continue
            gold = [o.code for o in record.options].index(record.answer)
            ps = [np.asarray(lookup[record.id]['probabilities']) for lookup in lookups]
            truth = np.eye(len(record.options))[gold]
            delta = float(np.square(ps[0]-truth).sum()-np.square(ps[1]-truth).sum())
            groups.setdefault(record.group_id, []).append(delta)
        sums = np.array([sum(v) for v in groups.values()])
        counts = np.array([len(v) for v in groups.values()])
        sampled = []
        for _ in range(replicates):
            indices = rng.integers(0, len(groups), size=len(groups))
            sampled.append(float(sums[indices].sum()/counts[indices].sum()))
        result[task] = {'brier_delta': float(sums.sum()/counts.sum()),
                        'ci95': np.quantile(sampled, [.025, .975]).tolist(),
                        'groups': len(groups), 'replicates': replicates,
                        'direction': 'negative favors candidate; record-weighted delta, group bootstrap'}
    return result
