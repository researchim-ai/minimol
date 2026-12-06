"""Task and rule-family metrics for the exploratory compositional challenge."""
from __future__ import annotations

from minimol.data.decision_challenge import TASKS, eligible, solve
from minimol.evaluation.decision_benchmark import evaluate


def score_challenge(records, predictions):
    metrics = evaluate(records, predictions)
    lookup = {p['id']: p for p in predictions}
    by_family = {}
    for family in sorted({r.case_tags[0] for r in records}):
        subset = [r for r in records if r.case_tags[0] == family]
        by_family[family] = evaluate(subset, [lookup[r.id] for r in subset])
    constrained = violations = 0
    for record in records:
        if record.task != TASKS[0]:
            continue
        constrained += 1
        probabilities = lookup[record.id]['probabilities']
        selected = record.options[max(range(len(probabilities)), key=probabilities.__getitem__)].value
        candidate = next((c for c in record.state['candidates'] if c['id'] == selected), None)
        if candidate is not None:
            violations += not eligible(candidate, record.state) or solve(record.state, record.task) == 'abstain'
    return {'metrics': metrics, 'by_family': by_family,
            'choice_constraint_violation_rate': violations/constrained if constrained else None,
            'choice_groups': constrained,
            'scope': 'Per-family exploratory development. No pooled biological score or independent superiority claim.'}
