"""Explain synthetic choice failures without changing labels or fitting on dev."""
from __future__ import annotations

from collections import Counter

from minimol.data.decision_challenge import TASKS, eligible, number, solve
from minimol.data.decision_compositions import rule_mask
from minimol.decision_lora import score_predictions


def choice_trace(state, selected):
    expected = solve(state, TASKS[0])
    candidate = next((c for c in state['candidates'] if c['id'] == selected), None)
    needs_cost = state['use_cost_limit'] or state['objective'] == 'minimize_cost'
    reasons = []
    if candidate is not None:
        if state['evidence_conflict']:
            reasons.append('conflicting_evidence_requires_abstain')
        if any(c['toxicity'] is None or needs_cost and c['cost'] is None for c in state['candidates']):
            reasons.append('required_missing_evidence_requires_abstain')
        toxicity = candidate['toxicity']
        if toxicity is None:
            reasons.append('selected_missing_toxicity')
        elif (number(toxicity) >= number(state['toxicity_limit']) if state['strict_toxicity']
              else number(toxicity) > number(state['toxicity_limit'])):
            reasons.append('toxicity_limit')
        if state['use_cost_limit'] and (candidate['cost'] is None or number(candidate['cost']) > number(state['cost_limit'])):
            reasons.append('cost_limit')
        if state['use_minimum_activity'] and number(candidate['activity'])/number(state['activity_scale']) < number(state['minimum_activity']):
            reasons.append('minimum_activity')
    violation = candidate is not None and (not eligible(candidate, state) or expected == 'abstain')
    if selected == expected:
        error = None
    elif violation:
        error = 'constraint_violation'
    elif selected in {'none', 'tie', 'abstain'}:
        error = 'false_'+selected
    elif expected == 'tie':
        error = 'missed_tie'
    else:
        error = 'eligible_but_suboptimal'
    return {'expected_value': expected, 'selected_value': selected, 'error_kind': error,
            'constraint_violation': violation, 'constraint_reasons': reasons,
            'eligible_ids': [c['id'] for c in state['candidates'] if eligible(c, state)],
            'rule_mask': rule_mask(state)}


def audit_choice_failures(records, predictions):
    score_predictions(records, predictions)
    lookup = {p['id']: p for p in predictions}
    rows, patterns, count = [], Counter(), 0
    for record in records:
        if record.task != TASKS[0]:
            continue
        count += 1
        p = lookup[record.id]
        position = max(range(len(p['probabilities'])), key=p['probabilities'].__getitem__)
        trace = choice_trace(record.state, record.options[position].value)
        gold = next(option.value for option in record.options if option.code == record.answer)
        if trace['expected_value'] != gold:
            raise ValueError('record label disagrees with independent rule solver')
        if trace['error_kind'] is None:
            continue
        reason = '+'.join(trace['constraint_reasons']) or trace['error_kind']
        patterns[f"mask{trace['rule_mask']}/{record.case_tags[0]}/{reason}"] += 1
        rows.append({'question_id': record.id, 'group_id': record.group_id,
                     'case': record.case_tags[0], 'selected_probability': p['probabilities'][position], **trace})
    violations = sum(r['constraint_violation'] for r in rows)
    return {'choice_questions': count, 'choice_errors': len(rows), 'constraint_violations': violations,
            'constraint_violation_rate': violations/count if count else None,
            'error_kinds': dict(Counter(r['error_kind'] for r in rows)),
            'patterns': dict(sorted(patterns.items())), 'errors': rows,
            'scope': 'Development diagnostics only. Patterns may motivate new independently generated training families; do not copy dev states or IDs into train.'}
