import copy

from minimol.evaluation.composition_failures import choice_trace


def state():
    return {'candidates': [{'id': 'a', 'activity': 200., 'toxicity': .1, 'cost': 3.},
                           {'id': 'b', 'activity': 100., 'toxicity': .2, 'cost': 2.}],
            'activity_scale': 100., 'toxicity_limit': .5, 'strict_toxicity': False,
            'use_cost_limit': True, 'cost_limit': 5., 'use_minimum_activity': True,
            'minimum_activity': .5, 'objective': 'maximize_activity', 'evidence_conflict': False}


def test_suboptimal_eligible_candidate_is_distinct_from_constraint_violation():
    result = choice_trace(state(), 'b')
    assert result['error_kind'] == 'eligible_but_suboptimal'
    assert not result['constraint_violation']
    assert choice_trace(state(), 'none')['error_kind'] == 'false_none'
    assert choice_trace(state(), 'a')['error_kind'] is None


def test_constraints_use_scaled_activity_and_strict_boundary():
    value = state()
    value.update(strict_toxicity=True, minimum_activity=1.5)
    value['candidates'][1].update(toxicity=.5, cost=6.)
    result = choice_trace(value, 'b')
    assert result['constraint_violation']
    assert set(result['constraint_reasons']) == {'toxicity_limit', 'cost_limit', 'minimum_activity'}


def test_required_missing_evidence_causes_global_abstention_but_inactive_missing_does_not():
    value = state()
    value['candidates'][1]['cost'] = None
    result = choice_trace(value, 'a')
    assert result['expected_value'] == 'abstain'
    assert result['constraint_reasons'] == ['required_missing_evidence_requires_abstain']
    inactive = copy.deepcopy(value)
    inactive['use_cost_limit'] = False
    assert not choice_trace(inactive, 'a')['constraint_violation']
    assert choice_trace(inactive, 'a')['error_kind'] is None


def test_audit_resolves_answer_codes_to_semantics(tmp_path):
    from minimol.data.decision_challenge import build_challenge
    from minimol.decision_lora import load_records
    from minimol.evaluation.composition_failures import audit_choice_failures

    build_challenge(tmp_path/'data', groups_per_family=4)
    records = load_records(tmp_path/'data/development.jsonl')
    predictions = [{'id': r.id, 'codes': [o.code for o in r.options],
                    'probabilities': [float(o.code == r.answer) for o in r.options]} for r in records]
    report = audit_choice_failures(records, predictions)
    assert report['choice_errors'] == report['constraint_violations'] == 0
    assert report['choice_questions'] == 32
