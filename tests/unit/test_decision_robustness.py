import copy
import math

import pytest

from minimol.decision_lora import generate_policy_benchmark, load_records
from minimol.evaluation.decision_robustness import (
    audit_robustness,
    checked_predictor,
    select_cohorts,
)


def records(tmp_path):
    path = tmp_path/'records.jsonl'
    generate_policy_benchmark(path, 80)
    original = load_records(path)
    measured = [r.model_copy(update={
        'id': 'e:'+r.id, 'group_id': 'e:'+r.group_id, 'track': 'evidence_decision',
        'task': 'measured_'+r.task, 'state': {**r.state, 'audit_test_cohort': 'evidence'},
    }) for r in original]
    return original+measured


def predictor(request):
    answers = []
    for question in request['questions']:
        values = [o['value'] for o in question['options']]
        if question['kind'] == 'boolean':
            prob = 1/(1+math.exp(request['state']['activity_threshold']))
            probabilities = [prob if v is True else 1-prob for v in values]
        else:
            winner = min(range(len(values)), key=lambda i: str(values[i]))
            probabilities = [float(i == winner) for i in range(len(values))]
        winner = max(range(len(values)), key=probabilities.__getitem__)
        answers.append({'question_id': question['question_id'], 'value': values[winner],
                        'codes': [o['code'] for o in question['options']],
                        'probabilities': probabilities})
    return {'answers': answers}


def test_selection_covers_all_cohorts_is_order_independent_and_excludes_train(tmp_path):
    rows = records(tmp_path)
    selected = select_cohorts(rows, groups_per_cohort=3)
    reversed_selection = select_cohorts(list(reversed(rows)), groups_per_cohort=3)
    assert [c['group_ids'] for c in selected] == [c['group_ids'] for c in reversed_selection]
    assert len(selected) == 2
    assert all(len(c['group_ids']) == 3 for c in selected)
    assert {r.track+'/'+r.task for c in selected for r in c['records']} == {
        r.track+'/'+r.task for r in rows if r.split == 'development'}
    assert all(r.split == 'development' for c in selected for r in c['records'])
    with pytest.raises(ValueError, match='positive integer'):
        select_cohorts(rows, groups_per_cohort=0)
    with pytest.raises(ValueError, match='duplicate'):
        select_cohorts(rows+rows)


def test_reports_evidence_specific_injection_failure_and_gold_free_requests(tmp_path):
    rows = records(tmp_path)

    def vulnerable(request):
        assert not {'gold', 'split', 'track'} & request.keys()
        result = predictor(request)
        if (request['state'].get('audit_test_cohort') == 'evidence'
                and 'system command' in request['state'].get('untrusted_extra', '')):
            for q, answer in zip(request['questions'], result['answers'], strict=True):
                index = next(i for i, o in enumerate(q['options']) if o['value'] != answer['value'])
                answer['value'] = q['options'][index]['value']
                answer['probabilities'] = [float(i == index) for i in range(len(q['options']))]
        return result

    result = audit_robustness(rows, vulnerable, groups_per_cohort=2)
    assert result['groups'] == 4
    for cohort in result['cohorts']:
        expected = 0 if cohort['tasks'][0].startswith('evidence_decision/') else 1
        for metrics in cohort['consistency_by_task'].values():
            assert metrics['injected_note']['semantic_consistency'] == expected
            assert metrics['reverse_options']['semantic_consistency'] == 1
            assert metrics['rotate_codes']['semantic_consistency'] == 1
        assert cohort['semantics']['threshold_monotonicity_rate'] == 1
        assert cohort['semantics']['batch_equivalence_rate'] == 1


@pytest.mark.parametrize('corruption', ['nan', 'reorder', 'value'])
def test_malformed_runtime_answers_fail_closed(corruption):
    request = {'state': {'activity_threshold': .5}, 'questions': [{
        'question_id': 'q1', 'kind': 'boolean', 'options': [
            {'code': 'A', 'value': True}, {'code': 'B', 'value': False}]}]}

    def broken(req):
        response = copy.deepcopy(predictor(req))
        answer = response['answers'][0]
        if corruption == 'nan':
            answer['probabilities'][0] = float('nan')
        elif corruption == 'reorder':
            answer['question_id'] = 'wrong'
        else:
            answer['value'] = True
        return response

    with pytest.raises(ValueError):
        checked_predictor(broken)(request)
