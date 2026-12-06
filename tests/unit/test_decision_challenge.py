import copy
import importlib.util
import json
from decimal import Decimal

import pytest

from minimol.data.decision_challenge import FAMILIES, TASKS, build_challenge, solve
from minimol.data.decision_challenge_balance import balance_challenge
from minimol.decision_lora import inference_request, load_records
from minimol.evaluation.decision_challenge import score_challenge


@pytest.fixture
def challenge(tmp_path):
    build_challenge(tmp_path/'challenge', groups_per_family=4)
    return load_records(tmp_path/'challenge/development.jsonl')


def test_all_compositions_are_development_only_reproducible_and_gold_free(tmp_path, challenge):
    build_challenge(tmp_path/'repeat', groups_per_family=4)
    assert (tmp_path/'repeat/development.jsonl').read_bytes() == (tmp_path/'challenge/development.jsonl').read_bytes()
    assert len(challenge) == 8*4*3
    assert {r.split for r in challenge} == {'development'}
    assert {r.case_tags[0] for r in challenge} == set(FAMILIES)
    assert {r.task for r in challenge} == set(TASKS)
    assert not (tmp_path/'challenge/sealed_test_labels.jsonl').exists()
    request = inference_request(challenge[:3]).model_dump()
    assert not {'answer', 'source', 'case_tags', 'split'} & request.keys()
    assert all('answer' not in q for q in request['questions'])
    with pytest.raises(ValueError, match='new challenge'):
        build_challenge(tmp_path/'challenge')


def test_exact_boundaries_and_unused_missing_data(challenge):
    choice = [r for r in challenge if r.task == TASKS[0]]
    missing = {r.case_tags[0]: r for r in choice if 'missing' in r.case_tags[0]}
    assert solve(missing['active_missing'].state, TASKS[0]) == 'abstain'
    assert solve(missing['inactive_missing'].state, TASKS[0]) not in {'abstain', 'none', 'tie'}
    for row in challenge:
        if row.case_tags[0] != 'scaled_boundaries':
            continue
        state = copy.deepcopy(row.state)
        assert Decimal(str(state['candidates'][0]['activity']))/Decimal(str(state['activity_scale'])) == Decimal(str(state['activity_threshold']))
        if row.kind == 'boolean':
            assert solve(state, row.task) is state['inclusive_threshold']
        if row.kind == 'ordinal_score':
            index = int(row.group_id.rsplit(':', 1)[-1]) % 4
            assert solve(state, row.task) == ['low', 'medium', 'high', 'high'][index]


def test_strict_toxicity_excludes_boundary_winner_and_cost_changes_objective(challenge):
    for row in challenge:
        if row.task != TASKS[0]:
            continue
        family = row.case_tags[0]
        value = solve(row.state, row.task)
        if family == 'strict_boundary':
            boundary = next(c for c in row.state['candidates'] if c['toxicity'] == row.state['toxicity_limit'])
            assert value != boundary['id']
            relaxed = copy.deepcopy(row.state)
            relaxed['strict_toxicity'] = False
            assert solve(relaxed, row.task) == boundary['id']
        if family == 'minimize_cost':
            assert value == min(row.state['candidates'], key=lambda c: c['cost'])['id']
            maximum = copy.deepcopy(row.state)
            maximum['objective'] = 'maximize_activity'
            assert solve(maximum, row.task) != value


def test_rule_ceiling_and_family_specific_constraint_failures(challenge):
    gold = [{'id': r.id, 'codes': [o.code for o in r.options],
             'probabilities': [float(o.code == r.answer) for o in r.options]} for r in challenge]
    report = score_challenge(challenge, gold)
    assert all(m['accuracy'] == 1. for m in report['metrics'].values())
    assert set(report['by_family']) == set(FAMILIES)
    assert report['choice_constraint_violation_rate'] == 0.
    for row, prediction in zip(challenge, gold, strict=True):
        if row.task == TASKS[0] and row.case_tags[0] == 'strict_boundary':
            boundary = next(c for c in row.state['candidates'] if c['toxicity'] == row.state['toxicity_limit'])
            prediction['probabilities'] = [float(o.value == boundary['id']) for o in row.options]
    changed = score_challenge(challenge, gold)
    assert changed['choice_constraint_violation_rate'] == 1/8
    assert changed['by_family']['strict_boundary']['synthetic_policy/'+TASKS[0]]['accuracy'] == 0.
    assert changed['by_family']['minimize_cost']['synthetic_policy/'+TASKS[0]]['accuracy'] == 1.


def test_balancing_keeps_groups_candidates_and_unrelated_labels(tmp_path, challenge):
    before = {r.id: r for r in challenge}
    manifest = balance_challenge(tmp_path/'challenge/development.jsonl', tmp_path/'balanced')
    after = load_records(tmp_path/'balanced/development.jsonl')
    assert len(after) == len(challenge)
    for row in after:
        parent = before[row.id]
        assert row.group_id == parent.group_id and row.entity_ids == parent.entity_ids
        assert row.state['candidates'] == parent.state['candidates']
        assert row.state['activity_threshold'] == parent.state['activity_threshold']
        if row.task != TASKS[2]:
            assert row.answer == parent.answer
        else:
            gold = next(o.value for o in row.options if o.code == row.answer)
            assert solve(row.state, row.task) == gold
    for labels in manifest['family_ordinal_labels'].values():
        assert set(labels) == {'low', 'medium', 'high'}
        assert max(labels.values())-min(labels.values()) <= 1
    assert manifest['new_independent_entities'] == 0
    assert manifest['same_group_entity_ids_as_parent'] is True


def test_comparison_recomputes_metrics_and_rejects_incompatible_scoring(tmp_path, challenge):
    from minimol.decision_lora import fingerprint

    spec = importlib.util.spec_from_file_location('challenge_comparison_test', 'scripts/compare_decision_challenge.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = tmp_path/'challenge/development.jsonl'
    for name in ['candidate', 'base']:
        predictions = [{'id': r.id, 'codes': [o.code for o in r.options],
                        'probabilities': [float(o.code == r.answer) if name == 'candidate' else 1/len(r.options)
                                          for o in r.options]} for r in challenge]
        artifact = {'data_sha256': fingerprint(data), 'split': 'development', 'predictions': predictions,
                    'scoring_identity': {'base': 'same-base', 'max_length': 512, 'adapter_sha256': name},
                    'metrics': {'fabricated': 'ignored'}}
        (tmp_path/(name+'.json')).write_text(json.dumps(artifact))
    report = module.compare(data, tmp_path/'candidate.json', tmp_path/'base.json', tmp_path/'comparison.json')
    assert all(v['accuracy'] == 1 for v in report['candidate']['metrics'].values())
    assert all(v['ci95'][1] < 0 for v in report['paired_comparison'].values())
    path = tmp_path/'base.json'
    artifact = json.loads(path.read_text())
    artifact['scoring_identity']['max_length'] = 1024
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match='scoring policy mismatch'):
        module.compare(data, tmp_path/'candidate.json', path, tmp_path/'invalid.json')
