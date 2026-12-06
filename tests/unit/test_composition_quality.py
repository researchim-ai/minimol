import hashlib
import json

import pytest

from minimol.data.decision_challenge import TASKS, solve
from minimol.data.decision_compositions import DEV_MASKS, build_compositions, rule_mask
from minimol.decision_lora import canonical, fingerprint, load_records, rescale_probabilities
from minimol.evaluation.composition_quality import (
    CompositionPolicy,
    baseline_registry,
    composition_snapshot,
)
from minimol.evaluation.decision_robustness import audit_robustness
from minimol.training.decision_observer import observe_stage
from minimol.training.decision_workflow import StagePlan, atomic_json


@pytest.fixture
def stage(tmp_path):
    root = tmp_path/'screen'
    build_compositions(root/'data', train_groups_per_rule=8, eval_groups_per_rule=128)
    data = root/'data/train_dev_cal.jsonl'
    rows = [r for r in load_records(data) if r.split == 'development']
    digest = fingerprint(data)
    run = root/'run'
    weight = run/'adapter/adapter_model.safetensors'
    weight.parent.mkdir(parents=True)
    weight.write_text('test-weight')
    identity = {'base': 'test-base', 'adapter_sha256': fingerprint(weight)}
    raw_predictions = [{'id': r.id, 'codes': [o.code for o in r.options],
                        'probabilities': [float(o.code == r.answer) for o in r.options]} for r in rows]
    calibrated = [{**p, 'probabilities': rescale_probabilities(p['probabilities'], 1.)} for p in raw_predictions]
    baseline = [{'id': r.id, 'codes': [o.code for o in r.options],
                 'probabilities': [1/len(r.options)]*len(r.options)} for r in rows]
    registry = {}
    for name in ['zero_shot', 'fewshot4', 'semantic_prior', 'uniform']:
        path = root/(name+'.json')
        atomic_json(path, {'data_sha256': digest, 'split': 'development', 'predictions': baseline,
                           'metrics': {'invented': 100}})
        registry[name] = str(path)
    policy = CompositionPolicy()
    experiment = {'data_sha256': digest, 'test_opened': False, 'baselines': registry,
                  'expected_updates': 2112, 'training_gpu_hours_cap': 2., 'quality_policy': policy.model_dump()}
    atomic_json(root/'experiment.json', experiment)
    version = 'minimol-decision-'+hashlib.sha256(canonical(identity).encode()).hexdigest()[:12]
    by_id = {r.id: r for r in rows}

    def predict(request):
        answers = []
        for question in request['questions']:
            value = solve(request['state'], by_id[question['question_id']].task)
            probabilities = [float(type(o['value']) is type(value) and o['value'] == value)
                             for o in question['options']]
            answers.append({'question_id': question['question_id'], 'codes': [o['code'] for o in question['options']],
                            'probabilities': probabilities, 'value': value})
        return {'answers': answers}

    by_rule = {}
    for mask in DEV_MASKS:
        subset = [r for r in rows if rule_mask(r.state) == mask]
        artifact = audit_robustness(subset, predict, groups_per_cohort=128, seed=11)
        artifact.update(data_sha256=digest, model_version=version)
        by_rule[str(mask)] = artifact
    artifacts = {
        root/'candidate_development.json': {'data_sha256': digest, 'split': 'development',
            'predictions': raw_predictions, 'scoring_identity': identity, 'adapter': str(weight.parent),
            'adapter_sha256': fingerprint(weight)},
        root/'candidate_temperature.json': {'data_sha256': digest, 'fit_split': 'calibration',
            'identity': identity, 'temperature': 1.},
        root/'candidate_metrics.json': {'data_sha256': digest, 'split': 'development', 'predictions': calibrated},
        root/'robustness.json': {'by_rule': by_rule},
        root/'sdk_api_smoke.json': {'model_version': version, 'sdk_api_parity': True, 'questions': 3},
        run/'status.json': {'status': 'completed', 'budget_reached': False, 'global_step': 2112},
        run/'run.json': {'signature': {'initial_adapter': None, 'data_sha256': digest}},
        run/'training_summary.json': {'elapsed_seconds': 100.},
    }
    for path, value in artifacts.items():
        atomic_json(path, value)
    outputs = [str(p) for p in artifacts]+[str(weight)]
    inputs = [str(data), str(root/'experiment.json')]+list(registry.values())
    plan = StagePlan(journal_dir=str(root/'execution'), max_wall_seconds=100.,
        input_hashes={p: fingerprint(p) for p in inputs}, jobs=[{'name': 'train',
        'argv': ['python', '--data', str(data), '--out', str(run)], 'timeout_seconds': 100., 'expected_outputs': outputs}])
    atomic_json(root/'execution_plan.json', plan.model_dump())
    atomic_json(root/'execution/status.json', {'status': 'completed', 'started_unix': 10.,
        'plan_sha256': fingerprint(root/'execution_plan.json'), 'completed': {'train': {
            'argv_sha256': hashlib.sha256(canonical(plan.jobs[0].argv).encode()).hexdigest(),
            'output_hashes': {p: fingerprint(p) for p in outputs}}}})
    return root, rows


def refresh(root, *paths):
    status = json.loads((root/'execution/status.json').read_text())
    for path in paths:
        status['completed']['train']['output_hashes'][str(path)] = fingerprint(path)
    atomic_json(root/'execution/status.json', status)


def test_good_screen_only_qualifies_for_confirmation(stage):
    root, _ = stage
    report = composition_snapshot(root)
    assert report['development_decision'] == 'PASS_FOR_CONFIRMATION', report
    assert report['release_decision'] == 'NOT_READY'
    assert set(report['by_rule']) == {'7', '8'}


def test_complete_registry_and_actual_predictions_required(stage):
    root, rows = stage
    experiment = json.loads((root/'experiment.json').read_text())
    paths = experiment['baselines']
    result = baseline_registry(rows, paths, experiment['data_sha256'])
    assert 'invented' not in result['zero_shot']['metrics']
    del paths['fewshot4']
    with pytest.raises(ValueError, match='complete baseline'):
        baseline_registry(rows, paths, experiment['data_sha256'])


def test_overall_gain_cannot_hide_a_failed_conjunction(stage):
    root, rows = stage
    raw_path, saved_path = root/'candidate_development.json', root/'candidate_metrics.json'
    raw = json.loads(raw_path.read_text())
    by_id = {r.id: r for r in rows}
    for prediction in raw['predictions']:
        row = by_id[prediction['id']]
        if row.task == TASKS[2] and rule_mask(row.state) == 7:
            gold = prediction['probabilities'].index(1.)
            prediction['probabilities'] = [float(i == (gold+1) % len(row.options)) for i in range(len(row.options))]
    atomic_json(raw_path, raw)
    saved = json.loads(saved_path.read_text())
    saved['predictions'] = [{**p, 'probabilities': rescale_probabilities(p['probabilities'], 1.)} for p in raw['predictions']]
    atomic_json(saved_path, saved)
    refresh(root, raw_path, saved_path)
    report = composition_snapshot(root)
    assert report['gates']['primary']['status'] == 'PASS'
    assert report['gates']['tasks']['status'] == 'PASS'
    assert report['gates']['rule_7_tasks']['status'] == 'FAIL'
    assert report['development_decision'] == 'NO_GO'


@pytest.mark.parametrize('failure', ['missing_rule', 'nan', 'wrong_model'])
def test_corrupt_or_incomplete_robustness_cannot_pass(stage, failure):
    root, _ = stage
    path = root/'robustness.json'
    artifact = json.loads(path.read_text())
    if failure == 'missing_rule':
        del artifact['by_rule']['8']
    elif failure == 'nan':
        artifact['by_rule']['7']['cohorts'][0]['semantics']['threshold_checks'][0]['p_lower_threshold'] = float('nan')
    else:
        artifact['by_rule']['7']['model_version'] = 'other'
    atomic_json(path, artifact)
    refresh(root, path)
    assert composition_snapshot(root)['development_decision'] == 'NO_GO'


def test_changed_calibration_is_not_accepted_even_with_new_receipt(stage):
    root, _ = stage
    path = root/'candidate_temperature.json'
    calibration = json.loads(path.read_text())
    calibration['identity'] = {'adapter_sha256': 'wrong'}
    atomic_json(path, calibration)
    refresh(root, path)
    report = composition_snapshot(root)
    assert report['development_decision'] == 'NO_GO'
    assert 'calibration' in report['gates']['evidence_integrity']['error']


def test_observer_preserves_budget_and_stops_on_source_drift(stage, monkeypatch):
    root, _ = stage
    source = root/'observer.py'
    source.write_text('first')
    manifest = root/'observer.json'
    atomic_json(manifest, {'stage': str(root), 'deadline_unix': 100.,
                          'input_hashes': {str(source): fingerprint(source)}})
    source.write_text('changed')
    report = observe_stage(root, root/'quality/latest.json', composition_snapshot, manifest=manifest, watch=True)
    assert report['watcher_status'] == 'inputs_changed'
    assert report['release_decision'] == 'NOT_READY'
    with pytest.raises(ValueError, match='overwrite'):
        observe_stage(root, root/'candidate_metrics.json', composition_snapshot)
    frozen = json.loads(manifest.read_text())
    frozen['deadline_unix'] = 1000.
    atomic_json(manifest, frozen)
    with pytest.raises(ValueError, match='deadline'):
        observe_stage(root, root/'quality/latest.json', composition_snapshot, manifest=manifest, watch=True)
