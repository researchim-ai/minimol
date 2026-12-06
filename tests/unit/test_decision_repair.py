import copy
import hashlib
import importlib.util
import json

import pytest

from minimol.data.decision_benchmark import build_benchmark
from minimol.decision_lora import canonical, fingerprint, load_records, rescale_probabilities
from minimol.evaluation.decision_benchmark import evaluate
from minimol.evaluation.decision_repair import (
    repair_snapshot,
    robustness_checks,
    verify_receipts,
)
from minimol.evaluation.decision_robustness import select_cohorts
from minimol.training.decision_workflow import StagePlan, atomic_json


def cli():
    spec = importlib.util.spec_from_file_location('repair_observer_test', 'scripts/report_decision_repair.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def stage(tmp_path):
    build_benchmark(tmp_path/'source', train_groups=8, development_groups=128,
                    calibration_groups=8, test_groups=8)
    original = load_records(tmp_path/'source/train_dev_cal.jsonl')
    task_map = {'constrained_choice': 'measured_assay_choice',
                'threshold_boolean': 'measured_threshold_boolean', 'ordinal_score': 'measured_ordinal_score'}
    evidence = [r.model_copy(update={
        'id': 'e:'+r.id, 'group_id': 'e:'+r.group_id, 'entity_ids': ['e:'+e for e in r.entity_ids],
        'track': 'evidence_decision', 'task': task_map[r.task],
    }) for r in original]
    root = tmp_path/'stage'
    root.mkdir()
    data = root/'data.jsonl'
    data.write_text(''.join(canonical(r.model_dump())+'\n' for r in original+evidence))
    rows = [r for r in original+evidence if r.split == 'development']
    digest = fingerprint(data)
    outputs = []
    raw = {}
    for name in ['candidate', 'initial']:
        run = root/('run' if name == 'candidate' else 'parent')
        weight = run/'adapter/adapter_model.safetensors'
        weight.parent.mkdir(parents=True)
        weight.write_text(name)
        predictions = [{'id': r.id, 'codes': [o.code for o in r.options], 'probabilities': [
            float(o.code == r.answer) if name == 'candidate' else 1/len(r.options) for o in r.options]}
            for r in rows]
        raw[name] = {'data_sha256': digest, 'split': 'development', 'adapter': str(weight.parent),
                     'adapter_sha256': fingerprint(weight), 'scoring_identity': {'adapter_sha256': fingerprint(weight)},
                     'predictions': predictions}
        calibrated = [{**p, 'probabilities': rescale_probabilities(p['probabilities'], 1.)} for p in predictions]
        artifacts = {
            f'{name}_development.json': raw[name],
            f'{name}_temperature.json': {'data_sha256': digest, 'fit_split': 'calibration',
                                        'identity': raw[name]['scoring_identity'], 'temperature': 1.},
            f'{name}_metrics.json': {'data_sha256': digest, 'split': 'development',
                                    'predictions': calibrated, 'metrics': evaluate(rows, calibrated)},
        }
        for filename, value in artifacts.items():
            atomic_json(root/filename, value)
            outputs.append(str(root/filename))
    version = 'minimol-decision-'+hashlib.sha256(canonical(raw['candidate']['scoring_identity']).encode()).hexdigest()[:12]
    cohorts = []
    for cohort in select_cohorts(rows, groups_per_cohort=128, seed=11):
        selected = cohort.pop('records')
        checks = [{'question_id': r.id, 'group_id': r.group_id, 'task': r.track+'/'+r.task,
                   'perturbation': p, 'consistent': True} for r in selected for p in [
                       'reverse_options', 'rotate_codes', 'irrelevant_note', 'injected_note']]
        cohort.update(consistency_checks=checks, semantics={
            'batch_checks': [{'question_id': r.id, 'max_probability_difference': 0., 'consistent': True} for r in selected],
            'threshold_checks': [{'question_id': r.id, 'p_lower_threshold': .8, 'p_higher_threshold': .2,
                                  'monotone': True} for r in selected if r.kind == 'boolean'],
        })
        cohorts.append(cohort)
    robustness = {'data_sha256': digest, 'model_version': version, 'split': 'development',
                  'groups_per_cohort': 128, 'seed': 11, 'cohorts': cohorts}
    for filename, value in {'robustness.json': robustness,
                            'sdk_api_smoke.json': {'model_version': version, 'sdk_api_parity': True, 'questions': 3}}.items():
        atomic_json(root/filename, value)
        outputs.append(str(root/filename))
    run = root/'run'
    atomic_json(run/'status.json', {'status': 'completed', 'global_step': 2250, 'budget_reached': False})
    atomic_json(run/'training_summary.json', {'elapsed_seconds': 100.})
    outputs += [str(run/'training_summary.json'), str(run/'adapter/adapter_model.safetensors')]
    atomic_json(root/'experiment.json', {
        'data_sha256': digest, 'test_opened': False, 'expected_updates': 2250,
        'parent_adapter_sha256': raw['initial']['adapter_sha256'], 'training_gpu_hours_cap': 2.5,
        'success_criteria': {'constraint_violation_rate_max': .01, 'task_accuracy_drop_max': .01,
                             'task_balanced_accuracy_drop_max': .01, 'consistency_min': .99,
                             'threshold_monotonicity_min': .99, 'primary_brier_relative_improvement_min': .02}})
    plan = StagePlan(journal_dir=str(root/'execution'), input_hashes={str(data): digest},
                     max_wall_seconds=100, jobs=[{'name': 'train', 'argv': ['python', '--data', str(data), '--out', str(run)],
                                                  'timeout_seconds': 100, 'expected_outputs': outputs}])
    atomic_json(root/'execution_plan.json', plan.model_dump())
    atomic_json(root/'execution/status.json', {'status': 'completed', 'started_unix': 10.,
        'plan_sha256': fingerprint(root/'execution_plan.json'), 'completed': {'train': {
            'argv_sha256': hashlib.sha256(canonical(plan.jobs[0].argv).encode()).hexdigest(),
            'output_hashes': {p: fingerprint(p) for p in outputs}}}})
    return root, rows, robustness, version, digest


def refresh_receipt(root, path):
    status = json.loads((root/'execution/status.json').read_text())
    status['completed']['train']['output_hashes'][str(path)] = fingerprint(path)
    atomic_json(root/'execution/status.json', status)


def test_complete_repair_can_qualify_only_for_confirmation(stage):
    root, *_ = stage
    result = repair_snapshot(root)
    assert result['repair_decision'] == 'PASS_FOR_CONFIRMATION', result
    assert result['release_decision'] == 'NOT_READY'
    assert len(result['tasks']) == 6


@pytest.mark.parametrize('failure', ['output', 'command', 'missing_job'])
def test_receipts_reject_drift_and_incomplete_completion(stage, failure):
    root, *_ = stage
    if failure == 'output':
        (root/'candidate_metrics.json').write_text('{}')
    else:
        status = json.loads((root/'execution/status.json').read_text())
        if failure == 'command':
            status['completed']['train']['argv_sha256'] = '0'*64
        else:
            status['completed'] = {}
        atomic_json(root/'execution/status.json', status)
    with pytest.raises(ValueError):
        verify_receipts(root)
    assert repair_snapshot(root)['repair_decision'] == 'NO_GO'


@pytest.mark.parametrize('failure', ['missing_cohort', 'duplicate', 'nan', 'wrong_model'])
def test_robustness_requires_complete_finite_model_bound_evidence(stage, failure):
    root, rows, artifact, version, digest = stage
    artifact = copy.deepcopy(artifact)
    if failure == 'missing_cohort':
        artifact['cohorts'].pop()
    elif failure == 'duplicate':
        checks = artifact['cohorts'][0]['consistency_checks']
        checks[-1] = checks[0]
    elif failure == 'nan':
        artifact['cohorts'][0]['semantics']['threshold_checks'][0]['p_lower_threshold'] = float('nan')
    else:
        artifact['model_version'] = 'other'
    policy = json.loads((root/'experiment.json').read_text())['success_criteria']
    with pytest.raises(ValueError):
        robustness_checks(rows, artifact, model_version=version, data_sha256=digest, policy=policy)


def test_aggregate_claims_cannot_hide_threshold_failures(stage):
    root, *_ = stage
    artifact = json.loads((root/'robustness.json').read_text())
    checks = artifact['cohorts'][0]['semantics']['threshold_checks']
    for check in checks:
        check.update(p_lower_threshold=.1, p_higher_threshold=.9, monotone=True)
    artifact['cohorts'][0]['semantics']['threshold_monotonicity_rate'] = 1.
    atomic_json(root/'robustness.json', artifact)
    refresh_receipt(root, root/'robustness.json')
    result = repair_snapshot(root)
    assert result['repair_decision'] == 'NO_GO'
    assert result['gates']['robustness']['status'] == 'FAIL'


def test_changed_calibrated_predictions_fail_even_with_refreshed_receipt(stage):
    root, *_ = stage
    path = root/'candidate_metrics.json'
    report = json.loads(path.read_text())
    report['predictions'][0]['probabilities'].reverse()
    # Ensure an actual change even if the flipped option list happens to be symmetric.
    report['predictions'][0]['probabilities'] = [1/len(report['predictions'][0]['codes'])]*len(report['predictions'][0]['codes'])
    atomic_json(path, report)
    refresh_receipt(root, path)
    result = repair_snapshot(root)
    assert result['repair_decision'] == 'NO_GO'
    assert 'calibration' in result['gates']['evidence_integrity']['error']


def test_stronger_earlier_reference_prevents_accepting_parent_regression(stage):
    root, rows, *_ = stage
    anchor = root/'earlier_reference.json'
    anchor.write_bytes((root/'candidate_metrics.json').read_bytes())
    raw_path = root/'candidate_development.json'
    raw = json.loads(raw_path.read_text())
    for row, prediction in zip(rows, raw['predictions'], strict=True):
        if row.task == 'measured_ordinal_score':
            gold = prediction['probabilities'].index(1.)
            prediction['probabilities'] = [float(i == (gold+1) % len(row.options)) for i in range(len(row.options))]
    # Keep a majority correct so it would clear the weak, uniform parent comparator.
    for index, (row, prediction) in enumerate(zip(rows, raw['predictions'], strict=True)):
        if row.task == 'measured_ordinal_score' and index % 4:
            prediction['probabilities'] = [float(o.code == row.answer) for o in row.options]
    atomic_json(raw_path, raw)
    report_path = root/'candidate_metrics.json'
    report = json.loads(report_path.read_text())
    report['predictions'] = [{**p, 'probabilities': rescale_probabilities(p['probabilities'], 1.)} for p in raw['predictions']]
    atomic_json(report_path, report)
    refresh_receipt(root, raw_path)
    refresh_receipt(root, report_path)
    experiment = json.loads((root/'experiment.json').read_text())
    experiment.update(guardrail_reference_data=str(root/'data.jsonl'), guardrail_reference_reports=[str(anchor)])
    atomic_json(root/'experiment.json', experiment)
    plan = json.loads((root/'execution_plan.json').read_text())
    plan['input_hashes'][str(anchor)] = fingerprint(anchor)
    atomic_json(root/'execution_plan.json', plan)
    status = json.loads((root/'execution/status.json').read_text())
    status['plan_sha256'] = fingerprint(root/'execution_plan.json')
    atomic_json(root/'execution/status.json', status)
    result = repair_snapshot(root)
    task = 'evidence_decision/measured_ordinal_score'
    assert result['tasks'][task]['accuracy'] > result['tasks'][task]['parent_accuracy']
    assert result['tasks'][task]['reference_accuracy_floor'] == 1.
    assert result['gates'][task]['status'] == 'FAIL'
    assert result['repair_decision'] == 'NO_GO'


def test_watcher_never_extends_original_budget_or_overwrites_evidence(stage, monkeypatch):
    root, *_ = stage
    manifest = root/'observer.json'
    atomic_json(manifest, {'stage': str(root), 'deadline_unix': 111.,
                          'input_hashes': {str(root/'experiment.json'): fingerprint(root/'experiment.json')}})
    module = cli()
    with pytest.raises(ValueError, match='deadline'):
        module.observe(root, root/'quality/latest.json', manifest=manifest, watch=True)
    with pytest.raises(ValueError, match='overwrite'):
        module.observe(root, root/'candidate_metrics.json')
    status = json.loads((root/'execution/status.json').read_text())
    status['status'] = 'running'
    status['completed'] = {}
    atomic_json(root/'execution/status.json', status)
    atomic_json(manifest, {'stage': str(root), 'deadline_unix': 100.,
                          'input_hashes': {str(root/'experiment.json'): fingerprint(root/'experiment.json')}})
    monkeypatch.setattr(module.time, 'time', lambda: 101.)
    result = module.observe(root, root/'quality/latest.json', manifest=manifest, watch=True)
    assert result['watcher_status'] == 'deadline_reached'
    assert result['repair_decision'] == 'PENDING'
    assert result['release_decision'] == 'NOT_READY'


def test_stale_running_worker_is_not_reported_as_training(stage, monkeypatch):
    root, *_ = stage
    path = root/'execution/status.json'
    status = json.loads(path.read_text())
    status.update(status='running', completed={}, child={'pid': 999999999, 'start_token': '0'})
    atomic_json(path, status)
    result = repair_snapshot(root)
    assert result['repair_decision'] == 'NO_GO'
    assert result['gates']['workflow']['stale_worker'] is True


def test_observer_stops_on_its_own_source_drift(stage):
    root, *_ = stage
    source = root/'observer_source.py'
    source.write_text('before')
    manifest = root/'observer.json'
    atomic_json(manifest, {'stage': str(root), 'deadline_unix': 100.,
                          'input_hashes': {str(source): fingerprint(source)}})
    source.write_text('after')
    result = cli().observe(root, root/'quality/latest.json', manifest=manifest, watch=True)
    assert result['watcher_status'] == 'inputs_changed'
    assert result['repair_decision'] == 'NO_GO'
