"""Read-only verdict for a bounded repair, distinct from scientific confirmation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from minimol.decision_lora import canonical, fingerprint, load_records, rescale_probabilities
from minimol.evaluation.decision_benchmark import evaluate, paired_comparison
from minimol.evaluation.decision_errors import diagnose
from minimol.evaluation.decision_readiness import QualityPolicy
from minimol.evaluation.decision_robustness import select_cohorts
from minimol.training.decision_workflow import StagePlan

PERTURBATIONS = {'reverse_options', 'rotate_codes', 'irrelevant_note', 'injected_note'}


def read(path):
    return json.loads(Path(path).read_text())


def verify_receipts(stage):
    """Check every input and every completed job output, including command identity."""
    stage = Path(stage)
    plan_path = stage/'execution_plan.json'
    plan = StagePlan.model_validate(read(plan_path))
    status = read(stage/'execution/status.json')
    if status['plan_sha256'] != fingerprint(plan_path):
        raise ValueError('workflow plan identity changed')
    for name, digest in plan.input_hashes.items():
        if fingerprint(name) != digest:
            raise ValueError('frozen input changed: '+name)
    jobs = {job.name: job for job in plan.jobs}
    for name, receipt in status['completed'].items():
        if name not in jobs:
            raise ValueError('unknown completed job')
        job = jobs[name]
        digest = hashlib.sha256(canonical(job.argv).encode()).hexdigest()
        if receipt['argv_sha256'] != digest or set(receipt['output_hashes']) != set(job.expected_outputs):
            raise ValueError('completed command/output receipt mismatch: '+name)
        for output, expected in receipt['output_hashes'].items():
            if fingerprint(output) != expected:
                raise ValueError('completed output changed: '+output)
    if status['status'] == 'completed' and set(status['completed']) != set(jobs):
        raise ValueError('workflow completed without all required jobs')
    return plan, status


def robustness_checks(records, artifact, *, model_version, data_sha256, policy):
    """Recompute rates from individual checks; require exact cohort and task coverage."""
    if (artifact['model_version'] != model_version or artifact['data_sha256'] != data_sha256
            or artifact.get('split') != 'development'):
        raise ValueError('robustness model/data/split mismatch')
    expected = select_cohorts(records, groups_per_cohort=128, seed=11)
    if artifact.get('groups_per_cohort') != 128 or artifact.get('seed') != 11:
        raise ValueError('unexpected robustness sampling protocol')
    if len(artifact['cohorts']) != len(expected):
        raise ValueError('robustness cohort missing')
    output = []
    for actual, cohort in zip(artifact['cohorts'], expected, strict=True):
        if actual['group_ids'] != cohort['group_ids'] or actual['tasks'] != cohort['tasks']:
            raise ValueError('robustness selected groups/tasks mismatch')
        rows = {r.id: r for r in cohort['records']}
        if len(cohort['group_ids']) < 128:
            raise ValueError('insufficient independent robustness groups per cohort')
        checks = actual['consistency_checks']
        keys = [(c['question_id'], c['perturbation']) for c in checks]
        if len(keys) != len(set(keys)) or set(keys) != {(qid, p) for qid in rows for p in PERTURBATIONS}:
            raise ValueError('incomplete/duplicate robustness checks')
        for check in checks:
            row = rows[check['question_id']]
            if (check['group_id'] != row.group_id or check['task'] != row.track+'/'+row.task
                    or type(check['consistent']) is not bool):
                raise ValueError('malformed robustness check')
        for task in cohort['tasks']:
            for perturbation in sorted(PERTURBATIONS):
                selected = [c for c in checks if c['task'] == task and c['perturbation'] == perturbation]
                rate = sum(c['consistent'] for c in selected)/len(selected)
                output.append({'check': task+'/'+perturbation, 'rate': rate,
                               'pass': rate >= policy['consistency_min']})
        semantics = actual['semantics']
        batch = semantics['batch_checks']
        if len(batch) != len(rows) or {c['question_id'] for c in batch} != set(rows):
            raise ValueError('incomplete/duplicate batch checks')
        for check in batch:
            difference = check['max_probability_difference']
            if type(difference) not in (int, float) or not math.isfinite(difference) or difference < 0 or type(check['consistent']) is not bool:
                raise ValueError('invalid batch check')
        batch_rate = sum(c['consistent'] and c['max_probability_difference'] <= 1e-6 for c in batch)/len(batch)
        threshold = semantics['threshold_checks']
        expected_ids = {r.id for r in rows.values() if r.kind == 'boolean' and 'activity_threshold' in r.question}
        if (not expected_ids or len(threshold) != len(expected_ids)
                or {c['question_id'] for c in threshold} != expected_ids):
            raise ValueError('missing/duplicate threshold checks')
        monotone = []
        for check in threshold:
            low, high = check['p_lower_threshold'], check['p_higher_threshold']
            if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1 for p in (low, high)):
                raise ValueError('invalid threshold probabilities')
            monotone.append(low+1e-6 >= high)
        rate = sum(monotone)/len(monotone)
        output += [{'check': ','.join(cohort['tasks'])+'/batch', 'rate': batch_rate,
                    'pass': batch_rate >= policy['consistency_min']},
                   {'check': ','.join(cohort['tasks'])+'/monotonicity', 'rate': rate,
                    'pass': rate >= policy['threshold_monotonicity_min']}]
    return output


def calibrated_predictions(stage, name, digest):
    """Bind saved probabilities to their raw scoring identity and calibration artifact."""
    stage = Path(stage)
    raw = read(stage/f'{name}_development.json')
    calibration = read(stage/f'{name}_temperature.json')
    report = read(stage/f'{name}_metrics.json')
    if any(a.get('data_sha256') != digest for a in [raw, calibration, report]):
        raise ValueError('evaluation dataset identity mismatch')
    if raw['split'] != 'development' or report['split'] != 'development':
        raise ValueError('only development evaluation is allowed')
    if calibration['fit_split'] != 'calibration' or calibration['identity'] != raw['scoring_identity']:
        raise ValueError('calibration scoring identity mismatch')
    expected = [{**p, 'probabilities': rescale_probabilities(p['probabilities'], calibration['temperature'])}
                for p in raw['predictions']]
    if canonical(expected) != canonical(report['predictions']):
        raise ValueError('saved evaluation differs from raw predictions/calibration')
    weight = Path(raw['adapter'])/'adapter_model.safetensors'
    adapter_sha = fingerprint(weight)
    if raw['adapter_sha256'] != adapter_sha or raw['scoring_identity']['adapter_sha256'] != adapter_sha:
        raise ValueError('evaluated adapter identity mismatch')
    return report['predictions'], raw


def repair_snapshot(stage):
    stage = Path(stage)
    result = {'version': 'decision_repair_review_v1', 'stage': str(stage),
              'repair_decision': 'PENDING', 'release_decision': 'NOT_READY', 'gates': {},
              'scope': 'Development-driven repair against its parent only. No claim of independent seed/test confirmation, biological outcome prediction or release clearance.'}

    def gate(name, passed, **evidence):
        result['gates'][name] = {'status': 'PASS' if passed else 'FAIL', **evidence}

    try:
        plan, workflow = verify_receipts(stage)
        gate('receipts', True)
        result['workflow'] = {'status': workflow['status'], 'current_job': workflow.get('current_job')}
        if workflow['status'] != 'completed':
            stale = False
            child = workflow.get('child')
            if workflow['status'] == 'running' and child:
                try:
                    stat = Path(f'/proc/{child["pid"]}/stat').read_text().rsplit(')', 1)[1].split()
                    stale = stat[0] == 'Z' or stat[19] != child['start_token']
                except FileNotFoundError:
                    stale = True
            failed = workflow['status'] == 'failed' or stale
            result['gates']['workflow'] = {'status': 'FAIL' if failed else 'PENDING',
                                            'stale_worker': stale}
            result['repair_decision'] = 'NO_GO' if failed else 'PENDING'
            return result
        gate('workflow', True)
        experiment = read(stage/'experiment.json')
        policy = experiment['success_criteria']
        required = ['constraint_violation_rate_max', 'task_accuracy_drop_max',
                    'task_balanced_accuracy_drop_max', 'consistency_min',
                    'threshold_monotonicity_min', 'primary_brier_relative_improvement_min']
        if any(type(policy[k]) not in (int, float) or not math.isfinite(policy[k]) or not 0 <= policy[k] <= 1 for k in required):
            raise ValueError('invalid repair criteria')
        train = next(j for j in plan.jobs if j.name == 'train')
        data = Path(train.argv[train.argv.index('--data')+1])
        run = Path(train.argv[train.argv.index('--out')+1])
        receipted = {p for job in plan.jobs for p in job.expected_outputs}
        required_outputs = {str(stage/n) for n in [
            'candidate_development.json', 'candidate_temperature.json', 'candidate_metrics.json',
            'initial_development.json', 'initial_temperature.json', 'initial_metrics.json',
            'robustness.json', 'sdk_api_smoke.json']}
        required_outputs |= {str(run/'training_summary.json'), str(run/'adapter/adapter_model.safetensors')}
        if not {Path(p).resolve() for p in required_outputs} <= {Path(p).resolve() for p in receipted}:
            raise ValueError('required evidence is not bound to completed output receipts')
        digest = fingerprint(data)
        if digest != experiment['data_sha256'] or experiment['test_opened'] is not False:
            raise ValueError('experiment data/test declaration mismatch')
        all_records = load_records(data)
        if any(r.split == 'test' for r in all_records):
            raise ValueError('closed-test labels found in repair data')
        records = [r for r in all_records if r.split == 'development']
        candidate, raw = calibrated_predictions(stage, 'candidate', digest)
        baseline, parent_raw = calibrated_predictions(stage, 'initial', digest)
        if (raw['adapter_sha256'] == parent_raw['adapter_sha256']
                or parent_raw['adapter_sha256'] != experiment['parent_adapter_sha256']
                or Path(raw['adapter']).resolve() != (run/'adapter').resolve()):
            raise ValueError('wrong candidate/parent adapter')
        status = read(run/'status.json')
        summary = read(run/'training_summary.json')
        elapsed = summary['elapsed_seconds']
        gate('training', status['status'] == 'completed' and status.get('budget_reached') is False
             and status.get('global_step') == experiment['expected_updates']
             and math.isfinite(elapsed) and 0 < elapsed <= experiment['training_gpu_hours_cap']*3600)
        metrics, parent = evaluate(records, candidate), evaluate(records, baseline)
        required_tasks = set(QualityPolicy().required_tasks)
        if set(metrics) != required_tasks or set(parent) != required_tasks:
            raise ValueError('required task coverage differs')
        candidate_diag = diagnose(records, candidate, max_examples=0)
        parent_diag = diagnose(records, baseline, max_examples=0)
        references = [(parent, parent_diag)]
        reference_paths = experiment.get('guardrail_reference_reports', [])
        if reference_paths:
            reference_data = experiment['guardrail_reference_data']
            if reference_data not in plan.input_hashes or not set(reference_paths) <= set(plan.input_hashes):
                raise ValueError('guardrail references must be frozen stage inputs')
            reference_rows = [r for r in load_records(reference_data) if r.split == 'development']
            if canonical([r.model_dump() for r in reference_rows]) != canonical([r.model_dump() for r in records]):
                raise ValueError('guardrail references use different evaluation records')
            for path in reference_paths:
                reference = read(path)
                if reference['split'] != 'development' or reference['data_sha256'] != fingerprint(reference_data):
                    raise ValueError('guardrail reference data/split identity mismatch')
                references.append((evaluate(records, reference['predictions']),
                                   diagnose(records, reference['predictions'], max_examples=0)))
        tasks = {}
        for task in sorted(required_tasks):
            accuracy_floor = max(m[task]['accuracy'] for m, _ in references)
            balanced_floor = max(d[task]['balanced_accuracy'] for _, d in references)
            tasks[task] = {'accuracy': metrics[task]['accuracy'],
                           'parent_accuracy': parent[task]['accuracy'],
                           'balanced_accuracy': candidate_diag[task]['balanced_accuracy'],
                           'parent_balanced_accuracy': parent_diag[task]['balanced_accuracy'],
                           'multiclass_brier': metrics[task]['multiclass_brier'],
                           'parent_multiclass_brier': parent[task]['multiclass_brier'],
                           'reference_accuracy_floor': accuracy_floor,
                           'reference_balanced_accuracy_floor': balanced_floor}
            gate(task, metrics[task]['accuracy']+policy['task_accuracy_drop_max'] >= accuracy_floor
                 and candidate_diag[task]['balanced_accuracy']+policy['task_balanced_accuracy_drop_max'] >= balanced_floor)
        result['tasks'] = tasks
        primary = QualityPolicy().primary_task
        effect = paired_comparison(records, candidate, baseline)[primary]
        relative = (parent[primary]['multiclass_brier']-metrics[primary]['multiclass_brier'])/parent[primary]['multiclass_brier'] if parent[primary]['multiclass_brier'] > 0 else None
        gate('primary', relative is not None and relative >= policy['primary_brier_relative_improvement_min']
             and effect['ci95'][1] < 0 and effect['groups'] >= 128,
             relative_brier_improvement=relative, **effect)
        violation = metrics[primary]['toxicity_constraint_violation_rate']
        gate('constraints', violation is not None and violation <= policy['constraint_violation_rate_max'], rate=violation)
        version = 'minimol-decision-'+hashlib.sha256(canonical(raw['scoring_identity']).encode()).hexdigest()[:12]
        checks = robustness_checks(records, read(stage/'robustness.json'), model_version=version,
                                   data_sha256=digest, policy=policy)
        gate('robustness', all(c['pass'] for c in checks), checks=checks)
        api = read(stage/'sdk_api_smoke.json')
        gate('sdk_api', api.get('model_version') == version and api.get('sdk_api_parity') is True
             and type(api.get('questions')) is int and api['questions'] > 0)
        result['model_version'] = version
        result['repair_decision'] = 'PASS_FOR_CONFIRMATION' if all(g['status'] == 'PASS' for g in result['gates'].values()) else 'NO_GO'
    except (ValueError, OSError, KeyError, TypeError, StopIteration, ZeroDivisionError) as exc:
        gate('evidence_integrity', False, error=str(exc))
        result['repair_decision'] = 'NO_GO'
    return result
