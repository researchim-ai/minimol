"""Prospective screen gates for synthetic rule transfer, never release approval."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from minimol.data.decision_challenge import TASKS
from minimol.data.decision_compositions import DEV_MASKS, audit_compositions, rule_mask
from minimol.decision_lora import (
    canonical,
    fingerprint,
    load_records,
    rescale_probabilities,
    score_predictions,
)
from minimol.evaluation.decision_benchmark import paired_comparison
from minimol.evaluation.decision_challenge import score_challenge
from minimol.evaluation.decision_errors import diagnose
from minimol.evaluation.decision_repair import robustness_checks, verify_receipts


class CompositionPolicy(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    version: str = 'composition_screen_v1'
    relative_brier_gain: float = Field(default=.02, ge=0, le=1)
    max_accuracy_drop: float = Field(default=.01, ge=0, le=1)
    max_balanced_accuracy_drop: float = Field(default=.01, ge=0, le=1)
    max_constraint_violation: float = Field(default=.01, ge=0, le=1)
    min_consistency: float = Field(default=.99, ge=0, le=1)
    min_monotonicity: float = Field(default=.99, ge=0, le=1)
    min_groups_per_rule: int = Field(default=128, ge=2)


def read(path):
    return json.loads(Path(path).read_text())


def baseline_registry(records, paths, digest):
    required = {'zero_shot', 'fewshot4', 'semantic_prior', 'uniform'}
    if set(paths) != required:
        raise ValueError('complete baseline registry required; rule ceiling is separate')
    result = {}
    for name, path in paths.items():
        artifact = read(path)
        if artifact['data_sha256'] != digest or artifact['split'] != 'development':
            raise ValueError('baseline data/split mismatch: '+name)
        result[name] = {'predictions': artifact['predictions'],
                        **score_challenge(records, artifact['predictions'])}
    return result


def compare_screen(records, predictions, baselines, policy):
    score = score_challenge(records, predictions)
    primary = 'synthetic_policy/'+TASKS[0]
    strongest = min(baselines, key=lambda name: baselines[name]['metrics'][primary]['multiclass_brier'])
    baseline = baselines[strongest]
    paired = paired_comparison(records, predictions, baseline['predictions'])
    before, after = baseline['metrics'][primary]['multiclass_brier'], score['metrics'][primary]['multiclass_brier']
    relative = (before-after)/before if before > 0 else None
    diagnostics = diagnose(records, predictions, max_examples=0)
    base_diagnostics = {name: diagnose(records, values['predictions'], max_examples=0)
                        for name, values in baselines.items()}
    task_checks = {}
    for task, metric in score['metrics'].items():
        accuracy_floor = max(b['metrics'][task]['accuracy'] for b in baselines.values())
        balanced_floor = max(d[task]['balanced_accuracy'] for d in base_diagnostics.values())
        task_checks[task] = {'accuracy': metric['accuracy'], 'reference_accuracy': accuracy_floor,
                             'balanced_accuracy': diagnostics[task]['balanced_accuracy'],
                             'reference_balanced_accuracy': balanced_floor,
                             'pass': metric['accuracy']+policy.max_accuracy_drop >= accuracy_floor
                             and diagnostics[task]['balanced_accuracy']+policy.max_balanced_accuracy_drop >= balanced_floor}
    case_checks = {}
    for case, task_metrics in score['by_family'].items():
        case_checks[case] = {}
        for task, metric in task_metrics.items():
            floor = max(b['by_family'][case][task]['accuracy'] for b in baselines.values())
            case_checks[case][task] = {'accuracy': metric['accuracy'], 'reference_accuracy': floor,
                                      'pass': metric['accuracy']+policy.max_accuracy_drop >= floor}
    return {'strongest_primary_baseline': strongest, 'score': score, 'task_checks': task_checks,
            'case_checks': case_checks,
            'paired_comparison': paired, 'relative_brier_gain': relative,
            'primary_pass': relative is not None and relative >= policy.relative_brier_gain and paired[primary]['ci95'][1] < 0,
            'constraints_pass': score['choice_constraint_violation_rate'] <= policy.max_constraint_violation}


def composition_snapshot(stage, *, policy=None):
    stage = Path(stage)
    policy = policy or CompositionPolicy()
    report = {'version': policy.version, 'development_decision': 'PENDING', 'release_decision': 'NOT_READY',
              'stage': str(stage), 'gates': {},
              'scope': 'Single-seed synthetic composition screen. A pass permits comparable seed confirmation only; no test, biological quality or release approval.'}

    def gate(name, passed, **evidence):
        report['gates'][name] = {'status': 'PASS' if passed else 'FAIL', **evidence}

    try:
        plan, status = verify_receipts(stage)
        gate('receipts', True)
        report['workflow'] = {'status': status['status'], 'current_job': status.get('current_job')}
        if status['status'] != 'completed':
            stale = False
            child = status.get('child')
            if status['status'] == 'running' and child:
                try:
                    stat = Path(f'/proc/{child["pid"]}/stat').read_text().rsplit(')', 1)[1].split()
                    stale = stat[0] == 'Z' or stat[19] != child['start_token']
                except FileNotFoundError:
                    stale = True
            failed = status['status'] == 'failed' or stale
            report['gates']['workflow'] = {'status': 'FAIL' if failed else 'PENDING', 'stale_worker': stale}
            report['development_decision'] = 'NO_GO' if failed else 'PENDING'
            return report
        gate('workflow', True)
        experiment = read(stage/'experiment.json')
        if policy.model_dump() != experiment['quality_policy']:
            raise ValueError('quality policy differs from frozen experiment')
        train = next(j for j in plan.jobs if j.name == 'train')
        data = train.argv[train.argv.index('--data')+1]
        run = Path(train.argv[train.argv.index('--out')+1])
        digest = fingerprint(data)
        if digest != experiment['data_sha256'] or experiment['test_opened'] is not False:
            raise ValueError('experiment data/test declaration mismatch')
        gate('data', audit_compositions(data)['status'] == 'PASS')
        records = [r for r in load_records(data) if r.split == 'development']
        raw = read(stage/'candidate_development.json')
        fitted = read(stage/'candidate_temperature.json')
        saved = read(stage/'candidate_metrics.json')
        if any(a['data_sha256'] != digest for a in [raw, fitted, saved]):
            raise ValueError('candidate data identity mismatch')
        if raw['split'] != saved['split'] or raw['split'] != 'development':
            raise ValueError('candidate split mismatch')
        score_predictions(records, raw['predictions'])
        if fitted['fit_split'] != 'calibration' or fitted['identity'] != raw['scoring_identity']:
            raise ValueError('calibration identity mismatch')
        predictions = [{**p, 'probabilities': rescale_probabilities(p['probabilities'], fitted['temperature'])}
                       for p in raw['predictions']]
        if canonical(predictions) != canonical(saved['predictions']):
            raise ValueError('saved probabilities do not match raw/calibration')
        weight = run/'adapter/adapter_model.safetensors'
        if (Path(raw['adapter']).resolve() != weight.parent.resolve()
                or raw['adapter_sha256'] != fingerprint(weight)
                or raw['scoring_identity']['adapter_sha256'] != fingerprint(weight)):
            raise ValueError('evaluated adapter identity mismatch')
        paths = experiment['baselines']
        if not set(paths.values()) <= set(plan.input_hashes):
            raise ValueError('baseline registry is not frozen')
        baselines = baseline_registry(records, paths, digest)
        gate('baseline_registry', True, paths=paths)
        comparisons = {}
        for mask in DEV_MASKS:
            subset = [r for r in records if rule_mask(r.state) == mask]
            ids = {r.id for r in subset}
            if len({r.group_id for r in subset}) < policy.min_groups_per_rule:
                raise ValueError('insufficient groups in rule conjunction')
            per_rule_bases = {name: {'predictions': [p for p in b['predictions'] if p['id'] in ids]}
                              for name, b in baselines.items()}
            per_rule_bases = {name: {**b, **score_challenge(subset, b['predictions'])} for name, b in per_rule_bases.items()}
            comparison = compare_screen(subset, [p for p in predictions if p['id'] in ids], per_rule_bases, policy)
            comparisons[str(mask)] = comparison
            gate(f'rule_{mask}_tasks', all(c['pass'] for c in comparison['task_checks'].values()))
            gate(f'rule_{mask}_cases', all(c['pass'] for tasks in comparison['case_checks'].values() for c in tasks.values()))
            gate(f'rule_{mask}_constraints', comparison['constraints_pass'],
                 rate=comparison['score']['choice_constraint_violation_rate'])
            gate(f'rule_{mask}_primary', comparison['relative_brier_gain'] is not None
                 and comparison['relative_brier_gain'] >= 0)
        overall = compare_screen(records, predictions, baselines, policy)
        gate('primary', overall['primary_pass'], baseline=overall['strongest_primary_baseline'],
             relative_brier_gain=overall['relative_brier_gain'],
             **overall['paired_comparison']['synthetic_policy/'+TASKS[0]])
        gate('tasks', all(c['pass'] for c in overall['task_checks'].values()))
        gate('cases', all(c['pass'] for tasks in overall['case_checks'].values() for c in tasks.values()))
        gate('constraints', overall['constraints_pass'], rate=overall['score']['choice_constraint_violation_rate'])
        report['overall'] = overall
        report['by_rule'] = comparisons
        version = 'minimol-decision-'+hashlib.sha256(canonical(raw['scoring_identity']).encode()).hexdigest()[:12]
        audit = read(stage/'robustness.json')
        if set(audit['by_rule']) != {str(m) for m in DEV_MASKS}:
            raise ValueError('robustness rule coverage incomplete')
        checks = {}
        for mask in DEV_MASKS:
            subset = [r for r in records if rule_mask(r.state) == mask]
            checks[str(mask)] = robustness_checks(subset, audit['by_rule'][str(mask)], model_version=version,
                                                 data_sha256=digest, policy={
                                                     'consistency_min': policy.min_consistency,
                                                     'threshold_monotonicity_min': policy.min_monotonicity})
        gate('robustness', all(c['pass'] for values in checks.values() for c in values), by_rule=checks)
        api = read(stage/'sdk_api_smoke.json')
        gate('sdk_api', api.get('model_version') == version and api.get('sdk_api_parity') is True
             and type(api.get('questions')) is int and api['questions'] > 0)
        training = read(run/'status.json')
        summary = read(run/'training_summary.json')
        signature = read(run/'run.json')['signature']
        elapsed = summary['elapsed_seconds']
        gate('training', training['status'] == 'completed' and training.get('budget_reached') is False
             and training['global_step'] == experiment['expected_updates']
             and signature.get('initial_adapter') is None and signature['data_sha256'] == digest
             and math.isfinite(elapsed) and 0 < elapsed <= experiment['training_gpu_hours_cap']*3600)
        report['model_version'] = version
        report['development_decision'] = 'PASS_FOR_CONFIRMATION' if all(g['status'] == 'PASS' for g in report['gates'].values()) else 'NO_GO'
    except (ValueError, OSError, KeyError, TypeError, StopIteration, ZeroDivisionError) as exc:
        gate('evidence_integrity', False, error=str(exc))
        report['development_decision'] = 'NO_GO'
    return report
