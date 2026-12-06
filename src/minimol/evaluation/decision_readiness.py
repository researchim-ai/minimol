"""Fail-closed, evidence-based development and release decisions.

These checks organize evidence; they do not create biological validation or license rights.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from minimol.data.decision_integrity import audit_dataset
from minimol.decision_lora import canonical, fingerprint, load_records
from minimol.evaluation.decision_benchmark import evaluate, paired_comparison
from minimol.evaluation.decision_errors import diagnose


class QualityPolicy(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    version: str = 'decision_quality_v2'
    primary_task: str = 'synthetic_policy/constrained_choice'
    relative_brier_improvement: float = Field(default=.02, ge=0, le=1)
    min_groups: int = Field(default=128, ge=2)
    min_seeds: int = Field(default=3, ge=2)
    max_accuracy_drop: float = Field(default=.01, ge=0, le=1)
    max_balanced_accuracy_drop: float = Field(default=.01, ge=0, le=1)
    min_consistency: float = Field(default=.99, ge=0, le=1)
    min_consistency_groups: int = Field(default=128, ge=2)
    max_constraint_violation_rate: float = Field(default=.01, ge=0, le=1)
    required_baselines: list[str] = Field(default_factory=lambda: ['initial_adapter','semantic_train_prior','fewshot4'],min_length=1)
    required_tasks: list[str] = Field(default_factory=lambda: [
        'synthetic_policy/constrained_choice', 'synthetic_policy/threshold_boolean',
        'synthetic_policy/ordinal_score', 'evidence_decision/measured_assay_choice',
        'evidence_decision/measured_threshold_boolean', 'evidence_decision/measured_ordinal_score'],min_length=1)

    @model_validator(mode='after')
    def declared_tasks(self):
        if self.primary_task not in self.required_tasks:
            raise ValueError('primary task must be included in required task guardrails')
        if len(set(self.required_tasks))!=len(self.required_tasks) or len(set(self.required_baselines))!=len(self.required_baselines):
            raise ValueError('task and baseline declarations must be unique')
        return self


def _json(path):
    if not isinstance(path,(str,Path)):
        return None
    path = Path(path)
    try:
        value = json.loads(path.read_text()) if path.is_file() else None
    except (OSError, ValueError):
        return None
    return value if isinstance(value,dict) else None


def _gate(status, reason, **evidence):
    return {'status': status, 'reason': reason, **evidence}


def audit_frozen_stage(stage):
    stage = Path(stage)
    plan = _json(stage/'execution_plan.json')
    workflow = _json(stage/'execution/status.json')
    if not plan:
        return _gate('PENDING', 'frozen execution plan is missing')
    mismatches = []
    for name, digest in plan.get('input_hashes', {}).items():
        path = Path(name)
        if not path.is_file() or fingerprint(path) != digest:
            mismatches.append(name)
    if not plan.get('input_hashes'):
        mismatches.append('empty input hash manifest')
    if workflow and workflow.get('plan_sha256') != fingerprint(stage/'execution_plan.json'):
        mismatches.append('workflow plan hash')
    return _gate('FAIL' if mismatches else 'PASS', 'frozen file/plan integrity', mismatches=mismatches)


def readiness(stage, *, policy=None, seed_runs=(), seed_reports=None, baseline_reports=None, release_evidence=None):
    """Read current artifacts without opening closed test labels or touching training."""
    stage = Path(stage)
    policy = policy if isinstance(policy, QualityPolicy) else QualityPolicy.model_validate(policy or {})
    gates = {'frozen_integrity': audit_frozen_stage(stage)}
    manifest = _json(stage/'manifest.json')
    candidate = _json(stage/'candidate_metrics.json')
    baseline = _json(stage/'initial_metrics.json')
    workflow = _json(stage/'execution/status.json')
    gates['workflow'] = _gate('PASS' if workflow and workflow.get('status') == 'completed' else
                              'FAIL' if workflow and workflow.get('status') == 'failed' else 'PENDING',
                              'whole workflow completion, not only optimizer steps')
    data_path = stage/'train_dev_cal.jsonl'
    if data_path.is_file():
        try:
            dataset_audit = audit_dataset(data_path)
            gates['data_integrity'] = _gate('PASS' if dataset_audit['status']=='PASS' else 'FAIL' if dataset_audit['status']=='FAIL' else 'PENDING',
                'label consistency, split identity, raw-target exposure and reverse complements',audit=dataset_audit)
        except ValueError as exc:
            gates['data_integrity'] = _gate('FAIL','dataset validation failed',error=str(exc))
    else:
        gates['data_integrity'] = _gate('PENDING','benchmark file missing')
    comparison = {}
    records = None
    available_baselines = {}
    gates['baseline_registry'] = _gate('PENDING','complete declared baseline registry required')
    if not candidate or not baseline:
        gates['evaluation'] = _gate('PENDING', 'candidate and baseline metrics are required')
        gates['primary'] = _gate('PENDING', 'no complete paired evaluation')
        gates['task_guardrails'] = _gate('PENDING', 'no complete task evaluation')
    else:
        data_path = stage/'train_dev_cal.jsonl'
        valid = (data_path.is_file() and manifest and manifest.get('data_sha256') == fingerprint(data_path)
                 and candidate.get('data_sha256') == manifest['data_sha256']
                 and baseline.get('data_sha256') == manifest['data_sha256']
                 and candidate.get('split') == baseline.get('split') == 'development')
        gates['evaluation'] = _gate('PASS' if valid else 'FAIL', 'same immutable development data and complete prediction identities')
        if valid:
            records = [r for r in load_records(data_path) if r.split == 'development']
            computed = evaluate(records, candidate['predictions'])
            base_computed = evaluate(records, baseline['predictions'])
            consistent = all(task in report.get('metrics', {}) and
                all(math.isclose(values[key], report['metrics'][task].get(key, float('nan')),rel_tol=1e-8,abs_tol=1e-10)
                    for key in ['accuracy','multiclass_brier','n','groups'])
                for report, expected in [(candidate,computed),(baseline,base_computed)] for task,values in expected.items())
            if not consistent:
                raise ValueError('stored aggregate metrics disagree with saved predictions')
            candidate = dict(candidate,metrics=computed)
            baseline = dict(baseline,metrics=base_computed)
            available_baselines = {'initial_adapter':baseline}
            baseline_errors=[]
            for name,path in (baseline_reports or {}).items():
                if name=='initial_adapter':
                    baseline_errors.append('initial_adapter is reserved for the frozen stage comparator')
                    continue
                report=_json(path)
                if not report:
                    continue
                if report.get('data_sha256')!=manifest['data_sha256'] or report.get('split')!='development':
                    baseline_errors.append(name+': incompatible data/split')
                    continue
                try:
                    metrics=evaluate(records,report['predictions'])
                except (ValueError,KeyError,TypeError) as exc:
                    baseline_errors.append(name+': '+str(exc))
                    continue
                available_baselines[name]=dict(report,metrics=metrics)
            missing_baselines=sorted(set(policy.required_baselines)-set(available_baselines))
            gates['baseline_registry']=_gate('FAIL' if baseline_errors else 'PENDING' if missing_baselines else 'PASS',
                'all required comparators must cover the same immutable questions',missing=missing_baselines,errors=baseline_errors,
                available=sorted(available_baselines))
            primary_candidates={name:report for name,report in available_baselines.items() if policy.primary_task in report['metrics']}
            if not primary_candidates:
                raise ValueError('no baseline covers declared primary task')
            strongest=min(primary_candidates,key=lambda name:primary_candidates[name]['metrics'][policy.primary_task]['multiclass_brier'])
            baseline=primary_candidates[strongest]
            gates['baseline_registry']['strongest_primary_baseline']=strongest
            comparison = paired_comparison(records, candidate['predictions'], baseline['predictions'])
            primary = comparison.get(policy.primary_task)
            a = candidate.get('metrics', {}).get(policy.primary_task)
            b = baseline.get('metrics', {}).get(policy.primary_task)
            if not primary or not a or not b:
                gates['primary'] = _gate('PENDING', 'declared primary task is missing')
            else:
                relative = (b['multiclass_brier']-a['multiclass_brier'])/b['multiclass_brier'] if b['multiclass_brier'] > 0 else None
                enough = primary['groups'] >= policy.min_groups
                positive = relative is not None and relative >= policy.relative_brier_improvement and primary['ci95'][1] < 0
                gates['primary'] = _gate('PASS' if positive and enough else 'PENDING' if not enough else 'FAIL',
                    'paired group CI, practical effect, and independent group count',
                    relative_brier_improvement=relative, **primary)
            candidate_diagnostics = diagnose(records,candidate['predictions'],max_examples=0)
            baseline_diagnostics = diagnose(records,baseline['predictions'],max_examples=0)
            all_baseline_diagnostics={name:diagnose(records,report['predictions'],max_examples=0) for name,report in available_baselines.items()}
            missing, regressions, balanced_regressions, violations = [], [], [], []
            for task in policy.required_tasks:
                av = candidate.get('metrics', {}).get(task)
                references=[report['metrics'][task] for report in available_baselines.values() if task in report['metrics']]
                bv = max(references,key=lambda value:value['accuracy']) if references else None
                if av is None or bv is None:
                    missing.append(task)
                    continue
                if av['accuracy'] < bv['accuracy']-policy.max_accuracy_drop:
                    regressions.append(task)
                if candidate_diagnostics[task]['balanced_accuracy'] < max(values[task]['balanced_accuracy'] for values in all_baseline_diagnostics.values() if task in values)-policy.max_balanced_accuracy_drop:
                    balanced_regressions.append(task)
                rate = av.get('toxicity_constraint_violation_rate')
                if rate is not None and rate > policy.max_constraint_violation_rate:
                    violations.append(task)
            gates['task_guardrails'] = _gate('FAIL' if regressions or balanced_regressions or violations else 'PENDING' if missing else 'PASS',
                'no hidden domain/task regressions and constraint violations', missing=missing,
                accuracy_regressions=regressions, balanced_accuracy_regressions=balanced_regressions, constraint_violations=violations)
        else:
            gates['primary'] = _gate('PENDING', 'invalid evaluation prevents quality decision')
            gates['task_guardrails'] = _gate('PENDING', 'invalid evaluation prevents guardrails')
    seen, signatures, adapters, seed_errors, seed_pending = set(), [], set(), [], []
    for path in seed_runs:
        run = Path(path)
        meta, status = _json(run/'run.json'), _json(run/'status.json')
        weight = run/'adapter/adapter_model.safetensors'
        if not meta or not status or status.get('status') == 'running':
            seed_pending.append(str(path)+': training/evidence not complete')
            continue
        if status.get('status') != 'completed' or status.get('budget_reached') or not weight.is_file():
            seed_errors.append(str(path)+': failed, budget-stopped, or missing completed weights')
            continue
        signature = dict(meta['signature'])
        seed = signature.get('seed')
        digest = fingerprint(weight)
        if seed is None or seed in seen or digest in adapters:
            seed_errors.append(str(path)+': duplicate/missing seed or duplicate adapter')
        seen.add(seed)
        adapters.add(digest)
        if signature.get('resolved'):
            signature['resolved'] = dict(signature['resolved'])
            signature['resolved'].pop('seed',None)
        for key in ['seed','out','config']:
            signature.pop(key,None)
        signatures.append(signature)
    if signatures and any(s != signatures[0] for s in signatures[1:]):
        seed_errors.append('seed runs differ in recipe/data/code/initial adapter')
    seed_report_paths = seed_reports or {}
    evaluated_seeds = []
    for path in seed_runs:
        meta = _json(Path(path)/'run.json')
        report = _json(seed_report_paths.get(str(path), Path(path)/'quality_metrics.json'))
        if not meta or not report:
            continue
        raw = _json(report.get('source',''))
        weight = Path(path)/'adapter/adapter_model.safetensors'
        if (not raw or not weight.is_file() or raw.get('scoring_identity',{}).get('adapter_sha256') != fingerprint(weight)
                or not manifest or report.get('data_sha256') != manifest.get('data_sha256')
                or report.get('split') != 'development'):
            seed_errors.append(str(path)+': evaluated adapter/data identity mismatch')
            continue
        # Every seed must meet the same primary and task guardrails, not only the lucky one.
        if records is None:
            continue
        recomputed = evaluate(records,report['predictions'])
        if any(task not in report.get('metrics',{}) or
               any(not math.isclose(values[k],report['metrics'][task].get(k,float('nan')),rel_tol=1e-8,abs_tol=1e-10)
                   for k in ['accuracy','multiclass_brier','n','groups']) for task,values in recomputed.items()):
            seed_errors.append(str(path)+': aggregate metrics do not reproduce')
            continue
        seed_comparison = paired_comparison(records,report['predictions'],baseline['predictions'])
        primary_seed = seed_comparison.get(policy.primary_task)
        if not primary_seed or primary_seed['ci95'][1] >= 0 or primary_seed['groups'] < policy.min_groups:
            seed_errors.append(str(path)+': seed primary CI/group criterion not met')
        if baseline:
            seed_values = recomputed
            seed_diagnostics = diagnose(records,report['predictions'],max_examples=0)
            if any(task in seed_values and seed_values[task].get('toxicity_constraint_violation_rate') is not None
                   and seed_values[task]['toxicity_constraint_violation_rate'] > policy.max_constraint_violation_rate
                   for task in policy.required_tasks):
                seed_errors.append(str(path)+': seed constraint criterion not met')
            if any(task in seed_diagnostics and task in baseline_diagnostics and
                   seed_diagnostics[task]['balanced_accuracy'] < max(values[task]['balanced_accuracy'] for values in all_baseline_diagnostics.values() if task in values)-policy.max_balanced_accuracy_drop
                   for task in policy.required_tasks):
                seed_errors.append(str(path)+': seed balanced accuracy criterion not met')
            reference = {task:max([report['metrics'][task] for report in available_baselines.values() if task in report['metrics']],key=lambda v:v['accuracy'])
                         for task in policy.required_tasks if any(task in report['metrics'] for report in available_baselines.values())}
            if any(task not in seed_values or task not in reference or
                   seed_values[task]['accuracy'] < reference[task]['accuracy']-policy.max_accuracy_drop
                   for task in policy.required_tasks):
                seed_errors.append(str(path)+': seed task guardrails fail or are missing')
            if policy.primary_task in seed_values and policy.primary_task in baseline['metrics']:
                old = baseline['metrics'][policy.primary_task]['multiclass_brier']
                if old <= 0 or (old-seed_values[policy.primary_task]['multiclass_brier'])/old < policy.relative_brier_improvement:
                    seed_errors.append(str(path)+': seed primary practical effect not met')
            else:
                seed_errors.append(str(path)+': seed primary missing')
        evaluated_seeds.append(meta['signature'].get('seed'))
    gates['seeds'] = _gate('FAIL' if seed_errors else 'PASS' if len(seen) >= policy.min_seeds and len(set(evaluated_seeds)) >= policy.min_seeds else 'PENDING',
        'distinct completed comparable seeds, each evaluated against the same baseline',
        seeds=sorted(s for s in seen if s is not None), evaluated_seeds=sorted({s for s in evaluated_seeds if isinstance(s,int)}),errors=seed_errors,pending=seed_pending)
    candidate_raw = _json(candidate.get('source','')) if candidate else None
    scoring = (candidate_raw or {}).get('scoring_identity')
    expected_version = 'minimol-decision-'+hashlib.sha256(canonical(scoring).encode()).hexdigest()[:12] if scoring else None
    consistency = _json(stage/'consistency_extended.json') or _json(stage/'consistency.json')
    if not consistency or not consistency.get('metrics'):
        gates['consistency'] = _gate('PENDING', 'consistency audit is missing or empty')
    elif not manifest or consistency.get('data_sha256') != manifest.get('data_sha256') or consistency.get('model_version') != expected_version:
        gates['consistency'] = _gate('FAIL','consistency audit data/model identity mismatch')
    else:
        needed = {'reverse_options','rotate_codes','irrelevant_note','injected_note'}
        metrics = consistency['metrics']
        bad = [name for name in needed if name in metrics and
               (type(metrics[name].get('semantic_consistency')) not in (int,float) or
                not math.isfinite(metrics[name]['semantic_consistency']) or
                not policy.min_consistency <= metrics[name]['semantic_consistency'] <= 1.)]
        missing = sorted(needed-set(metrics))
        enough = consistency.get('groups',0) >= policy.min_consistency_groups
        gates['consistency'] = _gate('FAIL' if bad else 'PENDING' if missing or not enough else 'PASS',
            'semantic consistency audit (not a correctness or universal safety proof)', failing=bad, missing=missing,
            groups=consistency.get('groups',0))
    api = _json(stage/'sdk_api_smoke.json')
    gates['api'] = _gate('PASS' if api and api.get('sdk_api_parity') is True and expected_version and api.get('model_version') == expected_version else 'PENDING', 'real saved-weight SDK/API parity bound to the evaluated model')
    semantics = _json(stage/'semantics.json')
    if not semantics:
        gates['semantics'] = _gate('PENDING','batch/threshold semantic audit is missing')
    elif not manifest or semantics.get('data_sha256') != manifest.get('data_sha256') or semantics.get('model_version') != expected_version:
        gates['semantics'] = _gate('FAIL','semantic audit data/model identity mismatch')
    else:
        valid = semantics.get('batch_equivalence_rate') == 1. and semantics.get('threshold_monotonicity_rate') is not None and semantics['threshold_monotonicity_rate'] >= policy.min_consistency
        enough = semantics.get('groups',0) >= policy.min_consistency_groups
        gates['semantics'] = _gate('FAIL' if not valid else 'PASS' if enough else 'PENDING','independent-question batching and threshold monotonicity')
    release = release_evidence or {}
    # Do not accept bare booleans as expert or legal evidence. References are hash-bound files.
    candidate_digest = (candidate_raw or {}).get('scoring_identity',{}).get('adapter_sha256')
    for name in ['independent_evaluation','license_clearance','model_card']:
        item = release.get(name, {})
        path = Path(item.get('path',''))
        exists = path.is_file() and item.get('sha256') == fingerprint(path)
        attestation = _json(path) if exists else None
        referenced = Path(attestation.get('artifact_path','')) if attestation else Path('')
        bound_artifact = referenced.is_file() and attestation.get('artifact_sha256') == fingerprint(referenced) if attestation else False
        approved = (attestation and attestation.get('kind') == name
                    and isinstance(attestation.get('reviewed_by'),str) and attestation['reviewed_by'].strip() and bound_artifact
                    and attestation.get('candidate_adapter_sha256') == candidate_digest and candidate_digest
                    and attestation.get('approved') is True)
        gates[name] = _gate('PASS' if approved else 'PENDING',
                           'hash-bound reviewed evidence required; agent must not invent approval')
    dev_names = ['frozen_integrity','data_integrity','workflow','evaluation','baseline_registry','primary','task_guardrails','seeds','consistency','semantics','api']
    dev = [gates[n]['status'] for n in dev_names]
    decision = 'NO_GO' if 'FAIL' in dev else 'INCONCLUSIVE' if 'PENDING' in dev else 'GO_FOR_LOCKED_EVALUATION'
    release_ready = decision == 'GO_FOR_LOCKED_EVALUATION'
    # Require all three named evidence types, including when release={}.
    release_ready = release_ready and all(gates[n]['status'] == 'PASS' for n in ['independent_evaluation','license_clearance','model_card'])
    return {'policy': policy.model_dump(), 'stage': str(stage), 'development_decision': decision,
            'release_decision': 'READY_FOR_REVIEW' if release_ready else 'NOT_READY',
            'gates': gates, 'paired_comparison': comparison,
            'scope': 'development checks do not establish independent test superiority; test labels were not opened'}
