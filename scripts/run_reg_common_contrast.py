#!/usr/bin/env python3
"""Freeze and execute one intact-pretraining candidate with inherited compute only."""
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

PARENT = Path('artifacts/reg_failure_audit_v1')
OUT = Path('artifacts/reg_common_contrast_v1')
SOURCES = ['src/minimol/models/reg_common_contrast.py', 'src/minimol/training/reg_common_contrast_engine.py',
    'scripts/train_reg_common_contrast.py', 'scripts/evaluate_reg_common_contrast.py',
    'scripts/admit_reg_common_contrast.py', 'scripts/run_reg_common_contrast.py',
    'tests/unit/test_reg_common_contrast.py', 'docs/Reg_Recovery_Research.md',
    'artifacts/reg_expanded_v1/run/training_result.json', 'artifacts/reg_expanded_v1/comparison.json',
    'artifacts/reg_failure_audit_v1/report.json', 'artifacts/reg_common_contrast_preflight_v1/cpu.json']


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'source_snapshot.json').exists():
        raise ValueError('common/contrast experiment already exists')
    tick = time.monotonic()
    parent, state = verify_receipts(PARENT)
    if state['status'] != 'completed':
        raise ValueError('completed diagnostic required')
    hashes = {p: sha256_file(p) for p in SOURCES}
    inputs = dict(parent.input_hashes) | hashes
    for p in [PARENT/'execution_plan.json', PARENT/'execution/status.json']:
        inputs[str(p)] = sha256_file(p)
    remaining = parent.max_wall_seconds-state['elapsed_seconds']-(time.monotonic()-tick)
    atomic_json(OUT/'source_snapshot.json', hashes)
    if remaining < 1000:
        atomic_json(OUT/'status.json', {'status': 'NO_GO', 'reason': 'insufficient inherited time'})
        return
    base = ['.venv/bin/python', 'scripts/train_reg_common_contrast.py', '--out', str(OUT/'run')]
    plan = {'version': 2, 'gpu': '0', 'journal_dir': str(OUT/'execution'), 'input_hashes': inputs,
        'max_wall_seconds': remaining, 'jobs': [
            {'name': 'profile', 'argv': base+['--stop-after-epochs', '1'], 'timeout_seconds': 240,
             'expected_outputs': [str(OUT/'run/rung_1.json')]},
            {'name': 'admission', 'argv': ['.venv/bin/python', 'scripts/admit_reg_common_contrast.py', '--stage', str(OUT)],
             'timeout_seconds': 30, 'expected_outputs': [str(OUT/'admission.json')]},
            {'name': 'full_fit', 'argv': base+['--resume'], 'timeout_seconds': 2400,
             'expected_outputs': [str(OUT/'run/training_result.json')]},
            {'name': 'comparison', 'argv': ['.venv/bin/python', 'scripts/evaluate_reg_common_contrast.py', '--stage', str(OUT)],
             'timeout_seconds': 240, 'expected_outputs': [str(OUT/'comparison.json')]},
        ]}
    StagePlan.model_validate(plan)
    atomic_json(OUT/'execution_plan.json', plan)
    atomic_json(OUT/'experiment.json', {'parameters': 3901280, 'preserved_Basset_shared_parameters': 3567900,
        'epochs_budget': 32, 'patience': 5, 'true_batch': 256, 'seed': 11,
        'recipe': 'L1KL, full600 RC, headLR1e-3/sharedLR1e-4, first-epoch warmup, cosine32',
        'reference_validation_mae': .4091935960524908, 'remaining_inherited_seconds': remaining,
        'budget_reset': False, 'test_used_for_selection': False})
    atomic_json(OUT/'status.json', {'status': 'running', 'pid': os.getpid(), 'budget_reset': False})
    run_stage(OUT/'execution_plan.json')
    result = json.loads((OUT/'comparison.json').read_text())
    atomic_json(OUT/'status.json', {'status': result['status'], 'budget_reset': False})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        admission = OUT/'admission.json'
        no_go = admission.exists() and json.loads(admission.read_text()).get('status') == 'NO_GO'
        atomic_json(OUT/'status.json', {'status': 'NO_GO' if no_go else 'failed', 'error': repr(exc)})
        raise
