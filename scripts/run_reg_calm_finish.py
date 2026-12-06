#!/usr/bin/env python3
"""A fixed two-epoch low-amplitude cooldown within the remaining original allowance."""
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

PARENT = Path('artifacts/reg_cycle_finish_v1')
OUT = Path('artifacts/reg_calm_finish_v1')
SOURCES = ['src/minimol/training/reg_calm_finish.py', 'scripts/train_reg_calm_finish.py',
    'scripts/evaluate_reg_calm_finish.py', 'scripts/run_reg_calm_finish.py',
    'tests/unit/test_reg_calm_finish.py', 'docs/Reg_Calm_Finish.md',
    'artifacts/reg_cycle_finish_v1/run/checkpoint_cycle.pt', 'artifacts/reg_cycle_finish_v1/run/training_result.json']


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'source_snapshot.json').exists():
        raise ValueError('cooldown already initialized')
    tick = time.monotonic()
    parent, state = verify_receipts(PARENT)
    if state['status'] != 'completed':
        raise ValueError('completed endpoint probe required')
    hashes = {p: sha256_file(p) for p in SOURCES}
    inputs = dict(parent.input_hashes) | hashes
    for p in [PARENT/'execution_plan.json', PARENT/'execution/status.json']:
        inputs[str(p)] = sha256_file(p)
    profile = json.loads(Path('artifacts/reg_recipe_reproduction_v1/run/rung_1.json').read_text())
    projected = 2*profile['fit_seconds']*1.1+20
    remaining = parent.max_wall_seconds-state['elapsed_seconds']-(time.monotonic()-tick)
    atomic_json(OUT/'source_snapshot.json', hashes)
    admission = {'status': 'PASS' if projected <= 420 and projected+90 <= remaining else 'NO_GO',
        'projected_cooldown_seconds': projected, 'remaining_inherited_seconds': remaining,
        'budget_reset': False, 'epochs': 2, 'max_lr': .0003, 'moments_preserved': True}
    atomic_json(OUT/'admission.json', admission)
    if admission['status'] != 'PASS':
        atomic_json(OUT/'status.json', admission)
        return
    plan = {'version': 2, 'gpu': '0', 'journal_dir': str(OUT/'execution'), 'input_hashes': inputs,
        'max_wall_seconds': remaining, 'jobs': [
            {'name': 'calm_finish', 'argv': ['.venv/bin/python', 'scripts/train_reg_calm_finish.py', '--out', str(OUT/'run')],
             'timeout_seconds': 420, 'expected_outputs': [str(OUT/'run/training_result.json')]},
            {'name': 'comparison', 'argv': ['.venv/bin/python', 'scripts/evaluate_reg_calm_finish.py', '--stage', str(OUT)],
             'timeout_seconds': 80, 'expected_outputs': [str(OUT/'comparison.json')]},
        ]}
    StagePlan.model_validate(plan)
    atomic_json(OUT/'execution_plan.json', plan)
    atomic_json(OUT/'status.json', {'status': 'running', 'pid': os.getpid(), 'budget_reset': False})
    run_stage(OUT/'execution_plan.json')
    result = json.loads((OUT/'comparison.json').read_text())
    atomic_json(OUT/'status.json', {'status': result['status'], 'budget_reset': False})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        atomic_json(OUT/'status.json', {'status': 'failed', 'error': repr(exc)})
        raise
