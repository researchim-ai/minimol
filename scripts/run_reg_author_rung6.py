#!/usr/bin/env python3
"""A smaller bounded continuation after the original eight-epoch gate said NO_GO."""
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

PARENT = Path('artifacts/reg_recipe_reproduction_v1')
OUT = Path('artifacts/reg_recipe_reproduction_rung6_v1')
SOURCES = ['scripts/run_reg_author_rung6.py', 'scripts/clone_reg_recipe_checkpoint.py',
    'scripts/report_reg_author_rung6.py', 'tests/unit/test_reg_recipe_clone.py',
    'docs/Reg_Author_Recipe_Rung6.md', 'artifacts/reg_recipe_reproduction_v1/run/checkpoint_last.pt',
    'artifacts/reg_recipe_reproduction_v1/run/checkpoint_best.pt',
    'artifacts/reg_recipe_reproduction_v1/run/rung_1.json', 'artifacts/reg_recipe_reproduction_v1/admission.json']


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'source_snapshot.json').exists():
        raise ValueError('rung6 already initialized')
    tick = time.monotonic()
    parent, state = verify_receipts(PARENT)
    failed_admission = json.loads((PARENT/'admission.json').read_text())
    r = json.loads((PARENT/'run/rung_1.json').read_text())
    if failed_admission['status'] != 'NO_GO' or r['epoch_completed'] != 1:
        raise ValueError('expected completed first epoch and failed eight-epoch gate')
    hashes = {p: sha256_file(p) for p in SOURCES}
    inputs = dict(parent.input_hashes) | hashes
    for p in [PARENT/'execution_plan.json', PARENT/'execution/status.json']:
        inputs[str(p)] = sha256_file(p)
    remaining = parent.max_wall_seconds-state['elapsed_seconds']-(time.monotonic()-tick)
    projected = r['fit_seconds']*5*1.2+30
    atomic_json(OUT/'source_snapshot.json', hashes)
    admission = {'status': 'PASS' if projected <= 1100 and projected+90 <= remaining else 'NO_GO',
        'projected_remaining_fit_seconds': projected, 'remaining_inherited_seconds': remaining,
        'previous_stop_target': 8, 'new_stop_target': 6, 'declared_horizon_unchanged': 64,
        'previous_NO_GO_preserved': True, 'budget_reset': False}
    atomic_json(OUT/'admission.json', admission)
    if admission['status'] != 'PASS':
        atomic_json(OUT/'status.json', admission)
        return
    plan = {'version': 2, 'gpu': '0', 'journal_dir': str(OUT/'execution'), 'input_hashes': inputs,
        'max_wall_seconds': remaining, 'jobs': [
            {'name': 'clone', 'argv': ['.venv/bin/python', 'scripts/clone_reg_recipe_checkpoint.py',
             '--source', str(PARENT/'run'), '--destination', str(OUT/'run')], 'timeout_seconds': 30,
             'expected_outputs': [str(OUT/'clone_receipt.json')]},
            {'name': 'diagnostic', 'argv': ['.venv/bin/python', 'scripts/train_reg_author_reproduction.py',
             '--out', str(OUT/'run'), '--stop-after-epochs', '6', '--resume'], 'timeout_seconds': 1100,
             'expected_outputs': [str(OUT/'run/rung_6.json')]},
            {'name': 'report', 'argv': ['.venv/bin/python', 'scripts/report_reg_author_rung6.py'], 'timeout_seconds': 30,
             'expected_outputs': [str(OUT/'report.json')]},
        ]}
    StagePlan.model_validate(plan)
    atomic_json(OUT/'execution_plan.json', plan)
    atomic_json(OUT/'status.json', {'status': 'running', 'pid': os.getpid(), 'budget_reset': False})
    run_stage(OUT/'execution_plan.json')
    atomic_json(OUT/'status.json', {'status': 'completed_diagnostic', 'budget_reset': False})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        atomic_json(OUT/'status.json', {'status': 'failed', 'error': repr(exc)})
        raise
