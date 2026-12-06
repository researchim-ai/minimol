#!/usr/bin/env python3
"""A single predeclared low-LR endpoint probe from the validation-selected checkpoint."""
import json
import os
import time
from pathlib import Path

import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.reg_cycle_finish import next_cycle_end

PARENT = Path('artifacts/reg_recipe_reproduction_rung6_v1')
OUT = Path('artifacts/reg_cycle_finish_v1')
SOURCES = ['src/minimol/training/reg_cycle_finish.py', 'scripts/finish_reg_author_cycle.py',
    'scripts/evaluate_reg_cycle_finish.py', 'scripts/run_reg_cycle_finish.py',
    'tests/unit/test_reg_cycle_finish.py', 'docs/Reg_Cycle_End_Diagnostic.md',
    'artifacts/reg_recipe_reproduction_rung6_v1/run/checkpoint_best.pt',
    'artifacts/reg_recipe_reproduction_rung6_v1/report.json',
    'artifacts/reg_recipe_reproduction_rung6_v1/run/history.jsonl']


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'source_snapshot.json').exists():
        raise ValueError('endpoint probe already initialized')
    tick = time.monotonic()
    parent, state = verify_receipts(PARENT)
    if state['status'] != 'completed':
        raise ValueError('completed reproduction diagnostic required')
    hashes = {p: sha256_file(p) for p in SOURCES}
    inputs = dict(parent.input_hashes) | hashes
    for p in [PARENT/'execution_plan.json', PARENT/'execution/status.json']:
        inputs[str(p)] = sha256_file(p)
    blob = torch.load(PARENT/'run/checkpoint_best.pt', map_location='cpu', weights_only=False)
    group = blob['optimizer_state']['param_groups'][0]
    source_step = group['author_step']
    target = next_cycle_end(source_step, group['author_period'])
    profile = json.loads(Path('artifacts/reg_recipe_reproduction_v1/run/rung_1.json').read_text())
    projected = (target-source_step)*profile['fit_seconds']/profile['optimizer_updates']*1.3+60
    remaining = parent.max_wall_seconds-state['elapsed_seconds']-(time.monotonic()-tick)
    atomic_json(OUT/'source_snapshot.json', hashes)
    admission = {'status': 'PASS' if projected <= 400 and projected+150 <= remaining else 'NO_GO',
        'source_step': source_step, 'target_step': target, 'extra_updates': target-source_step,
        'projected_probe_seconds': projected, 'remaining_inherited_seconds': remaining, 'budget_reset': False}
    atomic_json(OUT/'admission.json', admission)
    if admission['status'] != 'PASS':
        atomic_json(OUT/'status.json', admission)
        return
    plan = {'version': 2, 'gpu': '0', 'journal_dir': str(OUT/'execution'), 'input_hashes': inputs,
        'max_wall_seconds': remaining, 'jobs': [
            {'name': 'cycle_finish', 'argv': ['.venv/bin/python', 'scripts/finish_reg_author_cycle.py', '--out', str(OUT/'run')],
             'timeout_seconds': 400, 'expected_outputs': [str(OUT/'run/training_result.json')]},
            {'name': 'comparison', 'argv': ['.venv/bin/python', 'scripts/evaluate_reg_cycle_finish.py', '--stage', str(OUT)],
             'timeout_seconds': 120, 'expected_outputs': [str(OUT/'comparison.json')]},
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
