#!/usr/bin/env python3
"""A new, explicit four-hour ExpandedReg tuning study; previous R2 ledger preserved."""
import json
import os
import time
from pathlib import Path

import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.expanded_hpo import validate_study
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

OUT = Path('artifacts/expanded_hpo_v1')
CONFIG = Path('configs/evaluation/expanded_hpo_v1.json')
SOURCES = ['configs/evaluation/expanded_hpo_v1.json', 'src/minimol/training/reg_expanded_tuning.py',
    'src/minimol/evaluation/expanded_hpo.py', 'scripts/train_expanded_trial.py',
    'scripts/select_expanded_trial.py', 'scripts/gate_expanded_hpo.py', 'scripts/evaluate_expanded_hpo.py',
    'scripts/admit_expanded_hpo_job.py', 'scripts/run_expanded_hpo.py',
    'tests/unit/test_expanded_hpo.py', 'docs/ExpandedReg_Hyperparameter_Study.md']


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'source_snapshot.json').exists():
        raise ValueError('ExpandedReg tuning study already exists')
    config = validate_study(json.loads(CONFIG.read_text()))
    old_plan, old_state = verify_receipts('artifacts/reg_calm_finish_v1')
    if old_state['status'] != 'completed':
        raise ValueError('previous GPU stage must finish first')
    _, reference_state = verify_receipts(config['reference_stage'])
    if reference_state['status'] != 'completed':
        raise ValueError('historical control incomplete')
    reference = Path(config['reference_stage'])/'run'
    r = json.loads((reference/'training_result.json').read_text())
    if r['best_validation_mae'] != config['reference_validation_mae']:
        raise ValueError('historical validation control changed')
    blob = torch.load(reference/'checkpoint_best.pt', map_location='cpu', weights_only=False)
    m = blob['metadata']
    base = config['base']
    for key, actual in {'seed': m['seed'], 'epochs': m['epochs_budget'], 'patience': m['patience'],
        'learning_rate': m['learning_rate'], 'inherited_lr_multiplier': m['inherited_learning_rate_multiplier'],
        'ema_decay': m['ema_decay']}.items():
        if base[key] != actual:
            raise ValueError('historical base differs: '+key)
    if any(g['weight_decay'] != base['weight_decay'] for g in blob['training_state']['plan']['optimizer_options']):
        raise ValueError('historical weight decay differs')
    if sha256_file(config['initialization']) != m['initial_checkpoint_sha256']:
        raise ValueError('initialization differs from historical control')
    hashes = {p: sha256_file(p) for p in SOURCES}
    inputs = dict(old_plan.input_hashes) | hashes
    for p in [Path('artifacts/reg_calm_finish_v1/execution_plan.json'),
              Path('artifacts/reg_calm_finish_v1/execution/status.json'),
              reference/'checkpoint_best.pt', reference/'training_result.json', reference/'rung_1.json',
              Path(config['initialization'])]:
        inputs[str(p)] = sha256_file(p)
    atomic_json(OUT/'source_snapshot.json', hashes)
    atomic_json(OUT/'budget_ledger.json', {'study_cap_seconds': config['max_wall_seconds'],
        'allocation_reason': 'new user request to tune ExpandedReg hyperparameters',
        'previous_stage_remaining_seconds': old_plan.max_wall_seconds-old_state['elapsed_seconds'],
        'previous_budget_reset': False, 'new_separate_study': True,
        'gpu': '0', 'previous_expenses_preserved': True, 'created_unix': time.time()})
    jobs = []
    for trial in config['trials']:
        name = trial['name']
        jobs += [
            {'name': f'admit_{name}', 'argv': ['.venv/bin/python', 'scripts/admit_expanded_hpo_job.py',
             '--stage', str(OUT), '--job', name], 'timeout_seconds': 30,
             'expected_outputs': [str(OUT/f'admit_{name}.json')]},
            {'name': name, 'argv': ['.venv/bin/python', 'scripts/train_expanded_trial.py',
             '--trial', name, '--out', str(OUT/'trials'/name)], 'timeout_seconds': 3500,
             'expected_outputs': [str(OUT/'trials'/name/'training_result.json'), str(OUT/'trials'/name/'trial_ema.pt')]},
        ]
    jobs += [
        {'name': 'selection', 'argv': ['.venv/bin/python', 'scripts/select_expanded_trial.py', '--stage', str(OUT)],
         'timeout_seconds': 30, 'expected_outputs': [str(OUT/'selection.json')]},
        {'name': 'admit_confirmation', 'argv': ['.venv/bin/python', 'scripts/admit_expanded_hpo_job.py',
         '--stage', str(OUT), '--job', 'confirmation'], 'timeout_seconds': 30,
         'expected_outputs': [str(OUT/'admit_confirmation.json')]},
        {'name': 'confirmation', 'argv': ['.venv/bin/python', 'scripts/train_expanded_trial.py',
         '--trial', 'confirmation', '--selection', str(OUT/'selection.json'), '--out', str(OUT/'confirmation')],
         'timeout_seconds': 3500, 'expected_outputs': [str(OUT/'confirmation/training_result.json')]},
        {'name': 'final_gate', 'argv': ['.venv/bin/python', 'scripts/gate_expanded_hpo.py', '--stage', str(OUT)],
         'timeout_seconds': 30, 'expected_outputs': [str(OUT/'run/training_result.json')]},
        {'name': 'comparison', 'argv': ['.venv/bin/python', 'scripts/evaluate_expanded_hpo.py', '--stage', str(OUT)],
         'timeout_seconds': 180, 'expected_outputs': [str(OUT/'comparison.json')]},
    ]
    plan = {'version': 2, 'gpu': '0', 'max_wall_seconds': config['max_wall_seconds'],
        'journal_dir': str(OUT/'execution'), 'input_hashes': inputs, 'jobs': jobs}
    StagePlan.model_validate(plan)
    atomic_json(OUT/'execution_plan.json', plan)
    atomic_json(OUT/'status.json', {'status': 'running', 'pid': os.getpid(), 'study': config['study']})
    run_stage(OUT/'execution_plan.json')
    comparison = json.loads((OUT/'comparison.json').read_text())
    atomic_json(OUT/'status.json', {'status': comparison['status'], 'study': config['study']})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        atomic_json(OUT/'status.json', {'status': 'failed', 'error': repr(exc)})
        raise
