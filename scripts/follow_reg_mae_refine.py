#!/usr/bin/env python3
"""Queue compact MAE refinement after the already-frozen measured-edit experiment."""
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

PARENT = Path('artifacts/satmut_edits_v1')
OUT = Path('artifacts/reg_mae_refine_v1')
SOURCES = ['src/minimol/training/reg_mae_refine.py', 'scripts/train_reg_mae_refine.py',
    'scripts/evaluate_reg_mae_refine.py', 'scripts/admit_reg_mae_refine.py', 'scripts/follow_reg_mae_refine.py',
    'tests/unit/test_reg_mae_refine.py', 'docs/Reg_MAE_Refinement.md',
    'artifacts/reg_full_author_v1/run/checkpoint_best.pt',
    'artifacts/reg_full_author_v1/run/training_result.json',
    'artifacts/reg_full_author_v1/test_comparison/result.json',
    'artifacts/reg_full_author_v1/test_comparison/malinois.npz',
    'data/processed/malinois_full_author_v1/manifest.json']


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'start_token': fields[19],
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                'state': fields[0]}
    except FileNotFoundError:
        return None


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'source_snapshot.json').exists():
        raise ValueError('refinement queue already initialized')
    hashes = {p: sha256_file(p) for p in SOURCES}
    atomic_json(OUT/'source_snapshot.json', hashes)
    parent = json.loads((PARENT/'coordinator_process.json').read_text())
    identity = process_identity(parent['pid'])
    atomic_json(OUT/'status.json', {'status': 'waiting_for_measured_edits', 'budget_reset': False})
    started = time.monotonic()
    while True:
        s = json.loads((PARENT/'status.json').read_text())
        if s['status'] in {'completed', 'NO_GO'}:
            break
        now = process_identity(parent['pid'])
        if (s['status'] in {'failed', 'NOT_RUN'} or now is None or identity is None
                or now['state'] == 'Z' or any(now[k] != identity[k] for k in ['pid', 'start_token', 'boot_id'])
                or time.monotonic()-started > 13000):
            atomic_json(OUT/'status.json', {'status': 'NOT_RUN', 'reason': 'parent failed or bounded wait expired'})
            return
        time.sleep(15)
    if not (PARENT/'execution_plan.json').exists():
        atomic_json(OUT/'status.json', {'status': 'NOT_RUN', 'reason': 'no inherited executed allowance'})
        return
    tick = time.monotonic()
    original, state = verify_receipts(PARENT)
    if any(sha256_file(p) != h for p, h in hashes.items()):
        raise ValueError('refinement sources changed while waiting')
    inputs = dict(original.input_hashes) | hashes
    for p in [PARENT/'execution_plan.json', PARENT/'execution/status.json', PARENT/'status.json']:
        inputs[str(p)] = sha256_file(p)
    remaining = original.max_wall_seconds-state['elapsed_seconds']-(time.monotonic()-tick)
    if remaining < 900:
        atomic_json(OUT/'status.json', {'status': 'NO_GO', 'reason': 'insufficient inherited refinement reserve',
                    'remaining_seconds': remaining, 'budget_reset': False})
        return
    base = ['.venv/bin/python', 'scripts/train_reg_mae_refine.py', '--out', str(OUT/'run')]
    jobs = [
        {'name': 'profile', 'argv': base+['--stop-after-epochs', '1'], 'timeout_seconds': 300,
         'expected_outputs': [str(OUT/'run/rung_1.json')]},
        {'name': 'admission', 'argv': ['.venv/bin/python', 'scripts/admit_reg_mae_refine.py', '--stage', str(OUT)],
         'timeout_seconds': 30, 'expected_outputs': [str(OUT/'admission.json')]},
        {'name': 'full_fit', 'argv': base+['--resume'], 'timeout_seconds': 1200,
         'expected_outputs': [str(OUT/'run/training_result.json')]},
        {'name': 'comparison', 'argv': ['.venv/bin/python', 'scripts/evaluate_reg_mae_refine.py', '--stage', str(OUT)],
         'timeout_seconds': 240, 'expected_outputs': [str(OUT/'comparison.json')]},
    ]
    plan = {'version': 2, 'gpu': '0', 'journal_dir': str(OUT/'execution'), 'input_hashes': inputs,
            'max_wall_seconds': remaining, 'jobs': jobs}
    StagePlan.model_validate(plan)
    atomic_json(OUT/'execution_plan.json', plan)
    atomic_json(OUT/'experiment.json', {'seed': 11, 'epochs_budget': 6, 'patience': 3,
        'recipe': 'full_train_raw_MAE_lr3e-5_EMA.999', 'deployment_parameters': 915375,
        'initialization': 'completed full-author best epoch18',
        'parent_elapsed_seconds': state['elapsed_seconds'], 'remaining_inherited_seconds': remaining,
        'budget_reset': False, 'overlapping_wait_in_parent_elapsed': True,
        'test_used_for_selection': False, 'validation_promotion_relative_gain_minimum': .005,
        'release_decision': 'NOT_READY'})
    atomic_json(OUT/'status.json', {'status': 'running', 'pid': os.getpid(), 'budget_reset': False})
    result = run_stage(OUT/'execution_plan.json')
    comparison = json.loads((OUT/'comparison.json').read_text())
    atomic_json(OUT/'status.json', {'status': comparison.get('status', result['status']), 'budget_reset': False})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        admission = OUT/'admission.json'
        no_go = admission.exists() and json.loads(admission.read_text()).get('status') == 'NO_GO'
        atomic_json(OUT/'status.json', {'status': 'NO_GO' if no_go else 'failed', 'error': repr(exc)})
        raise
