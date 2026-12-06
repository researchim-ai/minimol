#!/usr/bin/env python3
"""Run a bounded full-author experiment with a warm-started multiscale expanded encoder."""
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

PARENT = Path('artifacts/reg_mae_refine_v1')
OUT = Path('artifacts/reg_expanded_v1')
SOURCES = ['src/minimol/models/reg_expanded.py', 'src/minimol/training/reg_expanded_engine.py',
    'scripts/train_reg_expanded.py', 'scripts/evaluate_reg_expanded.py', 'scripts/admit_reg_expanded.py',
    'scripts/follow_reg_expanded.py', 'tests/unit/test_reg_expanded.py', 'docs/Reg_Expanded_Encoder.md',
    'artifacts/reg_mae_refine_v1/run/candidate.pt', 'artifacts/reg_mae_refine_v1/run/training_result.json',
    'artifacts/reg_mae_refine_v1/comparison.json']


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
        raise ValueError('expansion queue already initialized')
    hashes = {p: sha256_file(p) for p in SOURCES}
    atomic_json(OUT/'source_snapshot.json', hashes)
    parent = json.loads((PARENT/'coordinator_process.json').read_text())
    identity = process_identity(parent['pid'])
    atomic_json(OUT/'status.json', {'status': 'waiting_for_MAE_refinement', 'budget_reset': False})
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
    trained = json.loads((PARENT/'run/training_result.json').read_text())
    if (trained.get('promotion') != 'PASS'
            or sha256_file(PARENT/'run/candidate.pt') != trained['candidate_sha256']):
        raise ValueError('promoted compact parent checkpoint identity failed')
    if any(sha256_file(p) != h for p, h in hashes.items()):
        raise ValueError('expansion sources changed while waiting')
    inputs = dict(original.input_hashes) | hashes
    for p in [PARENT/'execution_plan.json', PARENT/'execution/status.json', PARENT/'status.json']:
        inputs[str(p)] = sha256_file(p)
    remaining = original.max_wall_seconds-state['elapsed_seconds']-(time.monotonic()-tick)
    if remaining < 1500:
        atomic_json(OUT/'status.json', {'status': 'NO_GO', 'reason': 'insufficient inherited expansion reserve',
                    'remaining_seconds': remaining, 'budget_reset': False})
        return
    base = ['.venv/bin/python', 'scripts/train_reg_expanded.py', '--out', str(OUT/'run')]
    jobs = [
        {'name': 'profile', 'argv': base+['--stop-after-epochs', '1'], 'timeout_seconds': 600,
         'expected_outputs': [str(OUT/'run/rung_1.json')]},
        {'name': 'admission', 'argv': ['.venv/bin/python', 'scripts/admit_reg_expanded.py', '--stage', str(OUT)],
         'timeout_seconds': 30, 'expected_outputs': [str(OUT/'admission.json')]},
        {'name': 'full_fit', 'argv': base+['--resume'], 'timeout_seconds': 5400,
         'expected_outputs': [str(OUT/'run/training_result.json')]},
        {'name': 'comparison', 'argv': ['.venv/bin/python', 'scripts/evaluate_reg_expanded.py', '--stage', str(OUT)],
         'timeout_seconds': 240, 'expected_outputs': [str(OUT/'comparison.json')]},
    ]
    plan = {'version': 2, 'gpu': '0', 'journal_dir': str(OUT/'execution'), 'input_hashes': inputs,
            'max_wall_seconds': remaining, 'jobs': jobs}
    StagePlan.model_validate(plan)
    atomic_json(OUT/'execution_plan.json', plan)
    atomic_json(OUT/'experiment.json', {'seed': 11, 'epochs_budget': 16, 'patience': 5,
        'recipe': 'multiscale_expansion_raw_MAE_EMA.999', 'deployment_parameters': 1762671,
        'initialization': 'completed compact MAE-refined candidate, exact zero-expansion initial function',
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
