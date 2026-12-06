#!/usr/bin/env python3
"""Queue the measured second-source experiment after the full Malinois comparison."""
import json
import os
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

PARENT = Path('artifacts/reg_full_author_v1')
OUT = Path('artifacts/lentimpra_context_v1')
SOURCES = ['scripts/follow_lentimpra_context.py', 'scripts/train_reg_context.py',
           'scripts/admit_lentimpra_context.py', 'src/minimol/models/reg_context.py',
           'src/minimol/training/reg_context_engine.py', 'src/minimol/data/lentimpra.py',
           'configs/data/lentimpra_agarwal2025.json', 'docs/LentiMPRA_Expansion.md',
           'data/processed/lentimpra_v1/manifest.json', 'data/processed/lentimpra_v1/data.parquet',
           'data/raw/lentimpra_agarwal2025/provenance.json',
           'tests/unit/test_lentimpra.py', 'tests/unit/test_reg_context.py']


def alive():
    r = json.loads((PARENT / 'coordinator_process.json').read_text())
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != r['boot_id']:
        return False
    try:
        fields = Path(f"/proc/{r['pid']}/stat").read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[0] != 'Z' and fields[19] == r['start_token']


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'source_snapshot.json').exists():
        raise ValueError('second-source queue already initialized')
    hashes = {p: sha256_file(p) for p in SOURCES}
    atomic_json(OUT / 'source_snapshot.json', hashes)
    initial = json.loads((PARENT / 'execution_plan.json').read_text())
    started = time.monotonic()
    atomic_json(OUT / 'status.json', {'status': 'waiting_for_full_author_comparison', 'budget_reset': False})
    while True:
        s = json.loads((PARENT / 'execution/status.json').read_text())
        if s['status'] == 'completed':
            break
        if s['status'] != 'running' or not alive() or time.monotonic() - started > initial['max_wall_seconds'] + 60:
            atomic_json(OUT / 'status.json', {'status': 'NOT_RUN', 'reason': 'parent failed or bounded wait expired'})
            return
        time.sleep(15)
    tick = time.monotonic()
    original, state = verify_receipts(PARENT)
    if any(sha256_file(p) != d for p, d in hashes.items()):
        raise ValueError('source-specific experiment changed while waiting')
    remaining = original.max_wall_seconds - state['elapsed_seconds'] - (time.monotonic() - tick)
    if remaining < 900:
        atomic_json(OUT / 'status.json', {'status': 'NO_GO', 'reason': 'insufficient inherited profiling reserve',
                    'remaining_seconds': remaining, 'budget_reset': False})
        return
    initialization = PARENT / 'run/checkpoint_best.pt'
    trained = json.loads((PARENT / 'run/training_result.json').read_text())
    if sha256_file(initialization) != trained['checkpoint_sha256']:
        raise ValueError('completed source encoder changed')
    inputs = dict(original.input_hashes) | hashes
    for p in [initialization, PARENT / 'execution_plan.json', PARENT / 'execution/status.json',
              PARENT / 'run/training_result.json', PARENT / 'test_comparison/result.json']:
        inputs[str(p)] = sha256_file(p)
    base = ['.venv/bin/python', 'scripts/train_reg_context.py', '--data', 'data/processed/lentimpra_v1',
            '--out', str(OUT / 'run'), '--initialization', str(initialization),
            '--epochs', '24', '--patience', '6']
    remaining = original.max_wall_seconds - state['elapsed_seconds'] - (time.monotonic() - tick)
    plan = {'version': 2, 'gpu': '0', 'journal_dir': str(OUT / 'execution'),
        'input_hashes': inputs, 'max_wall_seconds': remaining, 'jobs': [
            {'name': 'profile', 'argv': base + ['--stop-after-epochs', '1'], 'timeout_seconds': 600,
             'expected_outputs': [str(OUT / 'run/rung_1.json')]},
            {'name': 'admission', 'argv': ['.venv/bin/python', 'scripts/admit_lentimpra_context.py',
              '--stage', str(OUT)], 'timeout_seconds': 30, 'expected_outputs': [str(OUT / 'admission.json')]},
            {'name': 'full_fit', 'argv': base + ['--resume'], 'timeout_seconds': 3600,
             'expected_outputs': [str(OUT / 'run/result.json'), str(OUT / 'run/test_predictions.npz')]},
        ]}
    StagePlan.model_validate(plan)
    atomic_json(OUT / 'execution_plan.json', plan)
    atomic_json(OUT / 'experiment.json', {'parameters': 893918, 'epochs_budget': 24, 'patience': 6,
        'source': 'lentimpra_agarwal2025', 'contexts': ['K562', 'HepG2', 'WTC11'],
        'initialization': 'completed full-Gosai shared encoder only; fresh context head',
        'parent_elapsed_seconds': state['elapsed_seconds'], 'remaining_seconds': remaining,
        'budget_reset': False, 'overlapping_wait_in_parent_elapsed': True,
        'scope': 'New assay-specific model and grouped chromosome benchmark; not Malinois paper-score replication',
        'test_checkpoint_selection': False})
    atomic_json(OUT / 'status.json', {'status': 'running', 'pid': os.getpid(), 'budget_reset': False})
    result = run_stage(OUT / 'execution_plan.json')
    atomic_json(OUT / 'status.json', {'status': result['status'], 'budget_reset': False})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True)
        admission = OUT / 'admission.json'
        no_go = admission.exists() and json.loads(admission.read_text()).get('status') == 'NO_GO'
        atomic_json(OUT / 'status.json', {'status': 'NO_GO' if no_go else 'failed', 'error': repr(exc)})
        raise
