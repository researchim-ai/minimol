#!/usr/bin/env python3
"""Promote the compact feature candidate only after the fixed 24-epoch quality gate."""
import json
import os
import shutil
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.reg_feature_promotion import promotion_gate

PARENT = Path('artifacts/reg_gated_features_rung24_v1')
OUT = Path('artifacts/reg_gated_features_finish_v1')
SOURCES = [
    'scripts/follow_reg_feature_finish.py', 'scripts/report_reg_features_complete.py',
    'scripts/evaluate_reg_features_malinois.py', 'src/minimol/training/reg_feature_promotion.py',
    'src/minimol/evaluation/reg_gated_comparison.py', 'src/minimol/evaluation/reg_confirmation.py',
    'tests/unit/test_reg_feature_promotion.py', 'docs/Reg_Gated_Feature_Finish.md',
]


def parent_alive():
    identity = json.loads((PARENT / 'coordinator_process.json').read_text())
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != identity['boot_id']:
        return False
    try:
        fields = Path(f"/proc/{identity['pid']}/stat").read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[0] != 'Z' and fields[19] == identity['start_token']


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'source_snapshot.json').exists():
        raise ValueError('follower already initialized; do not duplicate')
    hashes = {p: sha256_file(p) for p in SOURCES}
    atomic_json(OUT / 'source_snapshot.json', hashes)
    started = time.monotonic()
    atomic_json(OUT / 'status.json', {'status': 'waiting_for_rung24', 'budget_reset': False})
    while True:
        state = json.loads((PARENT / 'execution/status.json').read_text())
        if state['status'] == 'completed':
            break
        if state['status'] != 'running' or time.monotonic() - started > 2700 or not parent_alive():
            atomic_json(OUT / 'status.json', {'status': 'NOT_RUN',
                        'reason': 'parent failed, process identity lost, or bounded wait expired'})
            return
        time.sleep(15)
    setup_started = time.monotonic()
    plan, state = verify_receipts(PARENT)
    if any(sha256_file(p) != h for p, h in hashes.items()):
        raise ValueError('promotion sources changed while waiting')
    previous = json.loads(Path('artifacts/reg_gated_features_v1/comparison.json').read_text())
    report = json.loads((PARENT / 'comparison.json').read_text())
    fit_wall = next(a['elapsed_seconds'] for a in state['attempts']
                    if a['job'] == 'gated_feature_rung24')
    remaining = plan.max_wall_seconds - state['elapsed_seconds'] - (time.monotonic() - setup_started)
    gate = promotion_gate(report, previous_mae=previous['inner_macro_mae'],
                          remaining_seconds=remaining, fit_wall_seconds=fit_wall)
    atomic_json(OUT / 'promotion.json', gate)
    if gate['status'] != 'PASS':
        atomic_json(OUT / 'status.json', gate)
        return
    run = OUT / 'run'
    run.mkdir()
    files = ['checkpoint_last.pt', 'checkpoint_best.pt', 'history.jsonl', 'rung_24.json']
    for name in files:
        shutil.copy2(PARENT / 'run' / name, run / name)
        if sha256_file(PARENT / 'run' / name) != sha256_file(run / name):
            raise ValueError('resume copy changed')
    inputs = dict(plan.input_hashes) | hashes
    paths = [PARENT / 'execution_plan.json', PARENT / 'execution/status.json',
             PARENT / 'comparison.json', Path('artifacts/reg_gated_features_v1/comparison.json'),
             *[PARENT / 'run' / name for name in files],
             Path('artifacts/specialist_benchmark_v1/protocol.json')]
    inputs.update({str(p): sha256_file(p) for p in paths})
    protocol = json.loads(Path('artifacts/specialist_benchmark_v1/protocol.json').read_text())
    for p, digest in protocol['input_hashes'].items():
        if sha256_file(p) != digest:
            raise ValueError('common benchmark input changed: ' + p)
        if p in inputs and inputs[p] != digest:
            raise ValueError('conflicting input identity: ' + p)
        inputs[p] = digest
    argv = list(plan.jobs[0].argv)
    argv[argv.index('--out') + 1] = str(run)
    index = argv.index('--stop-after-epochs')
    del argv[index:index + 2]
    remaining = plan.max_wall_seconds - state['elapsed_seconds'] - (time.monotonic() - setup_started)
    new = {'version': 2, 'gpu': '0', 'journal_dir': str(OUT / 'execution'),
           'input_hashes': inputs, 'max_wall_seconds': remaining, 'jobs': [
        {'name': 'feature_finish', 'argv': argv, 'timeout_seconds': 7200,
         'expected_outputs': [str(run / 'metrics.json'), str(run / 'development_predictions.npz')]},
        {'name': 'inner_report', 'argv': ['.venv/bin/python', 'scripts/report_reg_features_complete.py',
          '--stage', str(OUT)], 'timeout_seconds': 180, 'expected_outputs': [str(OUT / 'comparison.json')]},
        {'name': 'malinois_comparison', 'argv': ['.venv/bin/python', 'scripts/evaluate_reg_features_malinois.py',
          '--model', 'malinois', '--run', str(run), '--out', str(OUT / 'benchmark')],
         'timeout_seconds': 300, 'expected_outputs': [str(OUT / 'benchmark/result.json')]},
    ]}
    StagePlan.model_validate(new)
    atomic_json(OUT / 'execution_plan.json', new)
    atomic_json(OUT / 'experiment.json', {'parent': str(PARENT), 'resume_epoch': 24,
        'epochs_budget': 60, 'patience': 12, 'remaining_seconds': remaining,
        'parent_elapsed_seconds': state['elapsed_seconds'],
        'setup_seconds': time.monotonic() - setup_started, 'budget_reset': False,
        'overlapping_wait_already_in_parent_elapsed': True,
        'promotion': gate, 'outer_checkpoint_selection': False,
        'benchmark_scope': protocol['scope'], 'parameters_deployment': 915375})
    atomic_json(OUT / 'status.json', {'status': 'running', 'pid': os.getpid(), 'budget_reset': False})
    result = run_stage(OUT / 'execution_plan.json')
    atomic_json(OUT / 'status.json', {'status': result['status'], 'budget_reset': False})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True)
        atomic_json(OUT / 'status.json', {'status': 'failed', 'error': repr(exc)})
        raise
