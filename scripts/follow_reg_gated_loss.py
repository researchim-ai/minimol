#!/usr/bin/env python3
"""Run the cell-adapter hypothesis after GatedReg within inherited allowance."""
import json
import os
import subprocess
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json

parent = Path('artifacts/reg_attention_gpu0_v2')
out = Path('artifacts/reg_gated_loss_gpu0_v1')
out.mkdir(exist_ok=True)
paths = ['src/minimol/training/reg_gated_loss_engine.py', 'src/minimol/training/reg_assay_objectives.py', 'scripts/train_reg_gated_loss.py', 'scripts/follow_reg_gated_loss.py', 'scripts/report_reg_gated_loss.py', 'src/minimol/evaluation/reg_gated_comparison.py']
hashes = {p: sha256_file(Path(p)) for p in paths}
atomic_json(out/'source_snapshot.json', hashes)
original = json.loads((parent/'execution_plan.json').read_text())
started = time.monotonic()
while True:
    state = json.loads((parent/'execution/status.json').read_text())
    if state['status'] == 'completed':
        break
    if state['status'] != 'running' or time.monotonic()-started > original['max_wall_seconds']+60:
        atomic_json(out/'status.json', {'status': 'NOT_RUN', 'reason': 'parent failed or wait expired'})
        raise SystemExit(1)
    atomic_json(out/'status.json', {'status': 'waiting_for_attention_completion', 'budget_reset': False})
    time.sleep(30)
_, state = verify_receipts(parent)
# Reserve the entire separately bounded CPU report allowance, even if unused.
remaining = original['max_wall_seconds']-state['elapsed_seconds']-300
if remaining < 1800 or any(sha256_file(Path(p)) != h for p, h in hashes.items()):
    atomic_json(out/'status.json', {'status': 'NO_GO', 'reason': 'budget/source gate'})
    raise SystemExit(1)
plan = original.copy()
plan['input_hashes'] = original['input_hashes'] | hashes
plan['max_wall_seconds'] = remaining
plan['journal_dir'] = str(out/'execution')
plan['jobs'] = json.loads(json.dumps(original['jobs']))
for job in plan['jobs']:
    job['name'] = job['name'].replace('attention', 'gated')
    job['argv'] = [v.replace(str(parent), str(out)).replace('train_reg_attention.py', 'train_reg_gated_loss.py').replace('admit_reg_attention.py', 'admit_reg_gated.py').replace('attention_positional', 'gated_positional') for v in job['argv']]
    job['expected_outputs'] = [v.replace(str(parent), str(out)) for v in job['expected_outputs']]
atomic_json(out/'execution_plan.json', plan)
atomic_json(out/'experiment.json', {'model_family': 'gated_reg_v1', 'parameters': 915375,
    'parent_elapsed_seconds': state['elapsed_seconds'], 'report_reserved_seconds': 300,
    'remaining_seconds': remaining, 'budget_reset': False,
    'loss': 'L1 + 5 assay-KL + Brier', 'objective_version': 'l1_5kl_brier_v1', 'seed': 11, 'teacher_used': False})
atomic_json(out/'status.json', {'status': 'running', 'budget_reset': False})
with (out/'coordinator.log').open('w') as log:
    run = subprocess.run(['.venv/bin/python', 'scripts/run_decision_stage_v2.py', '--plan', str(out/'execution_plan.json')],
        stdout=log, stderr=subprocess.STDOUT, env=os.environ | {'PYTHONPATH': 'src', 'OMP_NUM_THREADS': '2'})
atomic_json(out/'status.json', {'status': 'completed' if run.returncode == 0 else 'failed', 'budget_reset': False})

if run.returncode == 0:
    tick = time.monotonic()
    try:
        with (out/'comparison.log').open('w') as log:
            result = subprocess.run(['.venv/bin/python', 'scripts/report_reg_gated_loss.py'],
                stdout=log, stderr=subprocess.STDOUT, timeout=300,
                env=os.environ | {'PYTHONPATH': 'src', 'OMP_NUM_THREADS': '2', 'CUDA_VISIBLE_DEVICES': ''})
        report_status = 'completed' if result.returncode == 0 else 'failed'
    except subprocess.TimeoutExpired:
        report_status = 'timeout'
    atomic_json(out/'comparison_status.json', {'status': report_status,
        'elapsed_seconds': time.monotonic()-tick, 'budget_reset': False})
