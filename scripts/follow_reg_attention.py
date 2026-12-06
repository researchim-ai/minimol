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

parent = Path('artifacts/reg_cell_gpu0_v1')
out = Path('artifacts/reg_attention_gpu0_v1')
out.mkdir(exist_ok=True)
paths = ['src/minimol/models/reg_attention.py', 'src/minimol/training/reg_attention_engine.py',
         'scripts/report_reg_architecture_suite.py', 'src/minimol/evaluation/reg_gated_comparison.py', 'scripts/train_reg_attention.py', 'scripts/admit_reg_attention.py', 'scripts/follow_reg_attention.py']
hashes = {p: sha256_file(Path(p)) for p in paths}
atomic_json(out/'source_snapshot.json', hashes)
deadline = time.monotonic()+40000
while not (parent/'execution/status.json').exists():
    prior = json.loads((parent/'status.json').read_text()) if (parent/'status.json').exists() else {}
    if prior.get('status') in {'failed', 'NO_GO', 'NOT_RUN'} or time.monotonic() > deadline:
        atomic_json(out/'status.json', {'status': 'NOT_RUN', 'reason': 'parent unavailable'})
        raise SystemExit(1)
    atomic_json(out/'status.json', {'status': 'waiting_for_cell_architecture', 'budget_reset': False})
    time.sleep(30)
original = json.loads((parent/'execution_plan.json').read_text())
started = time.monotonic()
while True:
    state = json.loads((parent/'execution/status.json').read_text())
    if state['status'] == 'completed':
        break
    if state['status'] != 'running' or time.monotonic()-started > original['max_wall_seconds']+60:
        atomic_json(out/'status.json', {'status': 'NOT_RUN', 'reason': 'parent failed or wait expired'})
        raise SystemExit(1)
    atomic_json(out/'status.json', {'status': 'waiting_for_cell_architecture', 'budget_reset': False})
    time.sleep(30)
_, state = verify_receipts(parent)
# Reserve the entire separately bounded CPU report allowance, even if unused.
smoke = json.loads(Path('artifacts/reg_attention_preflight_v1/gpu_smoke.json').read_text())
remaining = original['max_wall_seconds']-state['elapsed_seconds']-300-smoke['elapsed_seconds']
if remaining < 1800 or any(sha256_file(Path(p)) != h for p, h in hashes.items()):
    atomic_json(out/'status.json', {'status': 'NO_GO', 'reason': 'budget/source gate'})
    raise SystemExit(1)
plan = original.copy()
plan['input_hashes'] = original['input_hashes'] | hashes
plan['max_wall_seconds'] = remaining
plan['journal_dir'] = str(out/'execution')
plan['jobs'] = json.loads(json.dumps(original['jobs']))
for job in plan['jobs']:
    job['name'] = job['name'].replace('cell', 'attention')
    job['argv'] = [v.replace(str(parent), str(out)).replace('reg_cell', 'reg_attention').replace('cell_positional', 'attention_positional') for v in job['argv']]
    job['expected_outputs'] = [v.replace(str(parent), str(out)) for v in job['expected_outputs']]
atomic_json(out/'execution_plan.json', plan)
atomic_json(out/'experiment.json', {'model_family': 'attention_reg_v1', 'parameters': 823191,
    'parent_elapsed_seconds': state['elapsed_seconds'], 'report_reserved_seconds': 300,
    'remaining_seconds': remaining, 'budget_reset': False,
    'loss': 'unchanged Huber+Brier', 'seed': 11, 'teacher_used': False})
atomic_json(out/'status.json', {'status': 'running', 'budget_reset': False})
with (out/'coordinator.log').open('w') as log:
    run = subprocess.run(['.venv/bin/python', 'scripts/run_decision_stage_v2.py', '--plan', str(out/'execution_plan.json')],
        stdout=log, stderr=subprocess.STDOUT, env=os.environ | {'PYTHONPATH': 'src', 'OMP_NUM_THREADS': '2'})
atomic_json(out/'status.json', {'status': 'completed' if run.returncode == 0 else 'failed', 'budget_reset': False})

if run.returncode == 0:
    # The 300-second reservation above pays for this CPU-only suite report.
    tick = time.monotonic()
    try:
        with (out/'suite_report.log').open('w') as log:
            report = subprocess.run(['.venv/bin/python', 'scripts/report_reg_architecture_suite.py'],
                stdout=log, stderr=subprocess.STDOUT, timeout=300,
                env=os.environ | {'PYTHONPATH': 'src', 'OMP_NUM_THREADS': '2', 'CUDA_VISIBLE_DEVICES': ''})
        report_status = 'completed' if report.returncode == 0 else 'failed'
    except subprocess.TimeoutExpired:
        report_status = 'timeout'
    atomic_json(out/'suite_report_status.json', {'status': report_status,
        'elapsed_seconds': time.monotonic()-tick, 'budget_reset': False})
