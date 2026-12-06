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

parent = Path('artifacts/reg_gated_gpu0_v1')
out = Path('artifacts/reg_cell_gpu0_v1')
out.mkdir(exist_ok=True)
paths = ['src/minimol/models/reg_cell.py', 'src/minimol/training/reg_cell_engine.py',
         'scripts/train_reg_cell.py', 'scripts/admit_reg_cell.py', 'scripts/follow_reg_cell.py']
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
    atomic_json(out/'status.json', {'status': 'waiting_for_gated_architecture', 'budget_reset': False})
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
    job['name'] = job['name'].replace('gated', 'cell')
    job['argv'] = [v.replace(str(parent), str(out)).replace('reg_gated', 'reg_cell').replace('gated_positional', 'cell_positional') for v in job['argv']]
    job['expected_outputs'] = [v.replace(str(parent), str(out)) for v in job['expected_outputs']]
atomic_json(out/'execution_plan.json', plan)
atomic_json(out/'experiment.json', {'model_family': 'cell_reg_v1', 'parameters': 943983,
    'parent_elapsed_seconds': state['elapsed_seconds'], 'report_reserved_seconds': 300,
    'remaining_seconds': remaining, 'budget_reset': False,
    'loss': 'unchanged Huber+Brier', 'seed': 11, 'teacher_used': False})
atomic_json(out/'status.json', {'status': 'running', 'budget_reset': False})
with (out/'coordinator.log').open('w') as log:
    run = subprocess.run(['.venv/bin/python', 'scripts/run_decision_stage_v2.py', '--plan', str(out/'execution_plan.json')],
        stdout=log, stderr=subprocess.STDOUT, env=os.environ | {'PYTHONPATH': 'src', 'OMP_NUM_THREADS': '2'})
atomic_json(out/'status.json', {'status': 'completed' if run.returncode == 0 else 'failed', 'budget_reset': False})
