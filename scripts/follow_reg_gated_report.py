#!/usr/bin/env python3
"""Wait for the frozen GatedReg stage, then report within its remaining budget."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
a = p.parse_args()
root = Path(a.stage)
status_path = root/'comparison_status.json'
paths = ['scripts/report_reg_gated.py', 'src/minimol/evaluation/reg_gated_comparison.py',
         'src/minimol/evaluation/reg_confirmation.py', 'scripts/follow_reg_gated_report.py']
hashes = {s: sha256_file(Path(s)) for s in paths}
atomic_json(root/'comparison_source_snapshot.json', hashes)
plan = json.loads((root/'execution_plan.json').read_text())
started = time.monotonic()
while True:
    state = json.loads((root/'execution/status.json').read_text())
    if state['status'] == 'completed':
        break
    if state['status'] != 'running' or time.monotonic()-started > plan['max_wall_seconds']+60:
        atomic_json(status_path, {'status': 'NOT_RUN', 'reason': 'producer failed or wait expired'})
        raise SystemExit(1)
    atomic_json(status_path, {'status': 'waiting_for_training', 'budget_reset': False})
    time.sleep(30)
remaining = plan['max_wall_seconds']-state['elapsed_seconds']
if remaining < 300:
    atomic_json(status_path, {'status': 'NO_GO', 'reason': 'insufficient remaining budget'})
    raise SystemExit(1)
if any(sha256_file(Path(s)) != h for s, h in hashes.items()):
    atomic_json(status_path, {'status': 'NO_GO', 'reason': 'report source changed'})
    raise SystemExit(1)
tick = time.monotonic()
try:
    with (root/'comparison.log').open('w') as log:
        result = subprocess.run(['.venv/bin/python', 'scripts/report_reg_gated.py', '--stage', str(root),
            '--out', str(root/'comparison.json')], stdout=log, stderr=subprocess.STDOUT,
            env=os.environ | {'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': 'src', 'OMP_NUM_THREADS': '2'},
            timeout=300, check=False)
    status = 'completed' if result.returncode == 0 else 'failed'
except subprocess.TimeoutExpired:
    status = 'timeout'
atomic_json(status_path, {'status': status, 'elapsed_seconds': time.monotonic()-tick,
    'budget_reset': False, 'parent_elapsed_seconds': state['elapsed_seconds'],
    'remaining_before_report': remaining})
