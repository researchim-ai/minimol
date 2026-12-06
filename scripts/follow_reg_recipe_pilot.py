#!/usr/bin/env python3
"""Run two bounded optimization diagnostics after Pos8; no unbounded search."""
import json
import os
import subprocess
import time
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json

parent = Path('artifacts/reg_pos8_gpu0_v1')
out = Path('artifacts/reg_recipe_pilot_v1')
out.mkdir(exist_ok=True)
paths = ['scripts/pilot_reg_author_recipe.py', 'scripts/follow_reg_recipe_pilot.py',
         'src/minimol/models/specialist_adapters.py', 'src/minimol/training/reg_assay_objectives.py']
plan = json.loads((parent/'execution_plan.json').read_text())
hashes = {s: sha256_file(Path(s)) for s in paths}
atomic_json(out/'source_snapshot.json', hashes)
start = time.monotonic()
while True:
    state = json.loads((parent/'execution/status.json').read_text())
    if state['status'] == 'completed':
        break
    if state['status'] != 'running' or time.monotonic()-start > plan['max_wall_seconds']+60:
        atomic_json(out/'status.json', {'status': 'NOT_RUN', 'reason': 'parent failed or expired'})
        raise SystemExit(1)
    atomic_json(out/'status.json', {'status': 'waiting_for_pos8', 'budget_reset': False})
    time.sleep(30)
_, state = verify_receipts(parent)
smoke = json.loads(Path('artifacts/reg_recipe_audit_v1/smoke_author/result.json').read_text())
remaining = plan['max_wall_seconds']-state['elapsed_seconds']-smoke['elapsed_seconds']
if remaining < 650 or any(sha256_file(Path(s)) != h for s, h in hashes.items()):
    atomic_json(out/'status.json', {'status': 'NO_GO', 'reason': 'budget/source gate'})
    raise SystemExit(1)
plan['input_hashes'].update(hashes)
for s in ['artifacts/specialist_sources_v1/malinois_checkpoint.pt',
          'artifacts/specialist_sources_v1/boda2/boda/model/basset.py',
          'artifacts/specialist_sources_v1/boda2/boda/model/custom_layers.py',
          'artifacts/specialist_sources_v1/boda2/boda/model/loss_functions.py',
          'artifacts/specialist_sources_v1/boda2/boda/common/constants.py']:
    plan['input_hashes'][s] = sha256_file(Path(s))
plan['max_wall_seconds'] = min(650, remaining)
plan['journal_dir'] = str(out/'execution')
plan['jobs'] = [{'name': recipe, 'argv': ['.venv/bin/python', 'scripts/pilot_reg_author_recipe.py',
    '--recipe', recipe, '--steps', '32', '--out', str(out/recipe)], 'timeout_seconds': 300,
    'expected_outputs': [str(out/recipe/'result.json')]} for recipe in ['author_adam', 'current_adamw']]
atomic_json(out/'execution_plan.json', plan)
atomic_json(out/'experiment.json', {'remaining_inherited_seconds': remaining,
    'stage_cap_seconds': 650, 'parent_elapsed_seconds': state['elapsed_seconds'],
    'smoke_charged_seconds': smoke['elapsed_seconds'], 'budget_reset': False,
    'scope': 'train-only optimizer diagnostic; no quality ranking or release claim'})
atomic_json(out/'status.json', {'status': 'running', 'budget_reset': False})
with (out/'coordinator.log').open('w') as log:
    result = subprocess.run(['.venv/bin/python', 'scripts/run_decision_stage_v2.py', '--plan', str(out/'execution_plan.json')],
        stdout=log, stderr=subprocess.STDOUT, env=os.environ | {'PYTHONPATH': 'src', 'OMP_NUM_THREADS': '2'})
atomic_json(out/'status.json', {'status': 'completed' if result.returncode == 0 else 'failed', 'budget_reset': False})
