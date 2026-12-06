#!/usr/bin/env python3
"""Admit fixed six-run diagnostic only after each control fits time/memory/budget."""
import argparse
import json
import math
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_capacity_controls import CONTROLS
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
root = Path(a.stage)
plan, state = verify_receipts(root)
profiles, projected = {}, 0.
for recipe in CONTROLS:
    job = 'profile_'+recipe
    if job not in state['completed']:
        raise ValueError('verified profiles for both controls required')
    r = json.loads((root/'profiles'/recipe/'metrics.json').read_text())
    s = json.loads((root/'profiles'/recipe/'status.json').read_text())
    fit, elapsed = r['phase_seconds']['fit'], r['elapsed_seconds']
    if not (s['status'] == 'completed' and s['epoch_completed'] == 2 and r['epochs_budget'] == 2
            and r['recipe'] == recipe and all(math.isfinite(v) and v > 0 for v in [fit, elapsed])
            and fit <= elapsed <= 300 and 0 < r['cuda_peak_allocated_bytes'] < 20*1024**3):
        raise ValueError('fixed control profile failed; no long training started')
    wall = sum(x['elapsed_seconds'] for x in state['attempts'] if x['job'] == job)
    projected += 3*(fit*10+max(0, wall-fit))*1.2
    profiles[recipe] = {'elapsed_seconds': elapsed, 'fit_seconds': fit, 'job_wall_seconds': wall}
remaining = plan.max_wall_seconds-state['elapsed_seconds']
result = {'status': 'PASS' if projected <= remaining else 'NO_GO', 'projected_seconds': projected,
          'remaining_stage_seconds': remaining, 'margin': 1.2, 'profiles': profiles,
          'test_opened': False, 'scope': 'Development-only capacity/objective diagnostic; old test is not reused.'}
atomic_json(a.out, result)
if result['status'] != 'PASS':
    raise ValueError('fixed control series exceeds remaining reserved budget')
