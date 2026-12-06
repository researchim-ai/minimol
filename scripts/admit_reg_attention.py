#!/usr/bin/env python3
"""Admit one new readout run only within the remaining original R2 allowance."""
import argparse
import json
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
root = Path(a.stage)
plan, state = verify_receipts(root)
if 'profile_attention_positional' not in state['completed']:
    raise ValueError('verified profile required')
r = json.loads((root/'profile/metrics.json').read_text())
fit = r['phase_seconds']['fit']
if not (r['recipe'] == 'attention_positional' and r['model_family'] == 'attention_reg_v1' and r['epochs_budget'] == 2 and r['epochs_ran'] == 2
        and 0 < fit <= r['elapsed_seconds'] <= 600 and r['param_count'] <= 1000000
        and 0 < r['cuda_peak_allocated_bytes'] < 20*1024**3 and r['teacher_used'] is False):
    raise ValueError('architecture profile failed')
wall = sum(x['elapsed_seconds'] for x in state['attempts'] if x['job'] == 'profile_attention_positional')
projected = (fit*30+max(0, wall-fit))*1.2
remaining = plan.max_wall_seconds-state['elapsed_seconds']
result = {'status': 'PASS' if projected <= 10800 and projected+300 <= remaining else 'NO_GO',
    'projected_seconds_with_margin': projected, 'remaining_seconds': remaining,
    'budget_reset': False, 'teacher_used': False}
atomic_json(a.out, result)
if result['status'] != 'PASS':
    raise ValueError('architecture run exceeds remaining/per-job cap')
