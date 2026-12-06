#!/usr/bin/env python3
"""Admit two fresh60epoch supervised jobs from measured two-epoch profiles."""
import argparse
import json
import math
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
root = Path(a.stage)
plan, state = verify_receipts(root)
audit = json.loads(Path('artifacts/compact_reg_r2_audit_v1/audit.json').read_text())
if audit['gate'] != 'PASS_SOURCE_PARITY':
    raise ValueError('source parity review required before supervised training')
projected, profiles = 0., {}
for recipe in ['positional_1m', 'positional_1m_rc']:
    job = 'profile_'+recipe
    if job not in state['completed']:
        raise ValueError('completed verified profiles required')
    r = json.loads((root/'profiles'/recipe/'metrics.json').read_text())
    fit, elapsed = r['phase_seconds']['fit'], r['elapsed_seconds']
    if not (r['recipe'] == recipe and r['epochs_ran'] == 2 and r['epochs_budget'] == 2
            and math.isfinite(elapsed) and 0 < fit <= elapsed <= 600
            and 0 < r['cuda_peak_allocated_bytes'] < 20*1024**3 and r['teacher_used'] is False):
        raise ValueError('supervised profile failed time/memory/identity gate')
    wall = sum(x['elapsed_seconds'] for x in state['attempts'] if x['job'] == job)
    per_job = (fit*30+max(0, wall-fit))*1.2
    if per_job > 10800:
        raise ValueError('profile projection exceeds per-job10800s cap')
    projected += per_job
    profiles[recipe] = {'fit_seconds': fit, 'wall_seconds': wall}
remaining = plan.max_wall_seconds-state['elapsed_seconds']
result = {'status': 'PASS' if projected+300 <= remaining else 'NO_GO',
    'projected_seconds_with_margin': projected, 'remaining_seconds': remaining,
    'report_reserve_seconds': 300, 'margin': 1.2, 'profiles': profiles, 'teacher_used': False}
atomic_json(a.out, result)
if result['status'] != 'PASS':
    raise ValueError('two60epoch jobs exceed remaining frozen budget')
