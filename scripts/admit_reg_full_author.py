#!/usr/bin/env python3
"""Keep the full-author continuation within its measured original allowance."""
import argparse
import json
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
a = p.parse_args()
root = Path(a.stage)
plan, state = verify_receipts(root)
if 'profile' not in state['completed']:
    raise ValueError('completed full-data profile required')
r = json.loads((root / 'run/rung_2.json').read_text())
if r['epochs_completed'] != 2 or r['training_rows'] != 627661 or r['param_count'] != 915375:
    raise ValueError('unexpected full-data profile')
remaining = plan.max_wall_seconds - state['elapsed_seconds']
projected = r['fit_seconds'] / 2 * 58 * 1.2 + 60
passed = projected <= 10800 and projected + 600 <= remaining
atomic_json(root / 'admission.json', {'status': 'PASS' if passed else 'NO_GO',
    'projected_remaining_fit_seconds': projected, 'remaining_seconds': remaining,
    'budget_reset': False, 'profile_continues_without_restarting': True})
if not passed:
    raise ValueError('full-author fit exceeds measured inherited allowance')
