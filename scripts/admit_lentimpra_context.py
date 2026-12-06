#!/usr/bin/env python3
"""Admit the compact lentiMPRA continuation from its measured one-epoch profile."""
import argparse
import json
import math
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
a = p.parse_args()
root = Path(a.stage)
plan, state = verify_receipts(root)
if 'profile' not in state['completed']:
    raise ValueError('completed source-specific profile required')
r = json.loads((root / 'run/rung_1.json').read_text())
if (r['epochs'] != 1 or r['param_count'] != 893918 or r['train_rows'] != 310169
        or not math.isfinite(r['best_validation_score']) or r['fit_seconds'] <= 0):
    raise ValueError('unexpected lentiMPRA profile identity')
remaining = plan.max_wall_seconds - state['elapsed_seconds']
projected = r['fit_seconds'] * 23 * 1.3 + 120
quality_passed = r['best_validation_score'] < r['validation_constant_train_mean']['normalized_macro_mae']
passed = quality_passed and projected <= 3600 and projected + 120 <= remaining
atomic_json(root / 'admission.json', {'status': 'PASS' if passed else 'NO_GO',
    'projected_remaining_fit_seconds': projected, 'remaining_seconds': remaining,
    'budget_reset': False, 'profile_resumed_without_restarting': True,
    'validation_better_than_constant_train_mean': quality_passed})
if not passed:
    raise ValueError('new source training exceeds inherited allowance')
