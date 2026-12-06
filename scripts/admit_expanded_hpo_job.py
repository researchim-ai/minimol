#!/usr/bin/env python3
"""Admit each unchanged-cost ExpandedReg fit using historical measured runtime."""
import argparse
import json
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--job', required=True)
a = p.parse_args()
root = Path(a.stage)
plan, state = verify_receipts(root)
if a.job == 'confirmation':
    selection = json.loads((root/'selection.json').read_text())
    if selection['status'] != 'PASS':
        atomic_json(root/'admit_confirmation.json', {'status': 'NOT_NEEDED', 'reason': 'validation threshold not passed'})
        raise SystemExit(0)
ref = Path('artifacts/reg_expanded_v1/run')
fit = json.loads((ref/'training_result.json').read_text())['fit_seconds']
profile = json.loads((ref/'rung_1.json').read_text())['fit_seconds']
projected = (fit+profile)*1.15+60
remaining = plan.max_wall_seconds-state['elapsed_seconds']
passed = projected <= 3500 and projected+180 <= remaining
atomic_json(root/f'admit_{a.job}.json', {'status': 'PASS' if passed else 'NO_GO',
    'projected_fit_seconds': projected, 'remaining_study_seconds': remaining,
    'reference': 'same ExpandedReg/data/batch/16epoch schedule; only LR multiplier, WD or EMA changes'})
if not passed:
    raise ValueError('remaining study time insufficient for another complete trial')
