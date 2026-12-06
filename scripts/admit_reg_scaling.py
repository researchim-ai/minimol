#!/usr/bin/env python3
"""Admit two seed11 training jobs from verified two-epoch profiles."""
import argparse
import json
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_scaling_screen import RECIPES, admit_profiles
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
root = Path(a.stage)
plan, state = verify_receipts(root)
profiles, walls = {}, {}
for recipe in RECIPES:
    job = 'profile_'+recipe
    if job not in state['completed']:
        raise ValueError('verified completed profiles required')
    profiles[recipe] = json.loads((root/'profiles'/recipe/'metrics.json').read_text())
    walls[recipe] = sum(x['elapsed_seconds'] for x in state['attempts'] if x['job'] == job)
result = admit_profiles(profiles, walls, plan.max_wall_seconds-state['elapsed_seconds'])
atomic_json(a.out, result)
if result['status'] != 'PASS':
    raise ValueError('screen exceeds fixed budget')
