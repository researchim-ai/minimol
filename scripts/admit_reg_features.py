#!/usr/bin/env python3
"""Admit the fixed feature-transfer experiment using a measured GPU pilot."""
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
if 'feature_smoke' not in state['completed']:
    raise ValueError('verified smoke required')
r = json.loads((root / 'smoke/result.json').read_text())
if r['steps'] != 32 or not 0 < r['probe_after'] < r['probe_before']:
    raise ValueError('invalid feature pilot')
pretrain = (r['fit_seconds'] / r['steps'] * r['steps_per_epoch'] * 2
            + max(0., r['elapsed_seconds'] - r['fit_seconds'])) * 1.35
reference = json.loads(Path('artifacts/reg_gated_loss_gpu0_v1/runs/seed11/metrics.json').read_text())
finetune = reference['phase_seconds']['fit'] / reference['epochs_ran'] * 8 * 1.35
remaining = plan.max_wall_seconds - state['elapsed_seconds']
passed = pretrain <= 900 and finetune <= 1800 and pretrain + finetune + 180 < remaining
atomic_json(root / 'admission.json', {'status': 'PASS' if passed else 'NO_GO',
    'projected_pretrain_seconds': pretrain, 'projected_finetune_seconds': finetune,
    'remaining_seconds': remaining, 'budget_reset': False})
if not passed:
    raise ValueError('feature experiment exceeds measured runtime allowance')
