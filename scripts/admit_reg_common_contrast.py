#!/usr/bin/env python3
"""Admit thirty-one remaining common/contrast epochs using the measured first epoch."""
import argparse
import json
import math
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json


def admission(root):
    root = Path(root)
    plan, state = verify_receipts(root)
    if 'profile' not in state['completed']:
        raise ValueError('completed first epoch required')
    r = json.loads((root/'run/rung_1.json').read_text())
    if r['epochs'] != 1 or r['training_rows'] != 627661 or r['param_count'] != 3901280:
        raise ValueError('unexpected full-author common/contrast profile')
    remaining = plan.max_wall_seconds-state['elapsed_seconds']
    projected = r['fit_seconds']*31*1.2+60
    finite = math.isfinite(r['best_validation_mae']) and r['fit_seconds'] > 0
    memory_ok = 0 < (r.get('cuda_peak_allocated_bytes') or 0) < 20*1024**3
    passed = finite and memory_ok and projected <= 2400 and projected+240 <= remaining
    payload = {'status': 'PASS' if passed else 'NO_GO', 'remaining_seconds': remaining,
        'projected_fit_seconds': projected, 'budget_reset': False,
        'test_used': False, 'peak_memory_under_20GiB': memory_ok, 'promotion_after_fit': '>=0.5% validation macroMAE improvement'}
    atomic_json(root/'admission.json', payload)
    if not passed:
        raise ValueError('common/contrast exceeds inherited allowance')
    return payload


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True)
    print(json.dumps(admission(p.parse_args().stage), indent=2))
