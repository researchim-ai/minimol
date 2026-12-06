#!/usr/bin/env python3
"""Admit the seven remaining diagnostic epochs using actual full-batch runtime."""
import argparse
import json
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json


def admission(root):
    root = Path(root)
    plan, state = verify_receipts(root)
    if 'profile' not in state['completed']:
        raise ValueError('completed author profile required')
    r = json.loads((root/'run/rung_1.json').read_text())
    if (r['parameters'] != 4107183 or r['unique_train'] != 627661
            or r['examples_per_epoch'] != 1864212 or r['epoch_completed'] != 1):
        raise ValueError('author diagnostic identity mismatch')
    remaining = plan.max_wall_seconds-state['elapsed_seconds']
    projected = r['fit_seconds']*7*1.2+30
    passed = (r['fit_seconds'] > 0 and 0 < (r['peak_bytes'] or 0) < 20*1024**3
              and projected <= 1100 and projected+60 <= remaining)
    payload = {'status': 'PASS' if passed else 'NO_GO', 'remaining_seconds': remaining,
        'projected_continuation_seconds': projected, 'budget_reset': False,
        'scope': '8epoch bounded reproduction diagnostic, not full64epoch fit'}
    atomic_json(root/'admission.json', payload)
    if not passed:
        raise ValueError('eight diagnostic epochs do not fit inherited allowance')
    return payload


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True)
    print(json.dumps(admission(p.parse_args().stage), indent=2))
