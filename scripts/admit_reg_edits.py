#!/usr/bin/env python3
"""Use measured runtimes to admit the predeclared two-architecture comparison."""
import argparse
import json
import math
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json


def admission(root):
    root = Path(root)
    plan, state = verify_receipts(root)
    projected = {}
    for mode in ['map', 'paired']:
        if f'{mode}_profile' not in state['completed']:
            raise ValueError('both completed profiles required')
        r = json.loads((root/mode/'rung_5.json').read_text())
        if (r['epochs'] != 5 or r['train_variants'] != 22270 or r['param_count'] > 1_000_000
                or not math.isfinite(r['best_validation_mae']) or r['fit_seconds'] <= 0):
            raise ValueError('unexpected measured edit profile')
        projected[mode] = r['fit_seconds'] * 75/5 * 1.3 + 90
    remaining = plan.max_wall_seconds-state['elapsed_seconds']
    passed = (projected['map'] <= 900 and projected['paired'] <= 1800
              and sum(projected.values())+120 <= remaining)
    report = {'status': 'PASS' if passed else 'NO_GO', 'projected_remaining_seconds': projected,
        'inherited_remaining_seconds': remaining, 'budget_reset': False,
        'selection': 'runtime and finite validation only; both architectures continue, no test-based promotion'}
    atomic_json(root/'admission.json', report)
    if not passed:
        raise ValueError('two-mode fit does not fit inherited runtime allowance')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True)
    print(json.dumps(admission(p.parse_args().stage), indent=2))
