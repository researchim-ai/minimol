#!/usr/bin/env python3
"""Require the whole fixed3x3 Reg series to fit the remaining stage budget."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json


def projection(report, *, profile_wall, remaining_seconds):
    fit = report['phase_seconds']['fit']
    elapsed = report['elapsed_seconds']
    values = [fit, elapsed, profile_wall, remaining_seconds]
    if (not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values)
            or fit > elapsed or elapsed > profile_wall+1 or report['epochs_ran'] != 2
            or report['epochs_budget'] != 2 or elapsed > 300):
        raise ValueError('invalid or failed two-epoch profile')
    # Largest recipe; preserve20epochs and batch128 for all recipes/seeds.
    # Include measured startup/evaluation cost, plus20% engineering margin.
    per_run = fit*10+max(0, profile_wall-fit)
    projected = 9*per_run*1.2
    return {'status': 'PASS' if projected <= remaining_seconds else 'NO_GO',
        'projected_series_seconds': projected, 'remaining_stage_seconds': remaining_seconds,
        'per_run_before_margin_seconds': per_run, 'engineering_margin': 1.2,
        'scope': 'Runtime projection for fixed3recipes x3seeds; not biological quality or a runtime guarantee.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    root = Path(args.stage)
    plan, status = verify_receipts(root)
    if 'profile' not in status['completed'] or 'profile_admission' not in status['completed']:
        raise ValueError('verified profile and original engineering admission required')
    report = json.loads((root/'profile/metrics.json').read_text())
    wall = sum(a['elapsed_seconds'] for a in status['attempts'] if a['job'] == 'profile')
    result = projection(report, profile_wall=wall, remaining_seconds=plan.max_wall_seconds-status['elapsed_seconds'])
    atomic_json(args.out, result)
    if result['status'] != 'PASS':
        raise ValueError('fixed confirmation matrix does not fit remaining original budget')
