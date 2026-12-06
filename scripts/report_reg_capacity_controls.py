#!/usr/bin/env python3
"""Compare fresh matched controls with existing positional on development only."""
import argparse
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_capacity_controls import CONTROLS, SEEDS, compare_controls
from minimol.evaluation.reg_confirmation import read_reg_result
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--reference-stage', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
root, reference = Path(a.stage), Path(a.reference_stage)
_, status = verify_receipts(root)
_, original = verify_receipts(reference)
if original['status'] != 'completed' or not {f'seed{s}_{r}' for s in SEEDS for r in CONTROLS} <= set(status['completed']):
    raise ValueError('verified completed producers required')
results = {s: {r: read_reg_result(root/'runs'/f'seed{s}'/r) for r in CONTROLS} for s in SEEDS}
ref = {s: read_reg_result(reference/'runs'/f'seed{s}'/'positional') for s in SEEDS}
atomic_json(a.out, compare_controls(ref, results))
