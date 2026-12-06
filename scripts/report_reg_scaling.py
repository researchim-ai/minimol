#!/usr/bin/env python3
"""Report paired development screen, without accessing the consumed test."""
import argparse
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_confirmation import read_reg_result
from minimol.evaluation.reg_scaling_screen import RECIPES, compare_screen
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--reference-stage', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
root, reference = Path(a.stage), Path(a.reference_stage)
_, state = verify_receipts(root)
_, original = verify_receipts(reference)
if original['status'] != 'completed' or not {'seed11_'+r for r in RECIPES} <= set(state['completed']):
    raise ValueError('verified producers required')
ref = read_reg_result(reference/'runs/seed11/positional')
results = {r: read_reg_result(root/'runs/seed11'/r) for r in RECIPES}
atomic_json(a.out, compare_screen(ref, results))
