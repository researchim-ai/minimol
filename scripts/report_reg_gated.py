#!/usr/bin/env python3
"""Verify receipts and compare GatedReg with existing completed CNNs."""
import argparse
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_confirmation import read_reg_result
from minimol.evaluation.reg_gated_comparison import compare_gated
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--reference-stage', default='artifacts/reg_scaling_v1')
p.add_argument('--out', required=True)
a = p.parse_args()
root, reference = Path(a.stage), Path(a.reference_stage)
_, state = verify_receipts(root)
_, before = verify_receipts(reference)
if state['status'] != 'completed' or before['status'] != 'completed':
    raise ValueError('completed verified producers required')
candidate = read_reg_result(root/'runs/seed11')
r = candidate['report']
if r.get('model_family') != 'gated_reg_v1' or r['param_count'] > 1000000 or r['seed'] != 11:
    raise ValueError('candidate identity mismatch')
comparisons = {name: compare_gated(candidate, read_reg_result(reference/'runs/seed11'/name))
               for name in ['positional_1m', 'positional_2m']}
atomic_json(a.out, {'model_family': r['model_family'], 'parameters': r['param_count'],
    'comparisons': comparisons, 'release_decision': 'NOT_READY', 'official_test_used': False})
