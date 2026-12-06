#!/usr/bin/env python3
"""Paired inner-development comparison after completed compact feature fine-tuning."""
import argparse
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_confirmation import read_reg_result
from minimol.evaluation.reg_gated_comparison import compare_gated
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
a = p.parse_args()
root = Path(a.stage)
reference = Path('artifacts/reg_gated_loss_gpu0_v1')
_, state = verify_receipts(root)
if 'feature_finish' not in state['completed']:
    raise ValueError('completed fine-tuning producer required')
_, ref_state = verify_receipts(reference)
if ref_state['status'] != 'completed':
    raise ValueError('completed reference required')
candidate = read_reg_result(root / 'run')
ref = read_reg_result(reference / 'runs/seed11')
for key in ['param_count', 'seed', 'epochs_budget', 'patience', 'batch_size',
            'epoch_selection', 'objective_version']:
    if candidate['report'][key] != ref['report'][key]:
        raise ValueError('fine-tuning setup differs: ' + key)
if candidate['report']['model_family'] != 'gated_feature_v1':
    raise ValueError('wrong candidate family')
report = compare_gated(candidate, ref)
report['scope'] = 'single-seed inner development; same fine-tuning protocol; '
report['scope'] += 'feature transfer adds two pretraining epochs; not equal total compute'
atomic_json(root / 'comparison.json', report)
