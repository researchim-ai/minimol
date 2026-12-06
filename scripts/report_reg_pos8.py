#!/usr/bin/env python3
"""Compare completed loss ablation against original GatedReg on inner dev."""
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_confirmation import read_reg_result
from minimol.evaluation.reg_gated_comparison import compare_gated
from minimol.training.decision_workflow import atomic_json

root = Path('artifacts/reg_pos8_gpu0_v1')
reference = Path('artifacts/reg_gated_loss_gpu0_v1')
for stage in [root, reference]:
    _, state = verify_receipts(stage)
    if not (state['status'] == 'completed' or (stage == root and 'seed11_pos8' in state['completed'])):
        raise ValueError('completed producers required')
candidate = read_reg_result(root/'runs/seed11')
ref = read_reg_result(reference/'runs/seed11')
if candidate['report'].get('objective_version') != 'l1_5kl_brier_v1':
    raise ValueError('wrong objective identity')
for key in ['seed', 'epochs_budget', 'patience', 'batch_size', 'epoch_selection']:
    if candidate['report'][key] != ref['report'][key]:
        raise ValueError('ablation setup differs: '+key)
if candidate['report']['param_count'] > 1000000 or candidate['report']['model_family'] != 'pos8_reg_v1':
    raise ValueError('candidate identity/cap mismatch')
atomic_json(root/'comparison.json', compare_gated(candidate, ref))
