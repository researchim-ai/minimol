#!/usr/bin/env python3
"""Summarize recipe reconstruction without opening any test source."""
import json
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.training.decision_workflow import atomic_json

root = Path('artifacts/reg_recipe_reproduction_rung6_v1')
_, state = verify_receipts(root)
if 'diagnostic' not in state['completed']:
    raise ValueError('completed bounded rung required')
rung = json.loads((root/'run/rung_6.json').read_text())
history = [json.loads(s) for s in (root/'run/history.jsonl').read_text().splitlines()]
previous = [json.loads(s) for s in Path('artifacts/reg_common_contrast_v1/run/history.jsonl').read_text().splitlines()]
presentations = rung['cumulative_train_presentations']
closest = min(previous, key=lambda x: abs((x['epoch']+1)*627661-presentations))
best = min(history, key=lambda x: x['validation']['macro_mae_rc_mean'])
report = {'status': 'completed_diagnostic', 'unique_train': rung['unique_train'],
    'author_style_examples_per_epoch': rung['examples_per_epoch'], 'epochs': 6,
    'cumulative_train_presentations': presentations,
    'best_validation_mae': best['validation']['macro_mae_rc_mean'], 'best_epoch': best['epoch']+1,
    'last_train_probe': history[-1]['train_probe'], 'last_validation': history[-1]['validation'],
    'closest_common_contrast_epoch_by_presentations': closest['epoch']+1,
    'closest_common_contrast_validation_mae': -closest['val_metric'],
    'current_best_expanded_full_validation_mae': .4091935960524908,
    'test_read': False, 'full_training_completed': False, 'declared_horizon': 64,
    'release_decision': 'NOT_READY',
    'limitations': 'Architecture plus recipe changed; presentation matching is descriptive, not isolated optimizer causality. Corrected public data/private6SD/pretraining provenance differ.'}
atomic_json(root/'report.json', report)
print(json.dumps(report, indent=2))
