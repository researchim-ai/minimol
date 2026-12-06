#!/usr/bin/env python3
"""Extract reproducible training differences from local frozen artifacts."""
import argparse
import json
from pathlib import Path

import torch

from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json

checkpoint = Path('artifacts/specialist_sources_v1/malinois_checkpoint.pt')
with torch.serialization.safe_globals([argparse.Namespace]):
    blob = torch.load(checkpoint, map_location='cpu', weights_only=True)
ours = json.loads(Path('artifacts/reg_gated_loss_gpu0_v1/runs/seed11/metrics.json').read_text())
atomic_json('artifacts/reg_recipe_audit_v1/audit.json', {
    'checkpoint_sha256': sha256_file(checkpoint),
    'author': {k: vars(blob[k]) for k in ['model_hparams', 'data_hparams', 'graph_hparams']},
    'ours': {k: ours[k] for k in ['model_family', 'param_count', 'batch_size', 'epochs_ran',
        'training_loss', 'epoch_selection', 'checkpoint_sha256', 'objective_version']},
    'ours_optimizer': {'optimizer': 'AdamW', 'lr': .0003, 'weight_decay': .01,
                       'normalization': 'masked GroupNorm', 'input': 'insert <=200bp'},
    'interpretation': 'Observed recipe differences, not identified causes of quality gap.',
    'warmstart_data': 'unknown; cannot claim exact author reproduction',
    'source_parity_audit': 'artifacts/compact_reg_r2_audit_v1/audit.json',
    'next': 'random-init author architecture optimization smoke; no validation/test evaluation'})
