#!/usr/bin/env python3
"""Report a completed GatedReg feature-transfer rung on inner development only."""
import argparse
import json
from pathlib import Path

import numpy as np

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.metrics import mae
from minimol.evaluation.reg_decide import calibrate_temperature
from minimol.models.reg_gated import GatedReg
from minimol.training.checkpoint import load_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import resolve_device
from minimol.training.reg_array_data import load_cache
from minimol.training.reg_array_train import predict
from minimol.training.train_tiny_screen import _brier

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--fit-job', required=True)
a = p.parse_args()
stage = Path(a.stage)
_, state = verify_receipts(stage)
if a.fit_job not in state['completed']:
    raise ValueError('completed feature fine-tuning required')
manifest, partitions = load_cache('data/processed/malinois_array_v1')
device = resolve_device()
model = GatedReg().to(device)
blob = load_checkpoint(stage / 'run/checkpoint_best.pt', model, map_location=device)
scaler = LabelScaler().load_state_dict(blob['metadata']['scaler'])
mu, scale, y, mask = predict(model, partitions['validation'], scaler, device, 128)
cmu, cscale, cy, cmask = predict(model, partitions['calibration'], scaler, device, 128)
temperature = calibrate_temperature(cmu, cscale, cy, cmask)
per_assay = {name: mae(y[:, i].numpy(), mu[:, i].numpy(), mask[:, i].numpy())
             for i, name in enumerate(manifest['assays'])}
history = [json.loads(line) for line in (stage / 'run/history.jsonl').read_text().splitlines()]
baseline_path = Path('artifacts/reg_gated_loss_gpu0_v1/runs/seed11')
baseline = [json.loads(line) for line in (baseline_path / 'history.jsonl').read_text().splitlines()]
n = len(history)
if n > len(baseline):
    raise ValueError('reference does not cover this fine-tuning rung')
current = min(-r['val_metric'] for r in history)
reference = min(-r['val_metric'] for r in baseline[:n])
atomic_json(stage / 'comparison.json', {
    'status': 'rung_reported', 'scope': 'inner_development_single_seed',
    'epochs_finetuning': n, 'pretraining_epochs': 2, 'param_count': 915375,
    'best_epoch': blob['metadata']['epoch'] + 1,
    'best_uncalibrated_brier': current, 'random_init_same_rung_brier': reference,
    'relative_brier_reduction_same_finetuning_steps': 1 - current / reference,
    'inner_macro_mae': float(np.mean(list(per_assay.values()))), 'per_assay_mae': per_assay,
    'inner_calibrated_brier': _brier(mu, scale, y, mask, None, temperature),
    'comparison_note': 'Same fine-tuning steps, seed, architecture, objective and schedule; '
                       'feature transfer adds two train-only pretraining epochs. Not equal total compute.',
    'official_test_used': False, 'automatic_promotion': False})
