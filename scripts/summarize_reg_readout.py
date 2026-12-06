#!/usr/bin/env python3
"""Normalize MAE evidence without rewriting immutable historical receipts."""
import json
from pathlib import Path

import numpy as np

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json

root = Path('artifacts/reg_readout_confirmation_v1')
plan, state = verify_receipts(root)
if state['status'] != 'completed':
    raise ValueError('finished verified confirmation required')
r = json.loads((root/'comparison.json').read_text())
if r['status'] != 'completed' or not r['test_opened']:
    raise ValueError('no completed test result')
p = np.load(root/'test_predictions.npz')
y, mu, source = p['y'], p['mu'], p['source_mu']
if abs(np.abs(mu-y).mean()-r['candidate_test_mae']) > 1e-12:
    raise ValueError('prediction/metric mismatch')
groups, index = np.unique(p['locus_group'], return_inverse=True)
counts = np.bincount(index)
delta = np.bincount(index, weights=np.abs(mu-y).mean(1)-np.abs(source-y).mean(1))
rng = np.random.default_rng(24)
boot = []
for _ in range(2000):
    chosen = rng.integers(0, len(groups), len(groups))
    boot.append(float(delta[chosen].sum()/counts[chosen].sum()))
old_gap = r['source_test_mae']-r['malinois_test_mae']
evidence = {'status': 'completed', 'metric': 'raw_activity_MAE', 'assays': ['K562', 'HepG2', 'SK-N-SH'],
    'candidate_test_mae': r['candidate_test_mae'], 'source_test_mae': r['source_test_mae'],
    'malinois_test_mae': r['malinois_test_mae'], 'relative_gain_vs_source': r['gain_vs_source'],
    'candidate_per_cell_mae': np.abs(mu-y).mean(0).tolist(),
    'source_per_cell_mae': np.abs(source-y).mean(0).tolist(),
    'candidate_minus_source_mae': float(np.abs(mu-y).mean()-np.abs(source-y).mean()),
    'source_paired_group_bootstrap_delta_MAE_95CI': np.quantile(boot, [.025, .975]).tolist(),
    'malinois_paired_group_bootstrap_delta_MAE_95CI': r['paired_vs_malinois']['descriptive_group_ci95'],
    'fraction_previous_gap_closed': 1-r['gap_to_malinois']/old_gap,
    'candidate_size_reduction_vs_malinois': r['malinois_parameters']/r['candidate_parameters'],
    'additional_relative_MAE_reduction_needed_to_match_malinois': 1-r['malinois_test_mae']/r['candidate_test_mae'],
    'candidate_parameters': r['candidate_parameters'], 'beats_malinois': r['beats_malinois'],
    'checkpoint': 'artifacts/reg_readout_probe_v1/summary/candidate.pt',
    'checkpoint_sha256': r['checkpoint_sha256'], 'source_report_sha256': sha256_file(root/'comparison.json'),
    'test_predictions_sha256': sha256_file(root/'test_predictions.npz'),
    'seed11_validation': r['seed11_validation'], 'seed23_validation': r['seed23_validation'],
    'remaining_inherited_seconds': plan.max_wall_seconds-state['elapsed_seconds'],
    'legacy_schema_note': 'Historical paired_vs_malinois.brier/minimol_brier contain MAE here; no Brier score was computed in this evaluation.',
    'scope': r['scope'], 'release': 'NOT_READY', 'test_reselection': False}
output = Path('artifacts/reg_readout_evidence_v1/report.json')
if output.exists():
    raise ValueError('evidence already exists')
atomic_json(output, evidence)
print(json.dumps(evidence, indent=2))
