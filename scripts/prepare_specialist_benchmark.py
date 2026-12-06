#!/usr/bin/env python3
"""Freeze author-validation chromosome comparison, not an independent test claim."""
import json
from pathlib import Path

import pandas as pd

from minimol.data.normalize import pivot_reg
from minimol.evaluation.reg_holdout_data import audit_holdout_metadata
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_array_data import save_partition

root = Path('artifacts/specialist_benchmark_v1')
root.mkdir(exist_ok=False)
data = Path('data/processed/malinois/data.parquet')
cols = ['sequence_hash', 'sequence', 'chromosome', 'group_id']
training = pd.read_parquet(data, columns=cols, filters=[('split', '==', 'train')])
held = pd.read_parquet(data, columns=cols, filters=[('split', '==', 'validation')])
held = held.loc[held['sequence'].str.len() == 200]
groups, audit = audit_holdout_metadata(training, held)
atomic_json(root/'leakage_audit.json', audit)
frame = pd.read_parquet(data, filters=[('split', '==', 'validation')])
frame = frame.loc[frame['sequence_hash'].isin(groups)].copy()
frame['locus_group'] = frame['sequence_hash'].map(groups)
assays = ['K562', 'HepG2', 'SK-N-SH']
rows = pivot_reg(frame, assays)
rows = sorted((r for r in rows if r['mask'].any()), key=lambda r: r['sequence_hash'])
seen, selected = set(), []
for row in rows:
    if row['locus_group'] not in seen:
        selected.append(row)
        seen.add(row['locus_group'])
    if len(selected) == 4608:
        break
if len(selected) < 4608:
    raise ValueError('insufficient eligible groups')
hashes = {}
for split, part in [('calibration', selected[:512]), ('evaluation', selected[512:])]:
    for name, digest in save_partition(part, root/split).items():
        hashes[str(root/name)] = digest
sources = Path('artifacts/specialist_sources_v1')
for path in sources.rglob('*'):
    if path.is_file() and path.suffix in ['.py', '.pt', '.json'] or (path.is_file() and path.name == 'LICENSE'):
        hashes[str(path)] = sha256_file(path)
protocol = {'scope': 'Author-validation chromosome benchmark; Malinois used19/21/X in development. Not independent test or matched-training claim.',
    'evaluation_chromosomes': ['19', '21', 'X'], 'old_test_reused': False,
    'calibration_objects': 512, 'evaluation_objects': 4096,
    'selection': 'first unique conservative locus group in sequence_hash order; first512cal, next4096eval;200bp only',
    'assays': assays, 'primary_metrics': ['MAE', 'Pearson', 'Spearman'],
    'secondary_metric': 'object-macro Brier after common calibration-only temperature fit',
    'malinois_strand_mode': 'average original600bp construct and full construct RC, per author notebook',
    'malinois_training_exposure': 'published broader source training; metadata confirms validation19/21/X excluded from training',
    'data_sha256': sha256_file(data), 'input_hashes': hashes, 'license_status': 'LOCAL_USE', 'release_decision': 'NOT_READY'}
atomic_json(root/'protocol.json', protocol)
print(json.dumps({'calibration': 512, 'evaluation': 4096, 'audit': audit}))
