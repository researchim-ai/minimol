#!/usr/bin/env python3
"""Audit author table against current original-train cache; never score held-out targets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_array_data import load_cache

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--table', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
if Path(a.out).exists():
    raise ValueError('refusing audit overwrite')
manifest, arrays = load_cache('data/processed/malinois_array_v1')
keys = np.concatenate([d['sequence_hash'] for d in arrays.values()])
y = np.concatenate([d['y'] for d in arrays.values()])
mask = np.concatenate([d['mask'] for d in arrays.values()])
lookup = {str(v): i for i, v in enumerate(keys)}
sums, counts = np.zeros_like(y), np.zeros_like(y, dtype=np.int32)
seen, matched, skipped, invalid_sequence, total = set(), 0, 0, 0, 0
assays = [('K562_log2FC', 'K562_lfcSE'), ('HepG2_log2FC', 'HepG2_lfcSE'), ('SKNSH_log2FC', 'SKNSH_lfcSE')]
with open(a.table) as handle:
    for row in csv.DictReader(handle, delimiter='\t'):
        total += 1
        chrom = row['chr'].removeprefix('chr').upper()
        if chrom in {'7', '13', '19', '21', 'X'} or not chrom.isdigit() and chrom != 'Y':
            skipped += 1
            continue  # No held-out activity/error fields are parsed or compared.
        sequence = row['sequence'].strip().upper().replace('U', 'T')
        if set(sequence)-set('ACGTN'):
            invalid_sequence += 1
            continue
        key = hashlib.sha256(sequence.encode()).hexdigest()
        seen.add(key)
        index = lookup.get(key)
        if index is None:
            continue
        matched += 1
        for i, (value, error) in enumerate(assays):
            try:
                v, e = float(row[value]), float(row[error])
            except ValueError:
                continue
            if np.isfinite(v) and np.isfinite(e) and e <= 1:
                sums[index, i] += v
                counts[index, i] += 1
present = counts > 0
values = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=present)
common = present & mask
match = np.isclose(values, y, rtol=1e-6, atol=1e-6) & common
covered = np.array([str(k) in seen for k in keys])
report = {'scope': 'Corrected TableS2 source parity for original train chromosomes only; not exact MPRA_ALL_v3 checkpoint training reconstruction',
    'rows_in_author_table': total, 'heldout_or_nongenomic_rows_skipped_before_target_parsing': skipped,
    'author_train_unique_sequence_hashes': len(seen), 'current_original_train_objects': len(keys),
    'our_actual_train_objects': len(arrays['train']['y']), 'author_rows_matching_current_cache': matched,
    'current_objects_found_in_author_train': int(covered.sum()), 'coverage_fraction': float(covered.mean()),
    'common_observed_assay_cells': int(common.sum()), 'matching_cells_at_1e6_tolerance': int(match.sum()),
    'differing_common_cells': int((common & ~match).sum()),
    'validity_mask_differing_cells': int((present != mask).sum()),
    'maximum_common_label_absolute_difference': float(np.abs(values[common]-y[common]).max()) if common.any() else None,
    'invalid_sequence_rows': invalid_sequence, 'old_test_used': False,
    'data_sha256': manifest['data_sha256'], 'table_sha256': hashlib.file_digest(open(a.table, 'rb'), 'sha256').hexdigest(),
    'teacher_parent_training_data': 'unknown; warm-start weight path alone is not proof of extra data',
    'license_status': 'LOCAL_USE'}
report['gate'] = 'PASS_SOURCE_PARITY' if report['coverage_fraction'] >= .999 and report['differing_common_cells'] == 0 else 'REVIEW_DIFFERENCES'
atomic_json(a.out, report)
print(json.dumps(report, indent=2))
