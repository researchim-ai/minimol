import csv
import hashlib
import json
import runpy
import sys

import numpy as np

import minimol.training.reg_array_data as cache


def test_train_audit_matches_source_and_skips_heldout_targets(tmp_path, monkeypatch):
    sequences = ['ACGT', 'ACGA', 'ACGC']
    arrays = {s: {'sequence_hash': np.array([hashlib.sha256(seq.encode()).hexdigest()]),
        'y': np.array([[.1, .2, .3]]), 'mask': np.ones((1, 3), bool)}
        for s, seq in zip(['train', 'validation', 'calibration'], sequences, strict=True)}
    monkeypatch.setattr(cache, 'load_cache', lambda _: ({'data_sha256': 'data'}, arrays))
    table = tmp_path/'source.tsv'
    fields = ['chr', 'sequence', 'K562_log2FC', 'HepG2_log2FC', 'SKNSH_log2FC',
              'K562_lfcSE', 'HepG2_lfcSE', 'SKNSH_lfcSE']
    with table.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for seq in sequences:
            writer.writerow(dict(zip(fields, ['1', seq, .1, .2, .3, .1, .1, .1], strict=True)))
        writer.writerow(dict(zip(fields, ['7', 'TTTT']+['INVALID_HELDOUT_TARGET']*6, strict=True)))
    out = tmp_path/'audit.json'
    monkeypatch.setattr(sys, 'argv', ['audit', '--table', str(table), '--out', str(out)])
    runpy.run_path('scripts/audit_malinois_training_data.py', run_name='__main__')
    r = json.loads(out.read_text())
    assert r['gate'] == 'PASS_SOURCE_PARITY'
    assert r['matching_cells_at_1e6_tolerance'] == 9
    assert r['heldout_or_nongenomic_rows_skipped_before_target_parsing'] == 1
    assert r['old_test_used'] is False
