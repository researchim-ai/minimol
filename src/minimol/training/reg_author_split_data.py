"""Full public author splits with explicit common assay-quality filtering."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimol.evaluation.reg_holdout_data import audit_holdout_metadata
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_array_data import ARRAYS

ASSAYS = ['K562', 'HepG2', 'SK-N-SH']
TARGETS = ['K562_log2FC', 'HepG2_log2FC', 'SKNSH_log2FC']
ERRORS = ['K562_lfcSE', 'HepG2_lfcSE', 'SKNSH_lfcSE']
HELD_CHROMS = {'validation': {'19', '21', 'X'}, 'test': {'7', '13'}}


def load_public_frame(raw, split):
    if split not in {'train', 'validation', 'test'}:
        raise ValueError('unsupported public split')
    files = sorted((Path(raw) / 'data').glob(split + '-*.parquet'))
    if not files:
        raise ValueError('missing public split shards')
    frame = pd.concat([pd.read_parquet(f, columns=['id', 'chromosome', 'sequence',
                      *TARGETS, *ERRORS]) for f in files], ignore_index=True)
    chromosomes = frame['chromosome'].astype(str).str.removeprefix('chr').str.upper()
    if split == 'train':
        if set(chromosomes) & set.union(*HELD_CHROMS.values()):
            raise ValueError('held-out chromosomes in training source')
    elif not set(chromosomes) <= HELD_CHROMS[split]:
        raise ValueError('wrong chromosomes for public split')
    y, se = frame[TARGETS].to_numpy(float), frame[ERRORS].to_numpy(float)
    keep = np.isfinite(y).all(1) & np.isfinite(se).all(1) & (se < 1.).all(1)
    counts = {'source_rows': len(frame), 'quality_rows': int(keep.sum()),
              'excluded_quality_rows': int((~keep).sum())}
    frame = frame.loc[keep].copy().reset_index(drop=True)
    frame['chromosome'] = chromosomes.loc[keep].to_numpy()
    frame['sequence'] = frame['sequence'].str.strip().str.upper().str.replace('U', 'T')
    if not frame['sequence'].str.fullmatch('[ACGTN]{1,200}').all():
        raise ValueError('invalid DNA or length; no truncation permitted')
    frame['sequence_hash'] = frame['sequence'].map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    if frame['sequence_hash'].duplicated().any():
        raise ValueError('duplicate sequences require an explicit author-source reconciliation')
    frame['group_id'] = frame['id'].astype(str).str.strip().str.split(':').str[:2].str.join(':')
    return frame, counts


def frame_arrays(frame, groups=None):
    lengths = frame['sequence'].str.len().to_numpy(dtype=np.int32)
    codes = np.full((len(frame), int(lengths.max())), 4, dtype=np.uint8)
    table = np.full(256, 255, dtype=np.uint8)
    table[np.frombuffer(b'ACGTN', dtype=np.uint8)] = np.arange(5, dtype=np.uint8)
    for i, seq in enumerate(frame['sequence']):
        codes[i, :len(seq)] = table[np.frombuffer(seq.encode(), dtype=np.uint8)]
    hashes = frame['sequence_hash'].to_numpy(dtype=str)
    return {'codes': codes, 'lengths': lengths, 'y': frame[TARGETS].to_numpy(dtype=np.float64),
            'mask': np.ones((len(frame), 3), dtype=bool), 'sequence_hash': hashes,
            'group_id': frame['group_id'].to_numpy(dtype=str),
            'locus_group': (np.array([groups[k] for k in hashes]) if groups else
                            frame['group_id'].to_numpy(dtype=str))}


def build_author_cache(raw, out):
    out = Path(out)
    if out.exists():
        raise ValueError('refusing to overwrite full-split cache')
    train, tc = load_public_frame(raw, 'train')
    val, vc = load_public_frame(raw, 'validation')
    groups, audit = audit_holdout_metadata(train, val)
    out.mkdir(parents=True)
    hashes = {}
    for split, frame in [('train', train), ('validation', val)]:
        folder = out / split
        folder.mkdir()
        ar = frame_arrays(frame, groups if split == 'validation' else None)
        for key, values in ar.items():
            path = folder / (key + '.npy')
            np.save(path, values, allow_pickle=False)
            hashes[str(path.relative_to(out))] = sha256_file(path)
    # Fingerprint the test file without opening a test dataframe or parsing its labels.
    sources = {str(f): sha256_file(f) for f in sorted((Path(raw) / 'data').glob('*.parquet'))}
    provenance = Path(raw) / 'provenance.json'
    sources[str(provenance)] = sha256_file(provenance)
    identity = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    manifest = {'version': 'malinois_author_split_v1', 'assays': ASSAYS,
                'data_sha256': identity, 'source_hashes': sources, 'array_hashes': hashes,
                'counts': {'train': tc, 'validation': vc}, 'split_version': 'public_author_chromosomes_v1',
                'validation_chromosomes': ['19', '21', 'X'], 'test_chromosomes': ['7', '13'],
                'quality_filter': 'all three finite log2FC and finite SE<1; no extra inner holdout',
                'historical_parity': 'corrected public source; exact MPRA_ALL_v3 rows not reconstructed; '
                                     'historical global 6SD trimming not reproduced',
                'leakage_audit': audit, 'test_labels_parsed': False, 'license_status': 'LOCAL_USE'}
    atomic_json(out / 'manifest.json', manifest)
    return manifest


def load_author_cache(out):
    out = Path(out)
    manifest = json.loads((out / 'manifest.json').read_text())
    if manifest['version'] != 'malinois_author_split_v1' or manifest['test_labels_parsed']:
        raise ValueError('invalid full-split training cache')
    expected = {f'{split}/{key}.npy' for split in ['train', 'validation'] for key in ARRAYS}
    if set(manifest['array_hashes']) != expected:
        raise ValueError('incomplete cache hash coverage')
    for name, digest in manifest['array_hashes'].items():
        path = (out / name).resolve()
        if not path.is_relative_to(out.resolve()) or sha256_file(path) != digest:
            raise ValueError('full-split cache changed: ' + name)
    arrays = {s: {k: np.load(out / s / (k + '.npy'), mmap_mode='r', allow_pickle=False)
                  for k in ARRAYS} for s in ['train', 'validation']}
    return manifest, arrays
