"""Measured lentiMPRA import: distinguish constructs, augmentation and paired targets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimol.data.sequences import reverse_complement
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json

CELLS = ['K562', 'HepG2', 'WTC11']
LEFT, RIGHT = 'AGGACCGGATCAACT', 'CATTGCGTGAACCGA'


def sequence_key(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def read_cell(root, cell):
    root = Path(root)
    measured = pd.read_csv(root / (cell + '.tsv'), sep='\t')
    averaged = pd.read_csv(root / (cell + '_averaged.tsv'), sep='\t')
    keys = ['seq_id', 'rev']
    for frame in [measured, averaged]:
        if set(frame) != {'seq_id', 'seq', 'mean_value', 'fold', 'rev'}:
            raise ValueError('unexpected author table schema')
        if frame.duplicated(keys).any() or not frame['rev'].isin([0, 1]).all():
            raise ValueError('invalid augmentation identity')
        if not frame['seq'].str.fullmatch('[ACGTN]{230}').all():
            raise ValueError('author230bp constructs required; no silent trimming')
        if not np.isfinite(frame['mean_value']).all() or not frame['fold'].isin(range(1, 11)).all():
            raise ValueError('invalid activity/fold')
    merged = measured.merge(averaged, on=keys, suffixes=('', '_averaged'), validate='one_to_one')
    if (len(merged) != len(measured) or len(merged) != len(averaged)
            or not (merged['seq'] == merged['seq_averaged']).all()
            or not (merged['fold'] == merged['fold_averaged']).all()):
        raise ValueError('measured/averaged table identities differ')
    physical = merged.loc[merged['rev'] == 0].copy().set_index('seq_id')
    augmented = merged.loc[merged['rev'] == 1].copy().set_index('seq_id')
    if set(physical.index) != set(augmented.index):
        raise ValueError('augmentation must map one-to-one to measured constructs')
    augmented = augmented.loc[physical.index]
    if (not np.array_equal(physical['mean_value'], augmented['mean_value'])
            or not np.array_equal(physical['fold'], augmented['fold'])
            or not np.array_equal(physical['seq'].map(reverse_complement), augmented['seq'])):
        raise ValueError('invalid copied-label RC augmentation')
    if not physical['seq'].str.startswith(LEFT).all() or not physical['seq'].str.endswith(RIGHT).all():
        raise ValueError('unverified vector adapters')
    physical = physical.reset_index()
    physical['sequence_full'] = physical['seq']
    physical['sequence'] = physical['seq'].str[len(LEFT):-len(RIGHT)]
    physical['sequence_hash'] = physical['sequence'].map(sequence_key)
    physical['canonical_hash'] = [min(sequence_key(s), sequence_key(reverse_complement(s)))
                                  for s in physical['sequence']]
    physical['element_id'] = physical['seq_id'].str.replace(r'_Reversed:$|_[FR]$', '', regex=True)
    group = physical.groupby('element_id', sort=False)
    if (group['canonical_hash'].nunique() != 1).any() or (group['fold'].nunique() != 1).any():
        raise ValueError('physical orientations disagree on DNA/fold')
    physical['pair_size'] = physical['element_id'].map(group.size())
    if not physical['pair_size'].isin([1, 2]).all():
        raise ValueError('unexpected physical-orientation count')
    # Derive averages from measured physical orientations, never from RC augmentation.
    physical['pair_activity'] = physical['element_id'].map(group['mean_value'].mean())
    physical['published_pair_activity'] = physical['mean_value_averaged']
    physical['published_pair_consistent'] = np.isclose(
        physical['pair_activity'], physical['published_pair_activity'], atol=1e-6, rtol=0)
    physical['activity'] = physical['mean_value']
    physical['cell'] = cell
    physical['context_id'] = CELLS.index(cell)
    physical['context'] = 'agarwal2025:lentiMPRA:' + cell
    physical['object_id'] = cell + ':' + physical['element_id']
    physical['row_id'] = cell + ':' + physical['seq_id']
    physical['published_split'] = physical['fold'].map(lambda f: 'test' if f == 1 else 'validation' if f == 2 else 'train')
    bed = pd.read_csv(root / (cell + '.bed.gz'), sep='\t', header=None, usecols=range(7),
                      names=['chromosome', 'start', 'end', 'seq_id', 'bed_score', 'strand', 'bed_activity'])
    if bed['seq_id'].duplicated().any():
        raise ValueError('ambiguous ENCODE element coordinates')
    physical = physical.merge(bed, on='seq_id', how='left', validate='one_to_one')
    physical['coordinates_known'] = physical['chromosome'].notna()
    known = physical['coordinates_known']
    span = physical.loc[known, 'end'] - physical.loc[known, 'start']
    if not (span > 0).all() or not (physical.loc[known, 'start'] >= 0).all():
        raise ValueError('invalid ENCODE genomic interval')
    for column in ['chromosome', 'start', 'end']:
        if (physical.loc[known].groupby('element_id')[column].nunique() > 1).any():
            raise ValueError('physical orientations disagree on genomic coordinates')
    physical['source_id'] = 'lentimpra_agarwal2025'
    physical['assay_type'] = 'lentiMPRA'
    physical['units'] = 'author_mean_log2_RNA_DNA'
    report = {'source_rows': len(measured), 'augmentation_rows_removed': len(augmented),
              'physical_constructs': len(physical), 'elements': physical['element_id'].nunique(),
              'incomplete_pairs': int((physical['pair_size'] == 1).sum()),
              'published_average_mismatch_rows': int((~physical['published_pair_consistent']).sum()),
              'coordinates_mapped': int(known.sum()),
              'genomic_span_differs_from_insert_rows': int((span != 200).sum()),
              'encode_activity_mismatch_rows': int((abs(physical['activity'] - physical['bed_activity']) > 1e-6).sum())}
    return physical, report


def assign_grouped_splits(frame):
    """Group overlapping loci and exact/RC identities across all three cell types."""
    objects = frame.sort_values('coordinates_known', ascending=False).drop_duplicates('object_id').reset_index(drop=True)
    parent = np.arange(len(objects))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(b)] = find(a)

    owners = {}
    for i, key in enumerate(objects['canonical_hash']):
        if key in owners:
            union(i, owners[key])
        owners[key] = i
    for _, subset in objects.loc[objects['coordinates_known']].groupby('chromosome', sort=False):
        right, owner = -1, None
        for row in subset.sort_values(['start', 'end']).itertuples():
            if row.start < right:
                union(row.Index, owner)
                right = max(right, row.end)
            else:
                right, owner = row.end, row.Index
    component = {r.object_id: 'lenti-component:' + str(find(i)) for i, r in enumerate(objects.itertuples())}
    result = frame.copy()
    result['group_id'] = result['object_id'].map(component)
    chrom = result['chromosome'].fillna('').str.removeprefix('chr')
    desired = np.where(chrom.isin(['7', '13']), 'test',
                       np.where(chrom.isin(['19', '21', 'X']), 'validation', 'train'))
    desired[~result['coordinates_known']] = 'quarantine'
    result['split'] = desired
    priorities = {'train': 0, 'validation': 1, 'test': 2, 'quarantine': -1}
    group_priority = result['split'].map(priorities).groupby(result['group_id']).transform('max')
    purge = result['split'].map(priorities) < group_priority
    result.loc[purge, 'split'] = 'quarantine'
    # Preserve author folds as a separate view; never relabel their training examples as test.
    published_priority = result['published_split'].map(priorities).groupby(result['group_id']).transform('max')
    result['safe_published_split'] = result['published_split']
    result.loc[result['published_split'].map(priorities) < published_priority, 'safe_published_split'] = 'quarantine'
    # Pair metrics are defined only for fully observed physical pairs.
    result['paired_evaluation_eligible'] = result['pair_size'] == 2
    return result


def prepare_lentimpra(raw, out, *, malinois_raw=None):
    raw, out = Path(raw), Path(out)
    importer_sha256 = sha256_file(__file__)
    if out.exists():
        raise ValueError('refusing to overwrite prepared lentiMPRA')
    provenance = json.loads((raw / 'provenance.json').read_text())
    for name, digest in provenance['file_sha256'].items():
        if sha256_file(raw / name) != digest:
            raise ValueError('raw source changed: ' + name)
    parts, reports = [], {}
    for cell in CELLS:
        part, report = read_cell(raw, cell)
        parts.append(part)
        reports[cell] = report
    frame = assign_grouped_splits(pd.concat(parts, ignore_index=True))
    deny_hashes, deny_sources = set(), {}
    if malinois_raw is not None:
        for split in ['validation', 'test']:
            for path in sorted((Path(malinois_raw) / 'data').glob(split + '-*.parquet')):
                deny_sources[str(path)] = sha256_file(path)
                # Metadata only; no Gosai activity or error columns are read.
                sequences = pd.read_parquet(path, columns=['sequence'])['sequence']
                deny_hashes.update(min(sequence_key(s), sequence_key(reverse_complement(s))) for s in sequences)
    denied = frame['canonical_hash'].isin(deny_hashes) & (frame['split'] == 'train')
    frame.loc[denied, 'split'] = 'quarantine'
    for split in ['train', 'validation', 'test']:
        others = frame.loc[frame['split'].isin({'train', 'validation', 'test'} - {split})]
        here = frame.loc[frame['split'] == split]
        if set(here['group_id']) & set(others['group_id']) or set(here['canonical_hash']) & set(others['canonical_hash']):
            raise ValueError('post-purge split leakage')
    out.mkdir(parents=True)
    keep = ['row_id', 'object_id', 'element_id', 'sequence', 'sequence_full', 'sequence_hash',
            'canonical_hash', 'activity', 'pair_activity', 'published_pair_activity',
            'published_pair_consistent', 'pair_size', 'paired_evaluation_eligible',
            'fold', 'published_split', 'safe_published_split', 'split', 'group_id', 'cell',
            'context_id', 'context', 'chromosome', 'start', 'end', 'coordinates_known',
            'source_id', 'assay_type', 'units']
    frame[keep].to_parquet(out / 'data.parquet', index=False)
    if sha256_file(__file__) != importer_sha256:
        raise ValueError('importer changed during preparation; no verified manifest written')
    manifest = {'version': 'lentimpra_grouped_v1', 'source_revision': provenance['revision'],
        'importer_sha256': importer_sha256,
        'source_provenance_sha256': sha256_file(raw / 'provenance.json'), 'cells': CELLS,
        'contexts': ['agarwal2025:lentiMPRA:' + c for c in CELLS], 'per_cell': reports,
        'rows': len(frame), 'split_counts': frame['split'].value_counts().to_dict(),
        'split_context_counts': frame.groupby(['split', 'cell']).size().to_dict(),
        'data_sha256': sha256_file(out / 'data.parquet'),
        'split_policy': 'GRCh38 train excludes7/13/19/21/X; validation19/21/X; test7/13; '
                        'overlapping loci and exact/RC identities grouped; unknown coordinates quarantined',
        'published_fold_policy': 'fold1 test/fold2 validation; preserved separately plus grouped purge view',
        'pair_target_policy': 'mean measured physical orientations; ignore copied-label augmentation; '
                              'preserve and audit supplied averaged targets; incomplete pairs excluded from paired scoring',
        'measurement_version_policy': 'pinned author model-training tables supply targets; ENCODE BEDs supply '
                                      'GRCh38 coordinates only; their activity values are audited, not substituted',
        'gosai_heldout_metadata_hashes': deny_sources, 'gosai_heldout_exact_rc_train_rows_quarantined': int(denied.sum()),
        'gosai_activity_columns_read': False, 'license': 'CC-BY-4.0 author data; ENCODE released data policy',
        'redistribution': 'no', 'license_status': 'LOCAL_USE', 'clinical_use': False}
    manifest['split_context_counts'] = {f'{s}/{c}': int(v) for (s, c), v in manifest['split_context_counts'].items()}
    atomic_json(out / 'manifest.json', manifest)
    return manifest
