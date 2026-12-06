import gzip

import pandas as pd
import pytest

from minimol.data.lentimpra import LEFT, RIGHT, assign_grouped_splits, read_cell, sequence_key
from minimol.data.sequences import reverse_complement


def write_cell(root, *, bad_augmentation=False, wrong_average=False):
    sequence = 'AACG' * 50
    physical = [LEFT + sequence + RIGHT, LEFT + reverse_complement(sequence) + RIGHT]
    rows = []
    for rev in [0, 1]:
        for i, seq in enumerate(physical):
            rows.append({'seq_id': ['peak1', 'peak1_Reversed:'][i],
                         'seq': seq if rev == 0 else reverse_complement(seq),
                         'mean_value': [1., 3.][i], 'fold': 3, 'rev': rev})
    measured = pd.DataFrame(rows)
    if bad_augmentation:
        measured.loc[2, 'mean_value'] = 99.
    measured.to_csv(root / 'K562.tsv', sep='\t', index=False)
    averaged = measured.copy()
    averaged['mean_value'] = 17. if wrong_average else 2.
    averaged.to_csv(root / 'K562_averaged.tsv', sep='\t', index=False)
    with gzip.open(root / 'K562.bed.gz', 'wt') as handle:
        handle.write('chr1\t100\t300\tpeak1\t0\t+\t1\n')
        handle.write('chr1\t100\t300\tpeak1_Reversed:\t0\t-\t3\n')


def test_measured_vs_augmentation_and_averages(tmp_path):
    write_cell(tmp_path, wrong_average=True)
    frame, report = read_cell(tmp_path, 'K562')
    assert len(frame) == 2 and report['augmentation_rows_removed'] == 2
    assert frame['activity'].tolist() == [1., 3.]
    assert frame['pair_activity'].tolist() == [2., 2.]
    assert frame['published_pair_activity'].tolist() == [17., 17.]
    assert report['published_average_mismatch_rows'] == 2
    assert frame['sequence'].str.len().eq(200).all()
    assert frame['canonical_hash'].nunique() == 1
    assert frame['coordinates_known'].all()
    assert frame['published_split'].eq('train').all()


def test_reject_copied_label_corruption(tmp_path):
    write_cell(tmp_path, bad_augmentation=True)
    with pytest.raises(ValueError, match='copied-label'):
        read_cell(tmp_path, 'K562')


def test_shuffled_control_is_not_averaged_into_parent(tmp_path):
    write_cell(tmp_path)
    measured = pd.read_csv(tmp_path / 'K562.tsv', sep='\t')
    sequence = LEFT + 'CCGT'*50 + RIGHT
    extra = pd.DataFrame([{'seq_id': 'peak1_shuffled_0', 'seq': sequence, 'mean_value': 99.,
                           'fold': 3, 'rev': 0},
                          {'seq_id': 'peak1_shuffled_0', 'seq': reverse_complement(sequence),
                           'mean_value': 99., 'fold': 3, 'rev': 1}])
    measured = pd.concat([measured, extra], ignore_index=True)
    measured.to_csv(tmp_path / 'K562.tsv', sep='\t', index=False)
    averaged = measured.copy()
    averaged['mean_value'] = (1 + 3 + 99) / 3
    averaged.to_csv(tmp_path / 'K562_averaged.tsv', sep='\t', index=False)
    frame, _ = read_cell(tmp_path, 'K562')
    parent = frame.loc[frame['element_id'] == 'peak1']
    control = frame.loc[frame['element_id'] == 'peak1_shuffled_0']
    assert parent['pair_activity'].eq(2).all()
    assert control['pair_activity'].eq(99).all()
    assert control['pair_size'].eq(1).all()


def test_groups_purge_cross_chromosome_duplicates_and_overlapping_published_folds():
    records = []
    for obj, key, chrom, start, fold in [('a', 'same', 'chr1', 100, 3),
                                       ('b', 'same', 'chr7', 100, 1),
                                       ('c', 'other', 'chr2', 100, 3),
                                       ('d', 'third', 'chr2', 200, 1),
                                       ('e', 'unknown', None, None, 3)]:
        records.append({'object_id': obj, 'canonical_hash': sequence_key(key),
                        'chromosome': chrom, 'start': start, 'end': start + 200 if start else None,
                        'coordinates_known': chrom is not None, 'pair_size': 2,
                        'published_split': 'test' if fold == 1 else 'train'})
    result = assign_grouped_splits(pd.DataFrame(records)).set_index('object_id')
    assert result.loc['a', 'split'] == 'quarantine'
    assert result.loc['b', 'split'] == 'test'
    assert result.loc['c', 'safe_published_split'] == 'quarantine'
    assert result.loc['c', 'group_id'] == result.loc['d', 'group_id']
    assert result.loc['e', 'split'] == 'quarantine'
