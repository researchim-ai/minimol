"""Label-free chromosome/sequence leakage audit and conservative locus grouping."""
from __future__ import annotations

import re

from minimol.data.sequences import reverse_complement, sequence_hash

LOCUS = re.compile(r'^(?:chr)?([0-9XY]+):(\d+)')


def chrom(value):
    return str(value).removeprefix('chr').upper()


def audit_holdout_metadata(training, holdout):
    required = {'sequence_hash', 'sequence', 'chromosome', 'group_id'}
    if not required <= set(training) or not required <= set(holdout) or training.empty or holdout.empty:
        raise ValueError('complete train/holdout metadata required')
    train_chrom = {chrom(v) for v in training['chromosome']}
    test_chrom = {chrom(v) for v in holdout['chromosome']}
    if train_chrom & test_chrom or any(v in {'', 'NAN', 'NONE', 'UNKNOWN'} for v in train_chrom | test_chrom):
        raise ValueError('official holdout chromosomes overlap training or are missing')
    train_keys = set()
    for row in training.drop_duplicates('sequence_hash').itertuples(index=False):
        key = sequence_hash(row.sequence)
        if key != row.sequence_hash:
            raise ValueError('training sequence hash differs from normalized sequence')
        train_keys.add(key)
        train_keys.add(sequence_hash(reverse_complement(row.sequence)))
    objects = holdout.drop_duplicates(['sequence_hash', 'group_id', 'chromosome']).sort_values(
        ['chromosome', 'group_id', 'sequence_hash']).reset_index(drop=True)
    parent = list(range(len(objects)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(b)] = find(a)

    intervals, owners = {}, {}
    for index, row in enumerate(objects.itertuples(index=False)):
        key = sequence_hash(row.sequence)
        rc = sequence_hash(reverse_complement(row.sequence))
        if key != row.sequence_hash or key in train_keys or rc in train_keys:
            raise ValueError('holdout contains train/RC duplicate or invalid sequence hash')
        match = LOCUS.match(str(row.group_id))
        if match is None or chrom(match.group(1)) != chrom(row.chromosome):
            raise ValueError('holdout locus cannot be grouped without unverified coordinates')
        position, width = int(match.group(2)), len(row.sequence)
        # Cover both start- and centre-coordinate conventions conservatively.
        intervals.setdefault(chrom(row.chromosome), []).append((position-width, position+width, index))
        for digest in [key, rc]:
            if digest in owners:
                union(index, owners[digest])
            owners[digest] = index
    for values in intervals.values():
        end, owner = None, None
        for start, right, index in sorted(values):
            if end is not None and start < end:
                union(index, owner)
                end = max(end, right)
            else:
                end, owner = right, index
    groups = {row.sequence_hash: f'holdout-component:{find(index)}'
              for index, row in enumerate(objects.itertuples(index=False))}
    return groups, {'status': 'PASS', 'training_chromosomes': sorted(train_chrom),
        'holdout_chromosomes': sorted(test_chrom), 'holdout_sequences': len(groups),
        'holdout_groups': len(set(groups.values())), 'exact_or_rc_training_overlap': 0,
        'labels_read': False, 'group_rule': 'Connected overlapping conservative[position-length,position+length) intervals and exact/RC identities.',
        'scope': 'Chromosome and exact/RC disjointness; no broad sequence-homology independence claim.'}
