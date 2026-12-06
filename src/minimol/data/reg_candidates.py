"""Unmeasured sequence candidates, explicitly separate from experimental labels."""
import hashlib

import numpy as np


def generate_candidates(frame, *, seeds=16, variants_per_seed=8, seed=11, max_rows=10000):
    if seeds < 1 or variants_per_seed < 1 or seeds * variants_per_seed > max_rows:
        raise ValueError('candidate count exceeds explicit positive budget')
    selected = frame.loc[frame['split'] == 'train'].sort_values(['canonical_hash', 'context_id'])
    selected = selected.drop_duplicates(['canonical_hash', 'context_id']).head(seeds)
    rng = np.random.default_rng(seed)
    result = []
    for row in selected.itertuples():
        sequence = row.sequence
        positions = [i for i, base in enumerate(sequence) if base in 'ACGT']
        possible = [(i, alt) for i in positions for alt in 'ACGT' if alt != sequence[i]]
        choice = rng.choice(len(possible), size=min(variants_per_seed, len(possible)), replace=False)
        for index in choice:
            position, alt = possible[index]
            candidate = sequence[:position] + alt + sequence[position+1:]
            result.append({'candidate_id': hashlib.sha256((row.context + ':' + candidate).encode()).hexdigest(),
                'sequence': candidate, 'reference_sequence': sequence, 'context': row.context,
                'context_id': int(row.context_id), 'parent_object_id': row.object_id,
                'parent_group_id': row.group_id, 'position_zero_based': position,
                'reference_base': sequence[position], 'alternative_base': alt,
                'label_kind': 'unmeasured_candidate', 'experimental_activity': None,
                'source_split': 'train', 'generator_seed': seed})
    return result
