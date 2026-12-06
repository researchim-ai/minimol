import numpy as np
import pandas as pd
import pytest

from minimol.data.sequences import reverse_complement
from minimol.data.sharpr import canonical, contained_keys, count_target, grouped_splits


def test_count_normalizers_do_not_fit_held_measurements_and_keep_zeroRNA():
    dna, a, b = np.array([100, 50, 100, 0]), np.array([0, 40, 999, 5]), np.array([1, 50, 999, 5])
    target, mask, normalizer = count_target(dna, a, b, [True, True, False, False])
    changed = a.copy()
    changed[2] = 9999999
    other, _, new_normalizer = count_target(dna, changed, b, [True, True, False, False])
    assert normalizer == new_normalizer
    assert np.array_equal(target[:2], other[:2])
    assert mask.tolist() == [True, True, True, False]
    assert np.isfinite(target).all() and target[0] < target[1]


def test_parent_overlap_and_cross_chromosome_RC_duplicates_purge_train():
    seq = 'A'*145
    f = pd.DataFrame({'parent_id': ['a', 'b', 'c'], 'chromosome': ['1', '1', '7'],
                      'start': [100, 150, 1000], 'end': [395, 445, 1295],
                      'canonical_hash': [canonical(seq), canonical('C'*145), canonical(reverse_complement(seq))]})
    r = grouped_splits(f)
    assert r['group_id'].nunique() == 1
    assert r['split'].tolist() == ['quarantine', 'quarantine', 'test']


def test_containment_detects_145_inside_200_rc_and_short_held_inside_tile():
    rng = np.random.default_rng(3)
    seq = ''.join(rng.choice(list('ACGT'), 145))
    assert contained_keys([seq], ['C'*20+seq+'G'*35]) == {canonical(seq)}
    assert contained_keys([seq], [reverse_complement('C'*20+seq+'G'*35)]) == {canonical(seq)}
    assert contained_keys([seq], [seq[10:100]]) == {canonical(seq)}
    assert contained_keys([seq], ['G'*200]) == set()
    with pytest.raises(ValueError):
        contained_keys([seq], ['A'*10])


def test_gapped_tiling_preserves_actual_positions_without_inventing_missing_DNA():
    from minimol.data.sharpr import validate_tiling
    text = 'ACGT'*74
    assert validate_tiling([0, 2, 3], [text[:145], text[10:155], text[15:160]]) == 28
    with pytest.raises(ValueError):
        validate_tiling([0, 2], [text[:145], 'A'*145])
