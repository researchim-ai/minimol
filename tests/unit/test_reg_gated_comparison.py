import copy

import numpy as np
import pytest

from minimol.evaluation.reg_gated_comparison import compare_gated


def fixture():
    return {'sequence_hash': np.array(['a', 'b', 'c']), 'groups': np.array(['g1', 'g1', 'g2']),
            'y': np.zeros((3, 1)), 'mask': np.ones((3, 1), bool), 'errors': np.array([.1, .2, .3]),
            'report': {'data_sha256': 'x', 'split_version': 'v', 'held_out_thresholds': [0.],
                       'per_assay': {'A': {'n': 3, 'mae': .4}}, 'epochs_ran': 20}}


def test_known_improvement_and_identical_models():
    ref = fixture()
    same = compare_gated(ref, ref)
    assert same['descriptive_brier_delta_ci975'] == [0., 0.]
    cand = copy.deepcopy(ref)
    cand['errors'] -= .02
    cand['report']['per_assay']['A']['mae'] = .36
    result = compare_gated(cand, ref)
    assert result['relative_brier_gain'] == pytest.approx(.1)
    assert result['relative_macro_mae_gain'] == pytest.approx(.1)
    np.testing.assert_allclose(result['descriptive_brier_delta_ci975'], [-.02, -.02])


def test_reject_misaligned_data_and_thresholds():
    ref = fixture()
    cand = copy.deepcopy(ref)
    cand['sequence_hash'] = cand['sequence_hash'][::-1]
    with pytest.raises(ValueError, match='objects differ'):
        compare_gated(cand, ref)
    cand = copy.deepcopy(ref)
    cand['report']['held_out_thresholds'] = [1.]
    with pytest.raises(ValueError, match='protocol differs'):
        compare_gated(cand, ref)
