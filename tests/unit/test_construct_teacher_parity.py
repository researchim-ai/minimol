import numpy as np
import pytest

from minimol.training.construct_teacher_parity import check_parity


def test_numeric_parity_allows_tiny_local_rounding_with_unchanged_metrics():
    saved = np.ones((10000,3))
    actual = saved.copy()
    actual[0,0] += .0027
    result = check_parity(actual,saved,np.zeros_like(saved))
    assert result['max_abs_prediction_delta']==pytest.approx(.0027)
    assert max(result['per_cell_mae_delta'])<1e-5


def test_numeric_parity_rejects_shift_wrong_shape_and_nonfinite_values():
    saved = np.ones((100,3))
    with pytest.raises(ValueError,match='export parity'):
        check_parity(saved+.0002,saved,np.zeros_like(saved))
    with pytest.raises(ValueError,match='shape'):
        check_parity(saved[:99],saved,saved)
    actual = saved.copy()
    actual[0,0] = np.nan
    with pytest.raises(ValueError,match='nonfinite'):
        check_parity(actual,saved,saved)
