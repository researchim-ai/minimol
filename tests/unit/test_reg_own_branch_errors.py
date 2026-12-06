import numpy as np
import pytest

from minimol.evaluation.reg_own_branch_errors import describe


def test_complementarity_oracle_and_error_accounting():
    y = np.array([[0., 0., 0.], [1., 1., 1.], [3., 3., 3.]])
    a = y + np.array([[1.], [0.], [-1.]])
    b = y + np.array([[-1.], [1.], [0.]])
    r = describe(a, b, y, np.array([100, 160, 200]))
    s = r["strata"]
    assert s["all"]["metrics"]["cached_equal_mean"]["mae"] == pytest.approx(1/3)
    assert s["all"]["diagnostic_target_selected_row_oracle_mae"] == pytest.approx(1/3)
    assert r["oracle_deployable"] is False
    assert sum(s[k]["metrics"]["cached_equal_mean"]["share_total_squared_error"] for k in ["weak", "moderate", "strong"]) == pytest.approx(1)
    assert s["all"]["opposite_signed_error_fraction"] == pytest.approx(1/3)


def test_rejects_unaligned_and_nonfinite_data():
    y = np.ones((3, 3))
    with pytest.raises(ValueError):
        describe(y[:2], y, y, [200]*3)
    with pytest.raises(ValueError):
        describe(y*np.nan, y, y, [200]*3)
