import numpy as np
import pytest

from minimol.research_bbb_calibration import fit_platt, transform


def test_positive_platt_is_monotone_finite_and_handles_probability_boundaries():
    p = np.linspace(0, 1, 200)
    y = (np.arange(200) % 4 == 0).astype(float)
    state = fit_platt(p, y)
    calibrated = transform(p, state)
    assert state["slope"] >= 0
    assert np.isfinite(calibrated).all()
    assert ((calibrated >= 0) & (calibrated <= 1)).all()
    assert (np.diff(calibrated) >= 0).all()


def test_calibration_rejects_missing_class_and_misaligned_inputs():
    with pytest.raises(ValueError):
        fit_platt(np.ones(40)*.5, np.zeros(40))
    with pytest.raises(ValueError):
        fit_platt(np.ones(40)*.5, np.zeros(41))
