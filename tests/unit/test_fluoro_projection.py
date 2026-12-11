"""Theoretical feature bounds and TRAIN-only normalization for protein-level selection."""

import numpy as np
import pytest

from minimol.fluoro_model import feature
from minimol.fluoro_projection import fit_projection, physical, project


def test_physical_features_stay_bounded_including_wt_and_many_mutations():
    x = np.stack(
        [feature("ACDEFG", "ACDEFG"), feature("ACDEFG", "VCDAFG"), feature("ACDEFG", "YYYYYY")]
    )
    for remove in [False, True]:
        y = physical(x, remove_reference=remove)
        assert y.shape == (3, 601) and np.isfinite(y).all()
        assert np.max(np.abs(y)) <= 1.00001
    y = physical(x)
    assert y[1, :400].sum() == 1
    assert y[1, 440:456].sum() == 1
    assert y[0, -5] == 0 and y[0, -1] == 0


def test_reference_ablation_and_variant_delta_have_explicit_semantics():
    x = np.stack([feature("ACDEFG", "VCDAFG")])
    y = physical(x, remove_reference=True)
    np.testing.assert_array_equal(y[:, 400:420], 0)
    np.testing.assert_array_equal(y[:, 420:440], x[:, 420:440] - x[:, 400:420])
    assert y[0, -3] == 0


def test_physical_transform_does_not_fit_to_protein_distribution():
    a = np.stack([feature("ACDEFG", "VCDEFG")])
    b = np.stack([feature("YYYYYY", "AYYYYY")])
    for variant in ["physical", "physical_no_reference"]:
        state_a = fit_projection(a, variant)
        state_b = fit_projection(b, variant)
        assert state_a == state_b == dict(variant=variant)
        np.testing.assert_array_equal(project(a, state_a), project(a, state_b))


def test_zscore_uses_only_fit_input_and_does_not_mutate_original():
    a = np.stack([feature("ACDEFG", "VCDEFG"), feature("ACDEFG", "ACDAFG")])
    before = a.copy()
    state = fit_projection(a, "train_zscore")
    test = np.stack([feature("YYYYYY", "AAAAAA")])
    saved_mean = state["mean"].copy()
    assert np.isfinite(project(test, state)).all()
    np.testing.assert_array_equal(state["mean"], saved_mean)
    np.testing.assert_array_equal(a, before)
    with pytest.raises(ValueError):
        fit_projection(a, "unregistered")


def test_invalid_feature_contract_rejected():
    with pytest.raises(ValueError, match="finite"):
        physical(np.zeros((2, 600), dtype=np.float32))
    x = np.zeros((1, 601), dtype=np.float32)
    x[0, -5] = 513
    with pytest.raises(ValueError, match="counts"):
        physical(x)


def test_stable_statistics_do_not_invent_variance_in_constant_float32_columns():
    from minimol.fluoro_projection_v2 import fit_projection as stable_fit
    from minimol.fluoro_projection_v2 import project as stable_project

    x = np.zeros((30000, 601), dtype=np.float32)
    x[:, 400] = np.float32(0.0731)
    x[:, -3] = np.float32(2.35)
    state = stable_fit(x, "train_zscore_f64")
    assert state["scale"][400] == 1 and state["scale"][-3] == 1
    assert state["mean"][400] == x[0, 400]
    np.testing.assert_array_equal(stable_project(x, state), 0)
    other = x[:2].copy()
    other[:, 400] = 0.08
    assert np.abs(stable_project(other, state)[:, 400]).max() < 0.01
