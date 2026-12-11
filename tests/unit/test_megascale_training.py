import numpy as np
import pytest

from minimol.megascale_training import components, select, summarize, weights


def test_hierarchical_weights_equalize_components_then_references():
    ids = np.array(["a"] * 4 + ["b"] * 2 + ["c"] * 6)
    mapping = dict(a="g1", b="g1", c="g2")
    w = weights(ids, mapping)
    assert w.mean() == pytest.approx(1)
    assert w[ids == "a"].sum() == pytest.approx(3)
    assert w[ids == "b"].sum() == pytest.approx(3)
    assert w[ids == "c"].sum() == pytest.approx(6)
    with pytest.raises(ValueError):
        weights([], mapping)


def test_component_metrics_average_reference_metrics_not_pooled_rows():
    y = np.array([0, 1, 2, 3, 0, 1, 0, 1], float)
    p = y + np.array([0, 0, 0, 0, 2, 2, 3, 3])
    ids = np.array(["a"] * 4 + ["b"] * 2 + ["c"] * 2)
    result = summarize(y, p, ids, dict(a="g1", b="g1", c="g2"))
    assert result["reference"]["macro_mae"] == pytest.approx(5 / 3)
    assert result["component_macro_mae"] == pytest.approx(2)
    assert result["component_macro_spearman"] == pytest.approx(1)


def score(mae, rho=0.6, reference_mae=None):
    return dict(
        component_macro_mae=mae,
        component_macro_spearman=rho,
        reference=dict(macro_mae=mae if reference_mae is None else reference_mae),
    )


def test_gate_requires_strongest_control_and_reference_guard():
    reports = dict(
        ridge=score(0.8), extra_trees=score(0.7), additive_mean=score(0.75), router=score(0.69)
    )
    assert select(reports) == dict(strongest_mae_control="extra_trees", selected="router")
    reports["router"] = score(0.69, reference_mae=0.8)
    assert select(reports)["selected"] is None
    reports["router"] = score(0.6, rho=0.5)
    assert select(reports)["selected"] is None


def test_duplicate_component_references_rejected():
    with pytest.raises(ValueError, match="multiple components"):
        components(dict(fresh_components=[["a"], ["a"]]))
