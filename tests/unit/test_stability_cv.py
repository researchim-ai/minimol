import numpy as np
import pytest

from minimol.stability_cv import gate, route, train_folds


def test_folds_keep_components_and_reject_non_train_assays():
    lock = dict(
        roles={**{f"p{i}": "train" for i in range(10)}, "v": "validation", "t": "test"},
        components=[["p0", "p1"]] + [[f"p{i}"] for i in range(2, 10)] + [["v"], ["t"]],
    )
    assays = {f"p{i}" for i in range(10)}
    folds = train_folds(lock, assays)
    assert folds == train_folds(lock, list(reversed(sorted(assays))))
    assert folds["p0"] == folds["p1"]
    assert set(folds.values()) == set(range(5))
    assert set(folds) == assays
    with pytest.raises(ValueError, match="TRAIN"):
        train_folds(lock, assays | {"v"})
    lock["components"].append(["p0"])
    with pytest.raises(ValueError, match="duplicated"):
        train_folds(lock, assays)


def test_router_uses_counts_not_targets():
    np.testing.assert_array_equal(route([1, 2, 3], [4, 5, 6], [1, 2, 1]), [1, 5, 3])
    with pytest.raises(ValueError):
        route([1], [2], [3])
    with pytest.raises(ValueError):
        route([np.nan], [2], [1])


def test_gate_requires_majority_and_both_metrics():
    baseline = dict(macro_mae=0.7, macro_spearman=0.6)
    better = dict(macro_mae=0.69, macro_spearman=0.595)
    worse = dict(macro_mae=0.71, macro_spearman=0.61)
    good = dict(ridge=baseline, router=better)
    bad = dict(ridge=baseline, router=worse)
    assert gate(good, [good, good, good, bad, bad])["passed"]
    assert not gate(good, [good, good, bad, bad, bad])["passed"]
    assert not gate(
        dict(ridge=baseline, router=dict(macro_mae=0.6, macro_spearman=0.5)), [good] * 5
    )["passed"]
