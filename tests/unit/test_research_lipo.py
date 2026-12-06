import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesRegressor

from minimol import research_lipo as lipo


def test_descriptor_identity_and_invalid_mask():
    x, valid = lipo.features(["CCO", "OCC", "bad-smiles"])
    assert valid.tolist() == [True, True, False]
    np.testing.assert_array_equal(x[0], x[1])
    assert x.shape == (3, 2056) and x[0, 2048] > 40


def test_normalization_is_train_only_and_decode_inverts_target_transform():
    x, valid = lipo.features(["CCO", "CCN", "c1ccccc1"])
    assert valid.all()
    y = np.array([1., 2., 3.], np.float32)
    state = lipo.state_from_train(x, y)
    residual = (y - x[:, 2049] - state["residual_mean"]) / state["residual_scale"]
    np.testing.assert_allclose(lipo.decode(x, residual, state), y, atol=1e-6)
    original = state.copy()
    foreign, _ = lipo.features(["CCCCCCCCCCCCCCCCCCCCCC"])
    lipo.normalize(foreign, state)
    assert state == original


def test_numeric_tree_export_matches_sklearn_on_new_rows():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 8)).astype(np.float32)
    y = x[:, 0] ** 2 + x[:, 3]
    estimator = ExtraTreesRegressor(n_estimators=7, min_samples_leaf=2, random_state=11).fit(x, y)
    unseen = rng.normal(size=(31, 8)).astype(np.float32)
    arrays = lipo.forest_arrays(estimator)
    np.testing.assert_allclose(lipo.forest_predict(arrays, unseen), estimator.predict(unseen), atol=1e-12)


def test_regression_metrics_do_not_replace_mae_with_rmse():
    values = lipo.metrics([0., 0.], [0., 2.])
    assert values["mae"] == 1 and values["rmse"] == pytest.approx(np.sqrt(2))
    assert values["spearman"] is None
    with pytest.raises(ValueError):
        lipo.metrics([0, 1], [float("nan"), 2])


def test_development_reads_only_pinned_train_and_validation(tmp_path, monkeypatch):
    from minimol.tracking import sha256_file

    frames = [pd.DataFrame(dict(Drug=["CCO", "CCN"], Y=[1., 2.], canonical=["CCO", "CCN"], group=["a", "b"])),
              pd.DataFrame(dict(Drug=["CCCl", "CCBr"], Y=[3., 4.], canonical=["CCCl", "CCBr"], group=["c", "d"]))]
    for split, frame in zip(["train", "validation"], frames, strict=True):
        frame.to_csv(tmp_path / f"{split}.csv", index=False)
    report = dict(files={f"{s}.csv": sha256_file(tmp_path / f"{s}.csv") for s in ["train", "validation"]})
    monkeypatch.setattr(lipo, "protocol", lambda _: ({}, tmp_path, report))
    original = pd.read_csv
    observed = []

    def guarded(path, **kwargs):
        assert path.name in {"train.csv", "validation.csv"}
        observed.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    lipo.development("unused")
    assert observed == ["train.csv", "validation.csv"]
