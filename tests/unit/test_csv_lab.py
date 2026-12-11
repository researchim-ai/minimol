import json
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest

from minimol import lab
from minimol import lab_runtime as rt


def config(task="regression", **overrides):
    fields = dict(
        task=task,
        target="y",
        features=["x", "z"],
        smiles=None,
        group=None,
        split="role",
        metric=None,
        units="assay_units",
        endpoint="fixture",
        seed=11,
    )
    fields.update(overrides)
    return lab.contract(Namespace(**fields))


def sample(tmp_path, binary=False):
    n = 100
    x = np.arange(n, dtype=float)
    z = x % 2
    frame = pd.DataFrame(
        dict(x=x, z=z, y=z if binary else 2 * x + 3, role=["train"] * 80 + ["validation"] * 20)
    )
    p = tmp_path / "input.csv"
    frame.to_csv(p, index=False)
    return p, frame


def test_train_only_normalization_portable_regression_and_no_overwrite(tmp_path):
    p, frame = sample(tmp_path)
    out = tmp_path / "run"
    r = lab.train(p, out, config())
    assert r["selected_model"] == "linear"
    assert r["audit"]["dropped_rows"] == 0
    assert r["test_labels_read"] is False
    assert r["models"]["linear"]["metrics"]["mae"] < 2.0
    m, a = rt.load_bundle(out / "linear")
    assert a["mean"][0] == np.mean(frame.x[:80])
    assert a["mean"][0] != np.mean(frame.x)
    p.unlink()  # Inference does not need the training CSV or target column.
    values = rt.predict(out / "linear", frame[["x", "z"]].iloc[80:])
    assert len(values) == 20
    assert np.abs(values - frame.y.iloc[80:].to_numpy()).mean() < 2.0
    p, frame = sample(tmp_path)
    digest = rt.sha(out / "report.json")
    with pytest.raises(FileExistsError):
        lab.train(p, out, config())
    assert rt.sha(out / "report.json") == digest


def test_binary_exports_and_selection_use_validation_only(tmp_path):
    p, frame = sample(tmp_path, True)
    out = tmp_path / "run"
    r = lab.train(p, out, config("binary"))
    assert set(r["models"]) == {"constant", "linear", "extra_trees"}
    for name in r["models"]:
        assert r["models"][name]["export_max_absolute_error"] <= 1e-10
        pred = rt.predict(out / name, frame.iloc[80:])
        assert np.all((0 <= pred) & (pred <= 1))
    primary = r["contract"]["primary_metric"]
    assert r["models"][r["selected_model"]]["metrics"][primary] == max(
        v["metrics"][primary] for v in r["models"].values()
    )


def test_scaffold_or_identity_cannot_cross_explicit_split(tmp_path):
    p = tmp_path / "molecules.csv"
    pd.DataFrame(
        dict(
            smiles=["c1ccccc1", "CCO", "Cc1ccccc1", "CCC"],
            y=[0.0, 1.0, 0.0, 1.0],
            role=["train", "train", "validation", "validation"],
        )
    ).to_csv(p, index=False)
    with pytest.raises(ValueError, match="leakage"):
        lab.prepare(p, config(features=None, smiles="smiles"))


def test_user_groups_and_duplicate_features_are_connected(tmp_path):
    p, frame = sample(tmp_path)
    frame["batch"] = "separate_" + frame.index.astype(str)
    frame.loc[80, "batch"] = frame.loc[0, "batch"]
    frame.to_csv(p, index=False)
    with pytest.raises(ValueError, match="leakage"):
        lab.prepare(p, config(group="batch"))
    frame.loc[80, ["x", "z"]] = frame.loc[0, ["x", "z"]].to_numpy()
    frame.to_csv(p, index=False)
    with pytest.raises(ValueError, match="leakage"):
        lab.prepare(p, config())


def test_bad_csv_and_target_leakage_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        config(features=["x", "y"])
    p = tmp_path / "bad.csv"
    for text in ["x,x\n1,2\n", "x,y\n1,2,3\n"]:
        p.write_text(text)
        with pytest.raises(ValueError):
            rt.read_csv(p)
    p, frame = sample(tmp_path)
    frame.loc[0, "x"] = np.inf
    frame.to_csv(p, index=False)
    with pytest.raises(ValueError, match="finite"):
        lab.prepare(p, config())
    frame.loc[0, "x"] = 0.0
    frame.loc[80, "role"] = "test"
    frame.to_csv(p, index=False)
    with pytest.raises(ValueError, match="no test"):
        lab.prepare(p, config())


def test_tree_traversal_matches_sklearn_float32_input_semantics():
    a = dict(
        mean=np.zeros(1),
        scale=np.ones(1),
        roots=np.array([0]),
        left=np.array([1, -1, -1]),
        right=np.array([2, -1, -1]),
        feature=np.array([0, -2, -2]),
        threshold=np.array([1 + 5e-9, -2, -2]),
        value=np.array([0.5, 0.0, 1.0]),
    )
    assert rt.numeric_predict(a, np.array([[1 + 1e-8]]), "extra_trees", True).item() == 0.0


def test_integrity_and_compare_scope(tmp_path):
    p, _ = sample(tmp_path)
    first, second = tmp_path / "first", tmp_path / "second"
    lab.train(p, first, config())
    lab.train(p, second, config(seed=29))
    assert lab.compare(first, second)["comparable"]
    third = tmp_path / "third"
    lab.train(p, third, config(units="different_unit"))
    assert lab.compare(first, third)["differences"] == ["contract.units"]
    (first / "linear/model.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        lab.read_run(first)


def test_journal_does_not_treat_missing_manifest_as_complete(tmp_path, capsys):
    run = tmp_path / "orphan"
    run.mkdir()
    lab.write(run / "status.json", dict(status="COMPLETED_DEVELOPMENT_COMPARISON"))
    assert lab.main(["runs", "--root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)[0]["status"] == "INCOMPLETE_NO_MANIFEST"


def test_reproduction_binds_source_bytes_recipe_and_environment(tmp_path):
    p, _ = sample(tmp_path)
    first, replay = tmp_path / "first", tmp_path / "replay"
    a = lab.train(p, first, config())
    b = lab.reproduce(first, p, replay)
    assert b["reproduced_from_report_sha256"] == rt.sha(first / "report.json")
    assert a["models"] == b["models"]
    assert a["split_identity"] == b["split_identity"]
    p.write_text(p.read_text() + "\n")
    with pytest.raises(ValueError, match="source bytes"):
        lab.reproduce(first, p, tmp_path / "different")


def test_incomplete_payload_cannot_be_a_verified_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    lab.write(run / "manifest.json", dict(schema="minimol_csv_lab_run_integrity_v1", files={}))
    with pytest.raises(ValueError, match="complete"):
        lab.read_run(run)


def test_automatic_group_split_is_label_independent_and_estimator_seed_independent(tmp_path):
    p, frame = sample(tmp_path)
    _, _, roles, _, _ = lab.prepare(p, config(split=None))
    frame["y"] = -frame["y"] + 10000
    frame.to_csv(p, index=False)
    _, _, changed, _, _ = lab.prepare(p, config(split=None, seed=47))
    assert np.array_equal(roles, changed)
