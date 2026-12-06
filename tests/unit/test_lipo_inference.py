import json

import numpy as np
import pytest
import torch

from minimol import lipo_inference as native
from minimol import research_lipo as lipo
from minimol.research_lipo_assessment import paired_intervals
from minimol.tracking import sha256_file


def manifest(tmp_path):
    x, _ = lipo.features(["CCO", "CCN"])
    state = lipo.state_from_train(x, np.array([1., 2.], np.float32))
    torch.save(lipo.Lipo().state_dict(), tmp_path / "seed11.pt")
    report = dict(schema="minimol_lipo_bundle_v1", kind="neural", state=state,
                  code_sha256=sha256_file(native.__file__), network_code_sha256=sha256_file(lipo.__file__),
                  members=[dict(file="seed11.pt", seed=11, sha256=sha256_file(tmp_path / "seed11.pt"))])
    (tmp_path / "report.json").write_text(json.dumps(report))
    return report


def test_relocated_bundle_invalid_fallback_and_weight_tamper(tmp_path):
    report = manifest(tmp_path)
    result = native.predict(tmp_path, [dict(smiles="CCO"), dict(smiles="invalid")])
    assert result[1]["value"] == report["state"]["train_median"]
    assert result[1]["fallback"] == "fixed_train_median"
    with pytest.raises(ValueError, match="only smiles"):
        native.predict(tmp_path, [dict(smiles="CCO", Y=1)])
    (tmp_path / "seed11.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash changed"):
        native.predict(tmp_path, [dict(smiles="CCO")])


def test_bundle_rejects_path_escape(tmp_path):
    report = manifest(tmp_path)
    report["members"][0]["file"] = "../seed11.pt"
    (tmp_path / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="path"):
        native.load(tmp_path)


def test_cluster_bootstrap_reports_error_difference_with_correct_sign():
    y = np.array([1., 2., 3., 4.])
    predictions = {name: y + 1 for name in ["ridge", "extra_trees", "tanimoto5", "clogp", "median"]}
    predictions["ensemble"] = y.copy()
    result = paired_intervals(y, predictions, ["a", "a", "b", "b"], repeats=30)
    assert all(r["ci95"] == [-1., -1.] and r["mae_difference"] == -1 for r in result.values())
