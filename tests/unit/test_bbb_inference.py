import json

import pytest
import torch

from minimol import bbb_inference as native
from minimol import research_bbb as bbb
from minimol.tracking import sha256_file


def bundle(tmp_path):
    model = bbb.BBB().eval()
    torch.save(model.state_dict(), tmp_path / "seed11.pt")
    report = dict(schema="minimol_bbb_bundle_v1", aggregation="equal_probability_mean",
                  code_sha256=sha256_file(native.__file__),
                  network_code_sha256=sha256_file(bbb.__file__), train_prior=.7,
                  members=[dict(file="seed11.pt", sha256=sha256_file(tmp_path / "seed11.pt"), seed=11)])
    (tmp_path / "report.json").write_text(json.dumps(report))
    return report


def test_bundle_runs_outside_workspace_without_source_dataset(tmp_path):
    bundle(tmp_path)
    result = native.predict(tmp_path, [dict(smiles="CCO"), dict(smiles="invalid")])
    assert 0 <= result[0]["probability"] <= 1
    assert result[1]["probability"] == .7 and result[1]["fallback"] == "fixed_train_prior"


def test_bundle_blocks_relative_weight_escape_and_tamper(tmp_path):
    report = bundle(tmp_path)
    report["members"][0]["file"] = "../seed11.pt"
    (tmp_path / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="filename"):
        native.load(tmp_path)
    report["members"][0]["file"] = "seed11.pt"
    (tmp_path / "report.json").write_text(json.dumps(report))
    (tmp_path / "seed11.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="weight changed"):
        native.load(tmp_path)
