import json

import numpy as np
import pandas as pd

from minimol import research_b3db_external as external
from minimol.hub import core
from minimol.tracking import sha256_file


def test_external_audit_does_not_decode_outcomes(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(external, "WORKSPACE", tmp_path)
    raw = tmp_path / "raw"
    (raw / "B3DB").mkdir(parents=True)
    for role, name, smiles in [("classification", "B3DB_classification.tsv", "CCN"),
                               ("regression", "B3DB_regression.tsv", "CCC"),
                               ("external", "B3DB_classification_external.tsv", "N#N")]:
        pd.DataFrame([dict(SMILES=smiles, CID=role, reference="R1", logBB="DO_NOT_PARSE",
                           **{"BBB+/BBB-": "DO_NOT_PARSE"})]).to_csv(raw / "B3DB" / name, sep="\t", index=False)
    monkeypatch.setattr(external, "verify", lambda _: (raw, {}))
    data = tmp_path / "artifacts/data"
    data.mkdir(parents=True)
    for role, smiles in [("train", "CCN"), ("validation", "CCC"), ("holdout", "CCCl")]:
        np.savez(data / f"{role}_inputs.npz", smiles=[smiles])
    old = tmp_path / "data/raw/tdc_admet/admet_group/bbb_martins"
    old.mkdir(parents=True)
    for name in ["train_val.csv", "test.csv"]:
        pd.DataFrame(dict(Drug=["CCO"], Y=["DO_NOT_PARSE"])).to_csv(old / name, index=False)
    report = dict(config=dict(raw="raw"), files={p.name: sha256_file(p) for p in data.iterdir()},
                  previous_bbb_pins={p.name: sha256_file(p) for p in old.iterdir()})
    (data / "report.json").write_text(json.dumps(report))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(schema="minimol_b3db_external_audit_config_v1", similarity_threshold=.8,
        data="artifacts/data", data_report_sha256=sha256_file(data / "report.json"))))
    original = external.pd.read_csv

    def guarded(path, **kwargs):
        assert set(kwargs["usecols"]) in [{"SMILES", "CID", "reference"}, {"Drug"}]
        return original(path, **kwargs)

    monkeypatch.setattr(external.pd, "read_csv", guarded)
    result = external.audit(config, tmp_path / "artifacts/result.json")
    assert result["external_rows"] == 1
    assert result["external_labels_read"] is False
    assert result["other_labels_read"] is False
