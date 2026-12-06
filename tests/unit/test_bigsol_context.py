import json

import numpy as np
import pandas as pd
import pytest

from minimol import research_bigsol_data as data
from minimol.hub import core
from minimol.research_bigsol_baseline import features
from minimol.tracking import sha256_file


def test_context_preparation_separates_outcome_derived_flags_and_holdout(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(data, "WORKSPACE", tmp_path)
    raw = tmp_path / "raw"
    raw.mkdir()
    measured, methods, forms = [], [], []
    for i in range(1, 81):
        s, publication = 'C'*i, f"10.1000/a{i}"
        for _ in range(30):
            measured.append(dict(SMILES_Solute=s, SMILES_Solvent="O", Source=publication, solid_form_label="",
                Temperature_K="298.15", **{"Solubility(mole_fraction)": ".01", "LogS(mole_fraction)": "-2"}))
        methods.append(dict(doi=publication, solubility_type="equilibrium", method="hplc_static"))
        forms.append(dict(doi=publication, SMILES_Solute=s, solid_form_label="", solid_phase_control="xrd_before_after",
                          phase_change_observed="none", solid_form="unspecified"))
    for name, records in [("BigSolDBv2.2.csv", measured), ("BigSolDBv2.2_methods.csv", methods),
                          ("BigSolDBv2.2_solid_forms.csv", forms)]:
        pd.DataFrame(records).to_csv(raw/name, index=False)
    (raw / "report.json").write_text(json.dumps(dict(license="CC-BY-4.0")))
    monkeypatch.setattr(data, "verify", lambda _: (raw, dict(license="CC-BY-4.0")))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(schema="minimol_bigsol_data_config_v2", source="raw",
        source_report_sha256=sha256_file(raw/"report.json"), split="compound_scaffold_hash_v1")))
    out = tmp_path / "artifacts/data"
    report = data.prepare(config, out)
    assert report["status"].startswith("READY_")
    assert report["exact_duplicate_measurement_rows"] == 2400
    families = []
    for role in ["train", "validation", "holdout"]:
        inputs = pd.read_parquet(out/f"{role}_inputs.parquet")
        assert not {"value", "reported_mole_fraction", "duplicate_condition_and_value"} & set(inputs.columns)
        families.append(set(inputs.family_id))
    assert not families[0]&families[1] and not families[0]&families[2] and not families[1]&families[2]
    original = data.pd.read_parquet

    def guarded(path, **kwargs):
        assert 'holdout' not in str(path)
        return original(path, **kwargs)

    monkeypatch.setattr(data.pd, "read_parquet", guarded)
    _, parts = data.load("artifacts/data")
    assert set(parts) == {"train", "validation"}


def test_metadata_join_does_not_multiply_rows_on_ambiguous_protocol():
    main = pd.DataFrame([dict(Source="https://doi.org/10.1000/x", SMILES_Solute="CCO", SMILES_Solvent="O",
                              solid_form_label="Form I", source_row=0)])
    methods = pd.DataFrame([dict(doi="10.1000/x", method="a"),dict(doi="10.1000/x",method="b")])
    forms = pd.DataFrame([dict(doi="10.1000/x",SMILES_Solute="CCO",solid_form_label="form i")])
    joined, _, stats = data.join_metadata(main,methods,forms)
    assert len(joined)==1 and joined.ambiguous_metadata.iloc[0]
    assert stats["ambiguous_method_keys"]==1


def test_baseline_features_ignore_labels_source_ids_and_preserve_temperature():
    row=dict(solute_smiles="CCO",solvent_smiles="O",temperature_K=298.15,
             solubility_type="equilibrium",solid_phase_control="xrd_before_after",phase_change_observed="none")
    a=features([row])
    b=features([row | dict(value=999.,publication_id="different",solid_form_label="unrelated")])
    np.testing.assert_array_equal(a,b)
    assert not np.array_equal(a,features([row|dict(temperature_K=350.)]))
    with pytest.raises(ValueError):
        features([row|dict(phase_change_observed="not_checked")])
