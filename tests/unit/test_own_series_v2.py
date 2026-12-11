"""Extended own-series registry, explicit research flags and panel/ranking semantics."""

import json
from pathlib import Path

import pytest

from minimol import own_series_v2 as series


@pytest.fixture
def catalog(tmp_path):
    value = json.loads(series.DEFAULT_REGISTRY.read_text())
    (tmp_path / "registry.json").write_text(json.dumps(value))
    return tmp_path, value


def test_catalog_modes_and_optional_bbb_are_explicit(catalog):
    root, _ = catalog
    result = series.list_profiles(root)
    assert (result["families"], result["task_contracts"], result["inference_profiles"]) == (
        6,
        12,
        23,
    )
    assert result["carbon_required"] is False
    bbb = next(p for p in result["profiles"] if p["id"] == "bbb-single")
    assert bbb["scientific_status"] == "NO_CONFIRMED_PRIMARY_GAIN"
    assert "unconfirmed" in bbb["limitations"]
    assert not any(p["local_manifest_present"] for p in result["profiles"])


def test_catalog_identity_rejects_mislabeled_size(catalog):
    root, r = catalog
    r["extras"]["gb1-single"]["active_parameters"] = 20000
    (root / "registry.json").write_text(json.dumps(r))
    with pytest.raises(ValueError, match="identity"):
        series.registry(root)


def test_metadata_inspection_does_not_deserialize_tensors(catalog):
    root, _ = catalog
    folder = root / "models/gb1-single"
    folder.mkdir(parents=True)
    weight = folder / "seed11.pt"
    weight.write_bytes(b"not a tensor")
    report = dict(
        schema="minimol_gb1_rank_bundle_v1",
        parameters=19073,
        inference_code_sha256=series.core.sha(
            Path(series.__file__).parent / "gb1_rank_inference.py"
        ),
        code_pins={},
        files={"seed11.pt": series.core.sha(weight)},
        members=[dict(file="seed11.pt", seed=11)],
        aggregation="equal_value_mean",
    )
    (folder / "report.json").write_text(json.dumps(report))
    result = series.inspect(root, "gb1-single")
    assert result["tensor_deserialization"] is False
    weight.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        series.inspect(root, "gb1-single")


def test_native_replay_preserves_null_flags_and_rejects_nonfinite():
    row = dict(probability=None, logbb=None, valid_structure=False, reason="invalid_structure")
    assert series.compare_rows([row], [row]) == 0
    for other in [dict(row, probability=0), dict(row, valid_structure=True), {}]:
        with pytest.raises(ValueError):
            series.compare_rows([other], [row])
    for value in [float("nan"), float("inf"), True]:
        with pytest.raises(ValueError):
            series.compare_rows([dict(value=value)], [dict(value=0.1)])
    with pytest.raises(ValueError):
        series.compare_rows([dict(value=0.1)], [dict(value=float("nan"))])


def test_molecule_panel_retains_rows_and_bbb_requires_opt_in(monkeypatch):
    calls = []

    def predict(root, profile, payload):
        calls.append(profile)
        smiles = [p["smiles"] for p in payload] if isinstance(payload, list) else payload["smiles"]
        return dict(
            predictions=[
                dict(
                    valid_structure=bool(s),
                    fallback=None if s else "fixed_train_prior",
                    probability=0.2,
                )
                for s in smiles
            ]
        )

    monkeypatch.setattr(series, "predict", predict)
    records = [dict(id="valid", smiles="CCO"), dict(id="invalid", smiles="")]
    result = series.panel("unused", records)
    assert len(calls) == 7 and "bbb-single" not in calls
    assert [r["id"] for r in result["records"]] == ["valid", "invalid"]
    assert all(not p["valid_structure"] for p in result["records"][1]["properties"].values())
    assert result["automatic_ranking"] is False
    result = series.panel("unused", records, ensemble=True, include_bbb=True)
    assert result["includes_unconfirmed_bbb_screen"] is True
    assert calls[-1] == "bbb-single" and calls[-8] == "solv-ensemble"
    with pytest.raises(ValueError, match="unique"):
        series.panel("unused", [records[0], records[0]])
    with pytest.raises(ValueError, match="boolean"):
        series.panel("unused", records, ensemble=1)


def test_panel_rejects_dropped_native_rows(monkeypatch):
    monkeypatch.setattr(series, "predict", lambda *args: dict(predictions=[]))
    with pytest.raises(ValueError, match="dropped"):
        series.panel("unused", [dict(id="a", smiles="CCO")])


def test_variant_ranking_stable_ties_and_native_flags(monkeypatch):
    records = [dict(amino_acids=x, assay_id="SPG1_STRSG_Wu_2016") for x in ["VDGV", "ADGV", "VDGA"]]
    monkeypatch.setattr(
        series,
        "predict",
        lambda *args: dict(
            profile_id="gb1-single",
            predictions=[
                dict(prediction=0.1, wild_type_not_in_training=True),
                dict(prediction=0.9, wild_type_not_in_training=False),
                dict(prediction=0.9, wild_type_not_in_training=False),
            ],
        ),
    )
    result = series.rank_variants("unused", records)
    assert [r["input_index"] for r in result["ranked"]] == [1, 2, 0]
    assert result["ranked"][-1]["wild_type_not_in_training"]
    assert "four-site" in result["scope"]


def test_original_package_dispatch_remains_available(tmp_path, capsys):
    from minimol.lab import main

    r = json.loads(series.core.DEFAULT_REGISTRY.read_text())
    (tmp_path / "registry.json").write_text(json.dumps(r))
    assert main(["series", "list", "--root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["inference_profiles"] == 18
