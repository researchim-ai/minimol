import numpy as np
import pytest

from minimol.protein_stability import metrics, select_development, similarity, split_assays


def test_similarity_indels_and_mismatch():
    assert similarity("ACDEF", "ACDEF") == 1
    assert similarity("ACDEF", "ACXDEF") == pytest.approx(5 / 6)
    assert similarity("AAAA", "CCCC") == 0
    with pytest.raises(ValueError):
        similarity("", "A")


def test_components_never_cross_roles():
    from minimol.fluoro_model import AA

    assays = {f"a{i}": dict(UniProt_ID=f"u{i}", target_seq=a * 20) for i, a in enumerate(AA)}
    assays["duplicate"] = dict(UniProt_ID="other", target_seq="A" * 19 + "C")
    assays["same_uniprot"] = dict(UniProt_ID="u0", target_seq="Y" * 19 + "A")
    result = split_assays(assays)
    assert result == split_assays(dict(reversed(list(assays.items()))))
    assert set(result["roles"].values()) == {"train", "validation", "test"}
    for group in result["components"]:
        assert len({result["roles"][key] for key in group}) == 1
    assert result["roles"]["a0"] == result["roles"]["duplicate"]
    assert result["roles"]["a0"] == result["roles"]["same_uniprot"]


def test_protein_macro_not_pooled():
    y = np.array([0, 1, 2, 0, 1])
    pred = np.array([0, 1, 2, 1, 0])
    report = metrics(y, pred, np.array(["a"] * 3 + ["b"] * 2))
    assert report["macro_spearman"] == pytest.approx(0)
    assert report["macro_mae"] == pytest.approx(0.5)
    assert metrics(y, np.ones(5), np.array(["a"] * 5))["macro_spearman"] is None
    with pytest.raises(ValueError):
        metrics(y, np.array([np.nan] * 5), np.array(["a"] * 5))


def test_selection_rejects_undefined_and_ties_are_stable():
    assert (
        select_development(
            {
                "b": {"macro_spearman": 0.4},
                "a": {"macro_spearman": 0.4},
                "bad": {"macro_spearman": None},
            }
        )
        == "a"
    )
    with pytest.raises(ValueError):
        select_development({"bad": {"macro_spearman": None}})


def test_preparation_locks_roles_before_query_and_excludes_test_labels(tmp_path, monkeypatch):
    import csv
    import importlib.util
    import json
    from pathlib import Path

    import pandas as pd

    from minimol.agent_rna import sha
    from minimol.fluoro_model import AA

    path = Path(__file__).resolve().parents[2] / "scripts/prepare_protein_stability_v1.py"
    spec = importlib.util.spec_from_file_location("stability_prepare_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metadata = []
    inputs = []
    for i, a in enumerate(AA[:10]):
        key = f"x_Tsuboyama_2023_{i}"
        metadata.append(
            dict(
                DMS_id=key,
                UniProt_ID=f"u{i}",
                target_seq=a * 20,
                DMS_total_number_mutants=1,
                raw_DMS_phenotype_name="ddG_ML_float",
                raw_DMS_directionality="1",
            )
        )
        inputs.append(
            dict(
                DMS_id=key,
                target_seq=a * 20,
                mutant=f"{a}1Y",
                mutated_sequence="Y" + a * 19,
                DMS_score=float(i),
            )
        )
    reference = tmp_path / "reference.csv"
    with reference.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata[0])
        writer.writeheader()
        writer.writerows(metadata)
    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"mock pinned source")
    manifest = tmp_path / "source.json"
    manifest.write_text(
        json.dumps(dict(sources=[dict(assets=[dict(path=str(raw), sha256=sha(raw))])]))
    )
    output = tmp_path / "data"
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            dict(
                pins={},
                source_manifest=str(manifest),
                reference=str(reference),
                expected_assays=10,
                edit_similarity_threshold=0.5,
                out=str(output),
            )
        )
    )
    monkeypatch.setattr(module, "CONFIG", config)
    calls = []

    def selected(paths, ids, columns):
        calls.append(columns)
        lock = json.loads((output / "split_lock.json").read_text())
        if "DMS_score" in columns:
            assert (output / "test_rows.json").exists()
            assert all(lock["roles"][key] != "test" for key in ids)
        return pd.DataFrame([r for r in inputs if r["DMS_id"] in ids])[columns]

    monkeypatch.setattr(module, "selected_table", selected)
    module.run()
    assert len(calls) == 2
    assert "DMS_score" not in calls[0]
    assert not (output / "test_targets.npy").exists()
    assert json.loads((output / "prepared.json").read_text())["test_targets_requested"] is False
    with pytest.raises(FileExistsError):
        module.run()


@pytest.fixture
def native_bundle(tmp_path):
    import json

    import torch

    from minimol import protein_stability_inference as inference
    from minimol.agent_rna import sha
    from minimol.fluoro_model import network

    report = dict(
        schema="minimol_stability_development_v1",
        test_assessed=False,
        target_scale=2,
        target_mean=3,
        parameters_single=85377,
    )
    (tmp_path / "report.json").write_text(json.dumps(report))
    model = network()
    for parameter in model.parameters():
        parameter.data.zero_()
    for seed in [11, 29, 47]:
        torch.save(model.state_dict(), tmp_path / f"mlp_seed{seed}.pt")
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(files={p.name: sha(p) for p in tmp_path.iterdir() if p.is_file()}))
    )
    (tmp_path / "inference.json").write_text(
        json.dumps(
            dict(
                schema="minimol_stability_inference_v1",
                inference_runtime_sha256=sha(inference.__file__),
                runtime_sha256={},
                manifest_sha256=sha(tmp_path / "manifest.json"),
                seeds=[11, 29, 47],
                output_units="processed stability score",
            )
        )
    )
    return tmp_path


def test_native_prediction_units_parameters_and_input_validation(native_bundle):
    from minimol.protein_stability_inference import predict

    records = [dict(id="variant", reference="ACDEFG", variant="VCDEFG")]
    single = predict(native_bundle, records, "seed11")[0]
    ensemble = predict(native_bundle, records)[0]
    assert single["stability_score"] == 3
    assert single["parameters"] == 85377
    assert ensemble["parameters"] == 256131
    assert ensemble["seed_disagreement"] == 0
    assert ensemble["research_only"] and not ensemble["disagreement_is_calibrated_uncertainty"]
    with pytest.raises(ValueError, match="matching|equal-length"):
        predict(native_bundle, [dict(id="x", reference="ACD", variant="AC")])
    with pytest.raises(ValueError, match="profile"):
        predict(native_bundle, records, "best_test_seed")


def test_changed_weight_payload_refused(native_bundle):
    from minimol.protein_stability_inference import predict

    (native_bundle / "mlp_seed11.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="payload changed"):
        predict(native_bundle, [dict(id="x", reference="ACDEFG", variant="VCDEFG")])
