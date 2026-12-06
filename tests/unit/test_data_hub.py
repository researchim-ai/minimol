import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from minimol.hub import core
from minimol.hub.assembly import audit_and_repair, load_assembly, normalize
from minimol.hub.core import Source, catalog, load_lock, make_lock


def source(**updates):
    base = dict(id="tdc.fixture", domain="molecule", title="Unit fixture, not experimental evidence",
                url="https://example.org/source", citation="generated unit fixture", version="v1",
                license="test-fixture", decision="LOCAL_USE", license_evidence="unit test",
                adapter="tdc", endpoint="fixture")
    return Source(**(base | updates))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    return tmp_path


def fixture_payload(workspace):
    p = workspace/"data/raw/fixture.parquet"
    p.parent.mkdir(parents=True)
    smiles = ["CCO", "CCN", "CCC", "COC", "CCCl", "CCBr", "CCF"]
    splits = ["train"]*4 + ["validation"]*2 + ["test"]
    pd.DataFrame([dict(sample_id=str(i), smiles_canonical=s, measurement=float(i)/3,
                       relation="=", data_revision="v1", endpoint="fixture", assay_id="fixture",
                       split=split, units="fixture_units") for i,(s,split) in enumerate(zip(smiles,splits,strict=True))]).to_parquet(p)
    return p


def test_catalog_has_unique_explicit_source_contracts():
    entries = catalog()
    assert len(entries) >= 24
    assert entries["chembl.egfr_ic50"].assay_id
    assert entries["ncbi.refseq"].decision == "REVIEW_REQUIRED"


def test_lock_detects_changed_payload_and_review_gate(workspace):
    p = fixture_payload(workspace)
    lock = workspace/"data/raw/fixture.lock.json"
    make_lock(source(), p, lock)
    _, _, d = load_lock(lock)
    assert d["source"]["version"] == "v1"
    p.write_bytes(p.read_bytes()+b"changed")
    with pytest.raises(ValueError, match="changed"):
        load_lock(lock)
    for s in [source(decision="REVIEW_REQUIRED"), source(version="latest")]:
        with pytest.raises(ValueError):
            make_lock(s, p, workspace/"data/raw/new.lock.json")


def test_lock_identity_and_path_escape_are_rejected(workspace):
    p = fixture_payload(workspace)
    path = workspace/"data/raw/lock.json"
    make_lock(source(), p, path)
    data = json.loads(path.read_text())
    data["source"]["version"] = "v2"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="identity"):
        load_lock(path)
    with pytest.raises(ValueError, match="destination"):
        make_lock(source(), p, workspace/"committed.json")
    alias = workspace/"data/raw/escape"
    alias.symlink_to(workspace)
    with pytest.raises(ValueError, match="destination"):
        make_lock(source(), p, alias/"escape.json")


def test_repair_removes_train_overlap_and_conflicts_preserving_eval():
    frame = pd.DataFrame([
        dict(entity_id=e, group_id=g, split=s, value=v, assay_id="a", endpoint="x", units="u", relation="=")
        for e,g,s,v in [("same","g1","train",1), ("same","g1","validation",2),
                        ("conflict","g2","train",1), ("conflict","g2","train",2),
                        ("valid","g3","train",1), ("eval","g4","test",3)]
    ])
    fixed, quarantine, report = audit_and_repair(frame)
    assert fixed[fixed.split.eq("train")].entity_id.tolist() == ["valid"]
    pd.testing.assert_frame_equal(fixed[~fixed.split.eq("train")].reset_index(drop=True), frame[~frame.split.eq("train")].reset_index(drop=True))
    assert len(quarantine) == 3
    assert report["evaluation_rows_modified"] is False


def test_real_pipeline_contract_and_baseline_never_opens_test(workspace, monkeypatch):
    from minimol.hub.assembly import assemble
    from minimol.hub.learning import predict_baseline, train_baseline

    payload = fixture_payload(workspace)
    lock = workspace/"data/raw/lock.json"
    make_lock(source(), payload, lock)
    dest = workspace/"data/processed/assembly"
    manifest = assemble(lock, dest, include_test=True)
    assert manifest["test_materialized"] is True
    original = pd.read_parquet

    def no_test(path, *a, **kw):
        if Path(path).name == "test.parquet":
            raise AssertionError("baseline opened test labels")
        return original(path, *a, **kw)

    monkeypatch.setattr(pd, "read_parquet", no_test)
    run = workspace/"artifacts/baseline"
    report = train_baseline(dest, run)
    assert report["test_labels_read"] is False
    predicted = predict_baseline(run, [dict(id="x", smiles="CCO")])
    assert np.isfinite(predicted[0]["prediction"])
    assert predicted[0]["kind"] == "model_prediction_not_measurement"
    with pytest.raises(ValueError, match="assay"):
        predict_baseline(run, [dict(smiles="CCO", assay_id="unrelated")])
    (dest/"train.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        load_assembly(dest)
    (run/"model.joblib").write_bytes(b"not trusted weights")
    with pytest.raises(ValueError, match="hash"):
        predict_baseline(run, [dict(smiles="CCO")])


def test_censored_binding_rows_are_not_equality_labels(workspace):
    s = source(id="chembl.fixture", adapter="chembl", domain="molecule_target",
               target_id="CHEMBL203", assay_id="CHEMBL679944", endpoint="IC50")
    record = dict(activity_id=1, assay_chembl_id=s.assay_id, target_chembl_id=s.target_id,
                  standard_type="IC50", standard_units="nM", standard_relation="=", assay_type="B",
                  canonical_smiles="CCO", standard_value="10", potential_duplicate=0)
    p = workspace/"snapshot.json"
    p.write_text(json.dumps(dict(release="v1", source_id=s.id, activities=[record, record | dict(activity_id=2,standard_relation="<") ])))
    frame, rejected, _ = normalize(s, p)
    assert len(frame) == 1 and frame.iloc[0].value == 10
    assert sum(rejected.values()) == 1


def test_pactivity_transform_does_not_accept_nonbinding_units(workspace):
    from minimol.hub.assembly import assemble
    from minimol.hub.learning import train_baseline

    p = fixture_payload(workspace)
    lock = workspace/"data/raw/lock.json"
    make_lock(source(), p, lock)
    out = workspace/"data/processed/assembly"
    assemble(lock, out)
    with pytest.raises(ValueError, match="ChEMBL"):
        train_baseline(out, workspace/"artifacts/invalid", pactivity=True)


def test_cli_lists_without_fetching_and_rejects_invalid_catalog(tmp_path, capsys):
    from minimol.hub.__main__ import main

    assert main(["list", "--domain", "reaction"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result and result[0]["decision"] == "REVIEW_REQUIRED"
    path = tmp_path/"catalog.json"
    path.write_text(json.dumps(dict(schema="minimol_sources_v1", sources=[source().model_dump()]*2)))
    with pytest.raises(ValueError, match="duplicate"):
        catalog(path)


def test_chembl_release_drift_blocks_snapshot_before_write(workspace, monkeypatch):
    from minimol.hub import chembl

    s = source(adapter="chembl", domain="molecule_target", target_id="CHEMBL203", assay_id="CHEMBL679944")
    monkeypatch.setattr(chembl, "get_json", lambda *a, **k: (dict(chembl_db_version="different"), "url"))
    out = workspace/"data/raw/fetch"
    with pytest.raises(ValueError, match="release"):
        chembl.fetch(s, out)
    assert not out.exists()


def test_recipe_replays_lock_and_rejects_silent_split_change(workspace):
    from minimol.hub.assembly import assemble
    from minimol.hub.core import export_recipe

    p = fixture_payload(workspace)
    lock = workspace/"data/raw/lock.json"
    make_lock(source(), p, lock)
    recipe = workspace/"configs/hub/recipes/fixture.json"
    export_recipe(lock, recipe)
    _, _, replay = load_lock(recipe)
    assert replay["sha256"] == core.sha256_file(p)
    with pytest.raises(ValueError, match="flags"):
        assemble(recipe, workspace/"data/processed/changed", include_test=True)
    result = assemble(recipe, workspace/"data/processed/pinned")
    assert result["test_materialized"] is False


def test_assay_context_changes_features_and_is_not_a_hidden_label():
    from minimol.hub.learning import encode

    f = pd.DataFrame([dict(smiles="CCO", assay_id="assayA", value=10),
                      dict(smiles="CCO", assay_id="assayB", value=10)])
    x = encode(f, "molecule")
    assert (x[0] != x[1]).nnz > 0
    changed = f.assign(value=[-1000, 9999])
    assert (x != encode(changed, "molecule")).nnz == 0


def test_verified_assembly_exports_measured_env_with_split_firewall(workspace):
    from minimol.environments.bundles import load_bundle
    from minimol.hub.assembly import assemble
    from minimol.hub.environments import export_environment

    p = fixture_payload(workspace)
    lock = workspace/"data/raw/lock.json"
    make_lock(source(), p, lock)
    assembled = workspace/"data/processed/assembled"
    assemble(lock, assembled)
    out = workspace/"data/processed/env"
    result = export_environment(assembled, out, direction="minimize", split="validation", pool_size=2, queries=1)
    assert result["split"] == "validation"
    with pytest.raises(ValueError, match="training loader"):
        load_bundle(out)
    tasks, outcomes, _ = load_bundle(out, mode="evaluation")
    task = next(iter(tasks.values()))
    assert task.public_baseline == pytest.approx(0.5)  # train median, no held-out labels
    assert all(c.prediction is None for c in task.candidates)
    assert task.outcome_kind == "experimental_measurement"
    assert sorted(outcomes[task.task_id].values()) == pytest.approx([4/3, 5/3])


def test_local_snapshot_is_explicitly_not_fresh_upstream_fetch(workspace):
    from minimol.hub.core import snapshot_local

    p = fixture_payload(workspace)
    result = snapshot_local(source(local_path=str(p.relative_to(workspace))), workspace/"data/raw/copy")
    assert result["status"] == "SNAPSHOT_FROM_EXISTING_CACHE"
    assert result["fresh_upstream_download"] is False
    assert core.sha256_file(workspace/result["output"]) == core.sha256_file(p)


@pytest.mark.parametrize("binary", [False, True])
def test_fixed_cpu_comparison_regression_and_classification_never_read_test(workspace, monkeypatch, binary):
    from minimol.hub.assembly import assemble
    from minimol.hub.comparison import compare
    from minimol.hub.learning import predict_baseline

    p = fixture_payload(workspace)
    if binary:
        frame = pd.read_parquet(p)
        frame["measurement"] = [0.,1.,0.,1.,0.,1.,0.]
        frame.to_parquet(p,index=False)
    s = source(kind="binary" if binary else "regression",metric="roc-auc" if binary else "mae")
    lock = workspace/"data/raw/lock.json"
    make_lock(s,p,lock)
    dataset = workspace/"data/processed/comparison"
    assemble(lock,dataset,include_test=True)
    original = pd.read_parquet

    def no_test(path,*a,**kw):
        if Path(path).name == "test.parquet":
            raise AssertionError("comparison accessed test labels")
        return original(path,*a,**kw)

    monkeypatch.setattr(pd,"read_parquet",no_test)
    run = workspace/"artifacts/comparison"
    result = compare(dataset,run)
    assert result["test_labels_read"] is False
    assert set(result["models"]) == {"linear","trees"}
    expected_metric = "auroc" if binary else "mae"
    assert all(expected_metric in values for values in result["models"].values())
    prediction = predict_baseline(run/"trees",[dict(smiles="CCO")])
    assert np.isfinite(prediction[0]["prediction"])
    if binary:
        assert 0 <= prediction[0]["prediction"] <= 1


def test_dataset_profile_does_not_read_test_and_reports_group_counts(workspace, monkeypatch):
    from minimol.hub.assembly import assemble
    from minimol.hub.profiling import profile

    p = fixture_payload(workspace)
    lock = workspace/"data/raw/lock.json"
    make_lock(source(),p,lock)
    dataset = workspace/"data/processed/profile"
    assemble(lock,dataset,include_test=True)
    original = pd.read_parquet

    def no_test(path,*a,**kw):
        if Path(path).name == "test.parquet":
            raise AssertionError("profiling accessed test")
        return original(path,*a,**kw)

    monkeypatch.setattr(pd,"read_parquet",no_test)
    result = profile(dataset,workspace/"artifacts/profile.json")
    assert result["test_labels_read"] is False
    assert result["splits"]["validation"]["groups"] == 2
    assert result["cautions"]
