import csv
import hashlib
import io
import json
import zipfile

import pytest

from minimol.research_admet_canonical import repair, rows


def payload(records):
    handle = io.StringIO()
    writer = csv.writer(handle)
    writer.writerow(["Drug_ID", "Drug", "Y"])
    writer.writerows(records)
    return handle.getvalue().encode()


def test_test_labels_are_opaque_and_overlap_removed_only_from_development():
    train = payload([("a", "CCO", 1), ("b", "CCN", 0)])
    test = payload([("c", "OCC", "never-decode-me"), ("d", "OCC", "conflict-kept")])
    tables, inputs, report = repair(train, test, "roc-auc")
    assert report["source_test_rows"] == 2
    assert report["duplicate_test_identities"] == 1
    assert report["quarantine_reasons"] == {"test_identity_overlap": 1}
    assert len(inputs) == 2 and all("Y" not in row for row in inputs)
    assert not report["test_labels_decoded"] and not report["test_scored"]
    assert tables["quarantine"][0]["Drug_ID"] == "a"


def test_conflicting_development_molecule_is_quarantined_in_full():
    train = payload([("a", "CCO", 1), ("b", "OCC", 0), ("c", "CCN", 1)])
    tables, _, report = repair(train, payload([("x", "CCCl", 0)]), "roc-auc")
    assert report["quarantine_reasons"] == {"conflicting_development_labels": 2}
    assert {row["Drug_ID"] for row in tables["quarantine"]} == {"a", "b"}


def test_scaffold_related_rows_stay_together_and_test_invalid_is_retained():
    train = payload([("a", "Cc1ccccc1", 1), ("b", "Oc1ccccc1", 0),
                     ("c", "CCO", 1), ("d", "not-smiles", 1)])
    tables, inputs, report = repair(train, payload([("x", "invalid-test", "opaque")]), "roc-auc")
    locations = {row["Drug_ID"]: split for split, values in tables.items() for row in values}
    assert locations["a"] == locations["b"]
    assert locations["d"] == "quarantine"
    assert report["invalid_test_rows"] == [0] and len(inputs) == 1
    assert report["full_test_inference_requires_invalid_policy"]
    assert repair(train, payload([("x", "invalid-test", "changed-label")]), "roc-auc")[0] == tables


@pytest.mark.parametrize("value", ["nan", "inf", "2"])
def test_invalid_binary_development_labels_fail(value):
    with pytest.raises(ValueError, match="invalid development label"):
        repair(payload([("a", "CCO", value)]), payload([("x", "CCN", 0)]), "roc-auc")


def test_unknown_columns_rejected():
    with pytest.raises(ValueError, match="columns"):
        rows(b"Drug_ID,Drug,Y,extra\na,CCO,1,hidden\n")


def archive_fixture(tmp_path, monkeypatch):
    from minimol import research_admet_canonical as canonical
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(canonical, "WORKSPACE", tmp_path)
    source = tmp_path / "data/raw/tdc"
    endpoint = source / "admet_group/bbb_martins"
    endpoint.mkdir(parents=True)
    train = payload([("a", "CCO", 0), ("b", "CCN", 1)])
    test = payload([("x", "CCCl", "opaque-test-label")])
    (endpoint / "train_val.csv").write_bytes(train)
    (endpoint / "test.csv").write_bytes(test)
    archive = source / "group.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("admet_group/bbb_martins/train_val.csv", train)
        handle.writestr("admet_group/bbb_martins/test.csv", test)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(schema="minimol_admet_canonical_config_v1",
                                     archive=str(archive),
                                     archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                                     seed=11, endpoints=["bbb_martins"])))
    return canonical, config, endpoint, test


def test_archive_recovery_preserves_test_bytes_and_verifier_detects_tampering(tmp_path, monkeypatch):
    canonical, config, _, test = archive_fixture(tmp_path, monkeypatch)
    out = tmp_path / "artifacts/recovery"
    canonical.prepare(config, out)
    assert (out / "bbb_martins/test_reference.csv").read_bytes() == test
    assert canonical.verify(out)["status"] == "PASS"
    with pytest.raises(ValueError, match="preserve existing"):
        canonical.prepare(config, out)
    (out / "bbb_martins/test_reference.csv").write_bytes(test + b"\n")
    with pytest.raises(ValueError, match="changed"):
        canonical.verify(out)


def test_raw_archive_disagreement_fails_before_output(tmp_path, monkeypatch):
    canonical, config, endpoint, _ = archive_fixture(tmp_path, monkeypatch)
    (endpoint / "test.csv").write_text("changed")
    out = tmp_path / "artifacts/rejected"
    with pytest.raises(ValueError, match="differs from pinned archive"):
        canonical.prepare(config, out)
    assert not out.exists()
