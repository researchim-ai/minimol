import json
from pathlib import Path

import pytest

from minimol import research_rights as rights
from minimol.tracking import sha256_file


@pytest.fixture
def policy(tmp_path, monkeypatch):
    monkeypatch.setattr(rights, "WORKSPACE", tmp_path)
    evidence = tmp_path / "artifacts/evidence/terms.txt"
    evidence.parent.mkdir(parents=True)
    evidence.write_text("explicit dataset declaration fixture")
    data = tmp_path / "artifacts/data/report.json"
    data.parent.mkdir(parents=True)
    data.write_text(json.dumps(dict(endpoint="allowed")))
    rows = [dict(endpoint="allowed", training_allowed=True, declared_data_license="CC-BY-4.0",
                 evidence_level="PUBLISHER_DATA_LICENSE_DECLARED", metadata_bindings=[sha256_file(data)]),
            dict(endpoint="ambiguous", training_allowed=False, declared_data_license=None,
                 evidence_level="AMBIGUOUS_PUBLISHER_NOTICE", metadata_bindings=[])]
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(dict(schema="minimol_tdc_rights_policy_v1", endpoints=rows,
        evidence=[dict(path=str(evidence.relative_to(tmp_path)), sha256=sha256_file(evidence))])))
    return path, data, evidence


def test_publisher_permission_requires_reviewed_dataset_binding(policy):
    path, data, _ = policy
    result = rights.check(dict(data=str(data.parent)), policy_path=path)
    assert result["endpoints"] == ["allowed"] and not result["automatic_publication"]
    with pytest.raises(ValueError, match="metadata binding"):
        rights.check(dict(endpoint="allowed"), policy_path=path)


def test_local_use_and_nested_old_source_lock_do_not_grant_permission(policy):
    path, _, _ = policy
    metadata = dict(source_lock=dict(source=dict(id="tdc.ambiguous", adapter="tdc",
                                                endpoint="ambiguous", decision="LOCAL_USE")))
    with pytest.raises(ValueError, match="LOCAL_USE is not a license grant"):
        rights.check(metadata, policy_path=path)


def test_unknown_tdc_source_fails_closed(policy):
    path, _, _ = policy
    with pytest.raises(ValueError, match="not_reviewed"):
        rights.check(dict(source="tdc.not_reviewed"), policy_path=path)


def test_changed_terms_evidence_requires_new_review(policy):
    path, data, evidence = policy
    evidence.write_text("changed upstream declaration")
    with pytest.raises(ValueError, match="evidence missing or changed"):
        rights.check(dict(data=str(data)), policy_path=path)


def test_ambiguous_notice_cannot_be_promoted_by_boolean_only(policy):
    path, _, _ = policy
    value = json.loads(path.read_text())
    value["endpoints"][1]["training_allowed"] = True
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="permission must match"):
        rights.load_policy(path)


def test_rights_discovery_never_opens_measurement_table(policy, tmp_path, monkeypatch):
    _, _, _ = policy
    folder = tmp_path / "data/processed/table"
    folder.mkdir(parents=True)
    table = folder / "data.parquet"
    table.write_bytes(b"not a real parquet:must never be opened")
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(dict(source=dict(id="tdc.allowed", adapter="tdc", endpoint="allowed"))))
    original = Path.open

    def guarded(self, *args, **kwargs):
        assert self.suffix not in {".parquet", ".csv", ".jsonl", ".pt", ".npz"}
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    endpoints, digests = rights.discover(dict(payload=str(table)), root=tmp_path, known=["allowed"])
    assert endpoints == {"allowed"} and sha256_file(manifest) in digests


def test_unrelated_research_does_not_depend_on_tdc_evidence(policy):
    path, _, evidence = policy
    evidence.unlink()
    assert rights.check(dict(source="geo.example", endpoint="mrl"), policy_path=path)["status"] == "NOT_TDC"


def test_runner_rejects_before_output_or_subprocess(policy, tmp_path, monkeypatch):
    from minimol import research
    from minimol.hub import core

    path, _, _ = policy
    monkeypatch.setattr(research, "WORKSPACE", tmp_path)
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    original = rights.check
    monkeypatch.setattr(rights, "check", lambda value: original(value, policy_path=path))
    config = tmp_path / "configs/protocol.json"
    config.parent.mkdir()
    config.write_text(json.dumps(dict(endpoint="ambiguous", decision="LOCAL_USE")))
    out = tmp_path / "artifacts/rejected"
    with pytest.raises(ValueError, match="rights review required"):
        research.prepare(dict(operation="admet.rank.train", parameters=dict(protocol=str(config), seed="11")), out)
    assert not out.exists()
