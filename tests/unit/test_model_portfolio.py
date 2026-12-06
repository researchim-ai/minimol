import hashlib
import json

import pytest

from minimol.hub.portfolio import audit


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path, *, status="LOCAL_RESEARCH_WEIGHTS", level="trained_local"):
    sha = write(tmp_path / "artifacts/card.json", {"scope": "development only"})
    rsha = write(tmp_path / "configs/registry.json", {
        "schema": "minimol_model_series_v1", "models": [
            {"id": "own", "status": status, "manifest": "artifacts/card.json",
             "manifest_sha256": sha},
            {"id": "planned", "status": "PLANNED", "manifest": None},
        ],
    })
    coverage = {"schema": "minimol_model_coverage_v1", "registry": "configs/registry.json",
                "registry_sha256": rsha, "domains": [
                    {"id": "rna", "level": level, "model_ids": ["own"],
                     "evidence": [], "open_requirements": ["Independent cohort"]},
                    {"id": "protein", "level": "planned", "model_ids": [],
                     "evidence": [], "open_requirements": ["Train model"]},
                ]}
    write(tmp_path / "configs/coverage.json", coverage)
    return coverage


def test_integrity_pass_is_not_completion_weight_verification_or_release(tmp_path):
    fixture(tmp_path)
    result = audit(tmp_path, "configs/coverage.json")
    assert result["audit_status"] == "PASS"
    assert result["counts"]["verified_manifest_entries"] == 1
    assert result["counts"]["planned_registry_entries"] == 1
    assert not result["all_planned_models_completed"]
    assert not result["weights_loaded"] and not result["evaluation_labels_read"]
    assert not result["public_release_verified"]


@pytest.mark.parametrize("remove", [False, True])
def test_missing_or_changed_manifest_downgrades_coverage(tmp_path, remove):
    fixture(tmp_path)
    path = tmp_path / "artifacts/card.json"
    if remove:
        path.unlink()
    else:
        path.write_text("{}")
    result = audit(tmp_path, "configs/coverage.json")
    assert result["audit_status"] == "EVIDENCE_UNVERIFIED"
    assert result["domains"][0]["effective_level"] == "unverified"


@pytest.mark.parametrize("status", ["PLANNED", "DEVELOPMENT_CPU_BASELINE", "LOCAL_MATCHED_PRETRAINED_REFERENCE"])
def test_baseline_or_reference_does_not_establish_own_trained_model(tmp_path, status):
    fixture(tmp_path, status=status)
    with pytest.raises(ValueError, match="cannot establish"):
        audit(tmp_path, "configs/coverage.json")


def test_unknown_model_and_duplicate_domains_rejected(tmp_path):
    coverage = fixture(tmp_path)
    coverage["domains"][0]["model_ids"] = ["missing"]
    write(tmp_path / "configs/coverage.json", coverage)
    with pytest.raises(ValueError, match="unknown model"):
        audit(tmp_path, "configs/coverage.json")
    coverage["domains"][0]["model_ids"] = ["own"]
    coverage["domains"].append(coverage["domains"][0])
    write(tmp_path / "configs/coverage.json", coverage)
    with pytest.raises(ValueError, match="duplicate domain"):
        audit(tmp_path, "configs/coverage.json")


def test_workspace_escape_and_symlink_are_rejected(tmp_path):
    fixture(tmp_path)
    with pytest.raises(ValueError, match="workspace-relative"):
        audit(tmp_path, "../outside.json")
    (tmp_path / "external").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        audit(tmp_path, "external/outside.json")


def test_synthetic_result_does_not_become_real_model_and_historical_pin_is_checked(tmp_path):
    coverage = fixture(tmp_path, level="synthetic_only")
    sha = write(tmp_path / "artifacts/old.json", {"teacher_kind": "synthetic_noisy_label"})
    coverage["domains"][0]["evidence"] = [{"path": "artifacts/old.json", "sha256": sha}]
    write(tmp_path / "configs/coverage.json", coverage)
    assert audit(tmp_path, "configs/coverage.json")["domains"][0]["effective_level"] == "synthetic_only"
    (tmp_path / "artifacts/old.json").write_text("{}")
    assert audit(tmp_path, "configs/coverage.json")["audit_status"] == "EVIDENCE_UNVERIFIED"


def test_changed_registry_is_not_silently_trusted(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "configs/registry.json"
    registry = json.loads(path.read_text())
    registry["models"][0]["notes"] = "changed"
    write(path, registry)
    result = audit(tmp_path, "configs/coverage.json")
    assert result["registry_pin"]["state"] == "mismatch"
    assert result["audit_status"] == "EVIDENCE_UNVERIFIED"


def test_cli_writes_receipt_and_reports_tampering_without_overwriting(tmp_path, monkeypatch, capsys):
    import minimol.hub.__main__ as cli
    import minimol.hub.core as core

    fixture(tmp_path)
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    out = tmp_path / "artifacts/coverage.json"
    args = ["model-coverage", "--coverage", "configs/coverage.json", "--out", str(out)]
    assert cli.main(args) == 0
    original = out.read_bytes()
    assert json.loads(capsys.readouterr().out)["audit_status"] == "PASS"
    with pytest.raises(SystemExit) as failure:
        cli.main(args)
    assert failure.value.code == 1 and out.read_bytes() == original
    (tmp_path / "artifacts/card.json").write_text("{}")
    args[-1] = str(tmp_path / "artifacts/coverage_tampered.json")
    assert cli.main(args) == 2
    assert json.loads(capsys.readouterr().out)["audit_status"] == "EVIDENCE_UNVERIFIED"
