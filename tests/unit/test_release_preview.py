import json
from pathlib import Path

import pytest

from minimol import research_release_preview as preview
from minimol.hub import core
from minimol.tracking import sha256_file


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(preview, "WORKSPACE", tmp_path)
    monkeypatch.setattr(preview, "LOADERS", {key: lambda p: (json.loads((p / "report.json").read_text()),)
                                          for key in ["solv", "bbb", "gb1"]})
    c = dict(schema="minimol_release_preview_config_v1", assessments={}, bundles=[], documents=[])
    for domain, schema in [("solv", "minimol_solv_assessment_v1"), ("bbb", "minimol_b3db_assessment_v1"),
                           ("gb1", "minimol_gb1_strong_comparison_v1")]:
        root = tmp_path / "artifacts" / domain
        root.mkdir(parents=True)
        (root / "weights.pt").write_bytes(b"mock numeric payload")
        (root / "report.json").write_text(json.dumps(dict(parameters=10, files={"weights.pt": sha256_file(root / "weights.pt")})))
        c["bundles"].append(dict(id=domain, expert=domain, path=str(root), sha256=sha256_file(root / "report.json")))
        path = tmp_path / "artifacts" / f"{domain}_assessment.json"
        path.write_text(json.dumps(dict(schema=schema, status="TEST_ONLY")))
        c["assessments"][domain] = dict(path=str(path), sha256=sha256_file(path))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c))
    return path, tmp_path


def test_preview_is_relocatable_and_detects_added_training_file(config):
    path, tmp = config
    out = tmp / "artifacts/preview"
    report = preview.build(path, out)
    assert report["expert_count"] == 3
    assert report["raw_data_included"] is False
    assert preview.verify(out)["status"] == "VERIFIED_LOCAL_PREVIEW"
    (out / "train.csv").write_text("not permitted")
    with pytest.raises(ValueError, match="unexpected"):
        preview.verify(out)


def test_source_extra_data_rejected_before_copy(config):
    path, tmp = config
    (tmp / "artifacts/solv/train.csv").write_text("training rows")
    with pytest.raises(ValueError, match="extra source"):
        preview.build(path, tmp / "artifacts/preview")
    assert not (tmp / "artifacts/preview").exists()


def test_directory_symlink_is_rejected(config):
    path, tmp = config
    out = tmp / "artifacts/preview"
    preview.build(path, out)
    (out / "hidden_data").symlink_to(tmp / "artifacts/solv", target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        preview.verify(out)


def test_v2_accepts_rank_assessment_and_keeps_raw_data_excluded(config, monkeypatch):
    from minimol import research_release_preview_v2 as current

    path, tmp = config
    monkeypatch.setattr(current, "WORKSPACE", tmp)
    monkeypatch.setattr(current, "LOADERS", preview.LOADERS)
    c = json.loads(path.read_text())
    c["schema"] = "minimol_release_preview_config_v2"
    assessment = tmp / "artifacts/gb1_assessment.json"
    assessment.write_text(json.dumps(dict(schema="minimol_gb1_rank_assessment_v1", status="TEST_ONLY")))
    c["assessments"]["gb1"]["sha256"] = sha256_file(assessment)
    path.write_text(json.dumps(c))
    out = tmp / "artifacts/preview2"
    assert current.build(path, out)["raw_data_included"] is False
    assert current.verify(out)["status"] == "VERIFIED_LOCAL_PREVIEW"


@pytest.fixture
def licensed_config(config, monkeypatch):
    from minimol import research_release_license as licensed

    path, tmp = config
    monkeypatch.setattr(licensed, "WORKSPACE", tmp)
    monkeypatch.setattr(licensed.base, "WORKSPACE", tmp)
    monkeypatch.setattr(licensed.base, "LOADERS", preview.LOADERS)
    c = json.loads(path.read_text())
    c["schema"] = "minimol_release_preview_config_v2"
    assessment = tmp / "artifacts/gb1_assessment.json"
    assessment.write_text(json.dumps(dict(schema="minimol_gb1_rank_assessment_v1", status="TEST_ONLY")))
    c["assessments"]["gb1"]["sha256"] = sha256_file(assessment)
    path.write_text(json.dumps(c))
    (tmp / "LICENSE-WEIGHTS").write_bytes((Path(__file__).resolve().parents[2] / "LICENSE").read_bytes())
    (tmp / "NOTICE.md").write_text("Own tensors only,not source datasets")
    (tmp / "SOURCES.md").write_text("Retain source attribution")
    policy = dict(schema="minimol_own_weight_license_policy_v1", default_license="Apache-2.0",
        license_file="LICENSE-WEIGHTS", license_sha256=sha256_file(tmp / "LICENSE-WEIGHTS"),
        notice_file="NOTICE.md", notice_sha256=sha256_file(tmp / "NOTICE.md"),
        source_notices="SOURCES.md", source_notices_sha256=sha256_file(tmp / "SOURCES.md"), bundles=[])
    for item in c["bundles"]:
        source = json.loads((Path(item["path"]) / "report.json").read_text())
        policy["bundles"].append(dict(id=item["id"], source_manifest_sha256=item["sha256"], tensors=source["files"]))
    policy_path = tmp / "policy.json"
    policy_path.write_text(json.dumps(policy))
    license_config = tmp / "licensed.json"
    license_config.write_text(json.dumps(dict(schema="minimol_licensed_preview_config_v1", base_config=str(path),
        base_config_sha256=sha256_file(path), policy=str(policy_path), policy_sha256=sha256_file(policy_path))))
    return licensed, license_config, policy_path, tmp


def test_license_copies_notices_without_changing_tensor_identity(licensed_config):
    licensed, config, _, tmp = licensed_config
    out = tmp / "artifacts/licensed"
    result = licensed.build(config, out)
    assert result["weight_license"] == "Apache-2.0"
    assert result["model_weight_license_selected"] is True
    assert licensed.verify(out)["tensor_bytes_changed"] is False
    for item in result["entries"]:
        assert (out / item["directory"] / "LICENSE").read_bytes() == (tmp / "LICENSE-WEIGHTS").read_bytes()
    (out / "NOTICE.md").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        licensed.verify(out)


def test_license_rejects_unreviewed_tensor_identity_before_build(licensed_config):
    licensed, config, policy_path, tmp = licensed_config
    policy = json.loads(policy_path.read_text())
    policy["bundles"][0]["tensors"]["weights.pt"] = "0" * 64
    policy_path.write_text(json.dumps(policy))
    c = json.loads(config.read_text())
    c["policy_sha256"] = sha256_file(policy_path)
    config.write_text(json.dumps(c))
    out = tmp / "artifacts/licensed"
    with pytest.raises(ValueError, match="exact reviewed source tensors"):
        licensed.build(config, out)
    assert not out.exists()
