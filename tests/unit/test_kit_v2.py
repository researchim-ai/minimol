import json

import pytest

from minimol import research_release_kit_v2 as kit
from minimol.tracking import sha256_file


def test_license_bindings_require_exact_source_manifest_and_tensor_bytes(tmp_path):
    (tmp_path / "LICENSE").write_text("unit fixture license")
    bindings = []
    policies = []
    for i in range(7):
        folder = tmp_path / f"models/item{i}"
        folder.mkdir(parents=True)
        (folder / "weights.pt").write_bytes(b"unit fixture,not an actual trained artifact")
        report = dict(files={"weights.pt": sha256_file(folder / "weights.pt")})
        (folder / "report.json").write_text(json.dumps(report))
        policies.append(
            dict(
                id=f"id{i}",
                source_manifest_sha256=sha256_file(folder / "report.json"),
                tensors=report["files"],
            )
        )
        bindings.append(
            dict(
                directory=f"models/item{i}",
                manifest_file="report.json",
                policy_file="policy.json",
                policy_id=f"id{i}",
            )
        )
    policy = dict(
        default_license="Apache-2.0",
        license_sha256=sha256_file(tmp_path / "LICENSE"),
        bundles=policies,
    )
    (tmp_path / "policy.json").write_text(json.dumps(policy))
    kit.licenses(tmp_path, bindings)
    (tmp_path / "models/item6/weights.pt").write_bytes(b"unlicensed replacement")
    with pytest.raises(ValueError, match="bytes changed"):
        kit.licenses(tmp_path, bindings)


def test_protocol_cannot_package_arbitrary_files_or_unpinned_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(kit, "WORKSPACE", tmp_path)
    c = dict(
        schema="minimol_research_kit_config_v2",
        rna_bundles={"rna-fp32": "artifacts/a", "rna-fp16": "artifacts/b"},
        parent_run="artifacts/parent",
        wheel="artifacts/runtime.whl",
        weight_policy="configs/rights/policy.json",
        rna_notice="LICENSES/notice.md",
        documentation=["docs/card.md"],
        pins={},
    )
    p = tmp_path / "config.json"
    p.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="every kit source"):
        kit.protocol(p)
    c["documentation"] = ["/etc/passwd"]
    p.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="documentation"):
        kit.protocol(p)
    c["documentation"] = ["docs/data.csv"]
    p.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="documentation"):
        kit.protocol(p)
    c["documentation"] = ["docs/card.md"]
    c["wheel"] = "/tmp/private.whl"
    p.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="artifact"):
        kit.protocol(p)
