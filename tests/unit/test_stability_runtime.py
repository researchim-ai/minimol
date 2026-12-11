import json

import numpy as np
import pytest
import torch

from minimol import stability_runtime as runtime
from minimol.stability_candidates import additive_network


def manifest(root):
    (root / "manifest.json").write_text(
        json.dumps(dict(files={name: runtime.sha(root / name) for name in sorted(runtime.PAYLOAD)}))
    )


@pytest.fixture
def package(tmp_path):
    model = additive_network()
    for p in model.parameters():
        p.data.zero_()
    model.site[-1].bias.data.fill_(1)
    for seed in [11, 29, 47]:
        torch.save(model.state_dict(), tmp_path / f"additive_seed{seed}.pt")
    np.savez(
        tmp_path / "ridge.npz",
        coefficient=np.zeros(601),
        intercept=np.asarray(5),
        mean=np.zeros(601),
        scale=np.ones(601),
    )
    (tmp_path / "SOURCE_NOTICE.md").write_text("Fixture source notice")
    (tmp_path / "LICENSE-WEIGHTS").write_text("Fixture licence")
    (tmp_path / "quality.json").write_text(
        json.dumps(
            dict(
                test_now_consumed=True,
                test_assessed=True,
                proteins=12,
                rows=23067,
                reports=dict(router=dict(macro_mae=0.8, macro_spearman=0.6)),
            )
        )
    )
    quality_sha = runtime.sha(tmp_path / "quality.json")
    (tmp_path / "verification.json").write_text(
        json.dumps(dict(status="PASS", assessment_sha256=quality_sha))
    )
    (tmp_path / "model.json").write_text(
        json.dumps(
            dict(
                schema="minimol_stability_portable_v1",
                id="test-model",
                seeds=[11, 29, 47],
                scale=2,
                parameters=95837,
                reference_length_range=[37, 72],
                max_substitutions=2,
                runtime_sha256=runtime.runtime_hashes(),
                assessment_sha256=quality_sha,
                units="processed stability score",
                limitations="limited scope",
            )
        )
    )
    manifest(tmp_path)
    return tmp_path


def test_native_mixed_routes_parameters_and_quality(package):
    records = runtime.examples()
    result = runtime.predict(package, records)
    assert [r["id"] for r in result] == [r["id"] for r in records]
    assert [r["stability_score"] for r in result] == [0, 2, 5]
    assert [r["evaluated_parameters"] for r in result] == [0, 95235, 602]
    assert all(r["test_now_consumed"] and r["test_assessed"] for r in result)
    assert all(
        r["model_parameters"] == 95837 and not r["disagreement_is_calibrated_uncertainty"]
        for r in result
    )
    assert runtime.verify(package)["parameters"] == 95837
    assert runtime.inspect(package)["training_data_required"] is False


def test_rank_stable_ties_and_rejects_mixed_references(package):
    a = runtime.examples()[1]
    rows = [dict(a, id=key) for key in ["b", "a"]]
    ranked = runtime.rank(package, rows)
    assert [r["id"] for r in ranked] == ["b", "a"]
    assert [r["input_index"] for r in ranked] == [0, 1]
    rows[1]["reference"] = "C" + a["reference"][1:]
    with pytest.raises(ValueError, match="one explicit reference"):
        runtime.rank(package, rows)


def test_changed_weights_and_runtime_rejected(package):
    checkpoint = package / "additive_seed11.pt"
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="payload changed"):
        runtime.verify(package)
    checkpoint.write_bytes(original)
    model = json.loads((package / "model.json").read_text())
    model["runtime_sha256"]["minimol.stability_runtime"] = "0" * 64
    (package / "model.json").write_text(json.dumps(model))
    manifest(package)
    with pytest.raises(ValueError, match="runtime changed"):
        runtime.inspect(package)


def test_symlink_and_extra_payload_refused(package, tmp_path):
    (package / "unexpected.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected file"):
        runtime.inspect(package)
    (package / "unexpected.json").unlink()
    notice = (package / "SOURCE_NOTICE.md").read_bytes()
    target = package / "SOURCE_NOTICE.md"
    target.unlink()
    external = package.parent / (package.name + "-notice")
    external.write_bytes(notice)
    target.symlink_to(external)
    with pytest.raises(ValueError, match="symlink"):
        runtime.inspect(package)


@pytest.mark.parametrize(
    "records",
    [
        [],
        [dict(id="x", reference="ACD", variant="VCD")],
        [dict(id="x", reference="A" * 40, variant="V" * 3 + "A" * 37)],
        [dict(id="x", reference="A" * 40, variant="X" + "A" * 39)],
        [dict(id="x", reference="A" * 40, variant="V" + "A" * 39, label=2)],
    ],
)
def test_invalid_input_rejected(package, records):
    with pytest.raises(ValueError):
        runtime.predict(package, records)


def test_cli_refuses_existing_output_and_lab_dispatch(package, tmp_path, monkeypatch):
    output = package.parent / (package.name + "-output.json")
    output.write_text("preserved")
    with pytest.raises(SystemExit) as exc:
        runtime.main(["inspect", "--package", str(package), "--out", str(output)])
    assert exc.value.code == 2 and output.read_text() == "preserved"
    from minimol import lab

    calls = []
    monkeypatch.setattr(runtime, "main", lambda args: calls.append(args))
    lab.main(["stability", "verify", "--package", str(package)])
    assert calls == [["verify", "--package", str(package)]]
