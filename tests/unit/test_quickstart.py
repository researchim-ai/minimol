import json
from types import SimpleNamespace

import pytest

from minimol import quickstart as q


def test_doctor_reports_missing_packages_without_importing_them(monkeypatch):
    def version(name):
        if name == "rdkit":
            raise q.importlib.metadata.PackageNotFoundError(name)
        return "unit-version"

    monkeypatch.setattr(q.importlib.metadata, "version", version)
    result = q.doctor()
    assert result["status"] == "INCOMPLETE"
    assert result["missing"] == ["rdkit"]
    assert result["cuda_initialized"] is False


def test_no_inputs_or_overwriting_and_no_writing_into_bundle(tmp_path):
    with pytest.raises(ValueError, match="supply"):
        q.run(tmp_path / "absent")
    assert not (tmp_path / "absent").exists()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    with pytest.raises(ValueError, match="separate"):
        q.run(bundle / "results", kit=bundle)
    out = tmp_path / "out"
    out.mkdir()
    (out / "report.json").write_text("preserve")
    with pytest.raises(FileExistsError):
        q.run(out, kit=bundle)
    assert (out / "report.json").read_text() == "preserve"


def test_example_checksums_and_paths_checked_before_prediction(tmp_path):
    p = tmp_path / "input.json"
    p.write_text("[]")
    m = dict(
        schema="minimol_research_kit_v2",
        configurations=[dict(id=name, input_example="input.json") for name in q.PROFILES],
        files={"input.json": q.sha(p)},
    )
    (tmp_path / "kit_manifest.json").write_text(json.dumps(m))
    assert len(q.kit_inputs(tmp_path)) == 9
    p.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        q.kit_inputs(tmp_path)
    with pytest.raises(ValueError, match="local"):
        q.local(tmp_path, "../escape.json")


def test_failed_job_does_not_hide_other_results_or_restore_wrong_thread_count(
    tmp_path, monkeypatch
):
    import torch

    from minimol import runtime_v2

    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "kit_manifest.json").write_text("{}")
    monkeypatch.setattr(q, "kit_inputs", lambda root: {p: [] for p in q.PROFILES})

    def load(root, profile):
        if profile == "bbb-single":
            raise ValueError("unit invalid bundle")
        return SimpleNamespace(predict=lambda records: [dict(value=1.0)])

    monkeypatch.setattr(runtime_v2, "load_profile", load)
    threads = torch.get_num_threads()
    result = q.run(tmp_path / "out", kit=kit)
    assert torch.get_num_threads() == threads
    assert result["status"] == "FAIL"
    assert result["jobs"]["bbb-single"]["status"] == "FAIL"
    assert len(result["files"]) == 8
    for name, digest in result["files"].items():
        assert q.sha(tmp_path / "out" / name) == digest
    assert result["test_labels_read"] is False
    assert json.loads((tmp_path / "out/report.json").read_text()) == result


def test_cli_fails_instead_of_claiming_success_for_missing_bundle(tmp_path):
    assert q.main(["run", "--kit", str(tmp_path / "absent"), "--out", str(tmp_path / "out")]) == 1
    assert json.loads((tmp_path / "out/report.json").read_text())["status"] == "FAIL"
