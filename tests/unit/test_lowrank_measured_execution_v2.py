import importlib.util
import json

import pytest


def module():
    spec = importlib.util.spec_from_file_location(
        "measured_v2", "scripts/run_reg_lowrank_measured_v2.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_execution_reuses_profile_retains_horizon_and_labels_single_arm(tmp_path, monkeypatch):
    runner = module()
    original = json.loads(runner.INITIAL_CONFIG.read_text())
    config = json.loads(runner.CONFIG.read_text())
    runner.validate_scope(config, original)
    with pytest.raises(ValueError, match="horizon"):
        runner.validate_scope(dict(config, epochs=1), original)
    root, parent = tmp_path / "new", tmp_path / "old"
    (root / "execution").mkdir(parents=True)
    parent.mkdir()
    (root / "execution/status.json").write_text(json.dumps({"elapsed_seconds": 2.0}))
    case = {
        "status": "PASS",
        "batch_size": 512,
        "updates_per_epoch": 1227,
        "mean_update_seconds": 0.3085728305007554,
        "examples_per_second": 1659.0,
        "peak_bytes": 17192321536,
    }
    (parent / "admission.json").write_text(json.dumps({"cases": [case]}))
    old = runner.previous_runner()
    monkeypatch.setattr(old, "profile_case", lambda *a: pytest.fail("repeated charged profile"))

    def fake_worker(passed):
        assert passed == config
        admission = json.loads((root / "admission.json").read_text())
        assert admission["status"] == "PASS" and admission["updates_all_arms"] == 2454
        assert admission["profile_reused"] and not admission["horizon_cut"]
        (root / "report.json").write_text(json.dumps({"status": "COMPLETED_MATCHED_MEASURED"}))

    monkeypatch.setattr(old, "worker", fake_worker)
    monkeypatch.setattr(runner, "previous_runner", lambda: old)
    monkeypatch.setattr(runner, "ROOT", root)
    monkeypatch.setattr(runner, "PARENT", parent)
    runner.worker(config)
    result = json.loads((root / "report.json").read_text())
    assert result["status"] == "COMPLETED_SINGLE_MEASURED"
    assert "no MAE-only control" in result["scientific_scope"]
