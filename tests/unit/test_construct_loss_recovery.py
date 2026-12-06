"""Preflight report assembly against the actual preserved predecessor schemas."""

import copy
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest


def test_recovery_worker_assembles_both_arms_without_training(tmp_path, monkeypatch):
    original = Path("artifacts/reg_construct_loss_pair_v1/measured_mse")
    if not (original / "report.json").exists():
        pytest.skip("local artifact-backed recovery preflight")
    spec = importlib.util.spec_from_file_location(
        "loss_recovery", "scripts/run_construct_loss_pair_recovery.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    (tmp_path / "execution").mkdir()
    (tmp_path / "execution/status.json").write_text(json.dumps({"elapsed_seconds": 0.0}))
    (tmp_path / "budget_ledger.json").write_text(json.dumps({"short_cap_seconds": 725.0}))
    from minimol.training import construct_loss_finish, reg_author_split_data

    monkeypatch.setattr(
        reg_author_split_data,
        "load_author_cache",
        lambda _: ({}, {"train": {"y": np.zeros((4, 3))}, "validation": {}}),
    )
    calls = []

    def fake_refine(config, arrays, out, deadline):
        calls.append(config["objective"])
        out.mkdir(parents=True)
        shutil.copyfile(original / "validation_predictions.npz", out / "validation_predictions.npz")
        report = copy.deepcopy(json.loads((original / "report.json").read_text()))
        report["objective"] = config["objective"]
        return report

    monkeypatch.setattr(construct_loss_finish, "refine", fake_refine)
    config = json.loads(
        Path("configs/evaluation/reg_construct_loss_pair_recovery_v1.json").read_text()
    )
    module.worker(config)
    report = json.loads((tmp_path / "report.json").read_text())
    assert calls == ["author_l1kl"]
    assert report["status"] == "COMPLETED_LOSS_COMPARISON"
    assert set(report["arms"]) == {"measured_mse", "author_l1kl"}
    assert report["previous_weak_KD"]["mae"] == pytest.approx(0.3861807105150516)
    assert not report["test_opened"]
    assert not report["automatic_follow_on"]
