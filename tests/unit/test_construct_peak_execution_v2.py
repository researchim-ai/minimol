import copy
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest


def test_repaired_worker_reuses_profile_preserves_recipe_and_packs_exports(tmp_path, monkeypatch):
    old = Path("artifacts/reg_construct_peak_pool_v1/admission.json")
    if not old.exists():
        pytest.skip("local artifact-backed execution repair preflight")
    spec = importlib.util.spec_from_file_location(
        "peak_v2", "scripts/run_construct_peak_pool_v2.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    config = json.loads(Path("configs/evaluation/reg_construct_peak_pool_v2.json").read_text())
    old_config = json.loads(Path("configs/evaluation/reg_construct_peak_pool_v1.json").read_text())
    assert all(
        config[k] == v
        for k, v in old_config.items()
        if k not in {"authorization", "stage_cap_seconds"}
    )
    spent = json.loads(
        Path("artifacts/reg_construct_peak_pool_v1/execution/status.json").read_text()
    )["elapsed_seconds"]
    assert config["stage_cap_seconds"] + spent == pytest.approx(1320.0)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(
        runner, "profile", lambda *args: pytest.fail("completed profile must not repeat")
    )
    (tmp_path / "execution").mkdir()
    (tmp_path / "execution/status.json").write_text(json.dumps({"elapsed_seconds": 0.0}))
    import torch

    from minimol.training import construct_peak_train, reg_author_split_data
    from minimol.training.construct_conditioned_fit import measure

    with np.load(config["base_validation"]) as record:
        values = {k: record[k].copy() for k in ["y", "sequence_hash", "locus_group", "mu"]}
    monkeypatch.setattr(
        reg_author_split_data,
        "load_author_cache",
        lambda *args: (
            {},
            {
                "train": {"y": np.zeros((4, 3)), "mask": np.ones((4, 3), bool)},
                "validation": {k: v for k, v in values.items() if k != "mu"}
                | {"mask": np.ones_like(values["y"], bool)},
            },
        ),
    )

    def fake_refine(training, arrays, out, deadline):
        assert training["batch_size"] == 1024 and training["epochs"] == 6
        out.mkdir()
        exports = {}
        for key in ["raw", "guarded"]:
            target = out / (key + "_validation.npz")
            shutil.copyfile(config["base_validation"], target)
            exports[key] = {
                "metric": measure(torch.from_numpy(values["mu"]), torch.from_numpy(values["y"])),
                "epoch": 0,
                "guards": True,
                "predictions": str(target),
            }
        return {"status": "COMPLETED", "exports": copy.deepcopy(exports)}

    monkeypatch.setattr(construct_peak_train, "refine", fake_refine)
    runner.worker(config)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "NO_GO_PILOT" and not report["test_labels_opened"]
    assert not report["automatic_follow_on"]
    assert set(report["fit"]["exports"]) == {"raw", "guarded"}
