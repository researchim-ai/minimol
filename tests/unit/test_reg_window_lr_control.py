import copy
import importlib.util
import json
from pathlib import Path

import pytest


def runner():
    spec = importlib.util.spec_from_file_location(
        "window_lr_control", "scripts/run_reg_window_lr_control_v1.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paired_protocol_rejects_confounding_changes():
    module = runner()
    baseline = json.loads(Path("configs/evaluation/reg_independent_window_v1.json").read_text())
    baseline["batch_size"] = 512
    candidate = json.loads(Path("configs/evaluation/reg_window_lr_control_v1.json").read_text())
    module.validate_control(candidate, baseline)
    for field, value in [
        ("seed", 30), ("window_bp", 600), ("epochs", 30),
        ("active_duplication", False), ("batch_candidates", [1024]),
        ("lr", 0.00015), ("pair_weights", [0.25, 0.75]),
    ]:
        bad = copy.deepcopy(candidate)
        bad[field] = value
        with pytest.raises(ValueError):
            module.validate_control(bad, baseline)


def test_lr_control_changes_scale_only_at_every_schedule_step():
    from minimol.training.construct_reg_train import learning_rate

    for step in range(20 * 60):
        before = learning_rate(step, 20, 60, 0.0006)
        after = learning_rate(step, 20, 60, 0.0003)
        assert after == before * 0.5
