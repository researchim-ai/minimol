import copy
import importlib.util
import json
from pathlib import Path

import pytest


def test_context_ablation_refuses_confounded_configuration():
    spec = importlib.util.spec_from_file_location(
        "context_control", "scripts/run_reg_context_control_v1.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = json.loads(Path("configs/evaluation/reg_independent_window_v1.json").read_text())
    base["batch_size"] = 512
    candidate = json.loads(Path("configs/evaluation/reg_context_control_v1.json").read_text())
    module.validate_control(candidate, base)
    for key, value in [("lr", 0.0003), ("seed", 11), ("batch_candidates", [1024]), ("window_bp", 400), ("epochs", 30)]:
        bad = copy.deepcopy(candidate)
        bad[key] = value
        with pytest.raises(ValueError):
            module.validate_control(bad, base)


def test_window600_matches_original_construct_computation():
    import torch

    from minimol.models.construct_reg_v2 import ConstructRegV2
    from minimol.models.reg_construct_window import WindowConstructReg

    flanks = ["A"*300, "T"*300]
    model = WindowConstructReg(flanks=flanks, window_bp=600).eval()
    original = ConstructRegV2(flanks=flanks).eval()
    original.load_state_dict(model.state_dict())
    x = torch.zeros(2, 5, 200)
    x[:, 1] = 1
    mask = torch.arange(200)[None] < torch.tensor([73, 200])[:, None]
    with torch.no_grad():
        torch.testing.assert_close(model(x, mask), original(x, mask), atol=0, rtol=0)
