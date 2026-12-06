import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from minimol.tracking import sha256_file
from minimol.training.reg_size_control import fresh_model


def test_size_protocol_refuses_recipe_confounders():
    spec = importlib.util.spec_from_file_location("size_control", "scripts/run_reg_size_control_v1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    baseline = json.loads(Path("configs/evaluation/reg_context_control_v1.json").read_text())
    baseline["batch_size"] = 512
    candidate = json.loads(Path("configs/evaluation/reg_size_control_v1.json").read_text())
    module.validate_control(candidate, baseline)
    for field, value in [("seed", 11), ("lr", 0.0003), ("window_bp", 320),
                         ("batch_candidates", [1024]), ("epochs", 30), ("recipe", "construct_2m")]:
        bad = copy.deepcopy(candidate)
        bad[field] = value
        with pytest.raises(ValueError):
            module.validate_control(bad, baseline)


def test_larger_model_is_fresh_deterministic_and_receives_gradients(tmp_path):
    context = tmp_path / "context.pt"
    left, right = torch.zeros(5, 300), torch.zeros(5, 300)
    left[0] = 1
    right[3] = 1

    def save(value):
        torch.save(dict(model_state={"construct.left": left, "construct.right": right,
                                    "construct.stem.0.weight": torch.full((160, 6, 19), value)}), context)

    arrays = dict(y=np.array([[0., 1., 2.], [1., 2., 3.]]), mask=np.ones((2, 3), bool))
    config = dict(recipe="construct_4m", window_bp=600, seed=29, assay_context_checkpoint=str(context))
    save(99.)
    config["assay_context_sha256"] = sha256_file(context)
    a, _ = fresh_model(config, arrays, torch.device("cpu"))
    save(-12.)
    config["assay_context_sha256"] = sha256_file(context)
    b, _ = fresh_model(config, arrays, torch.device("cpu"))
    assert a.parameter_count == 3602819
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    x = torch.nn.functional.one_hot(torch.randint(0, 5, (2, 200)), 5).float().transpose(1, 2)
    mask = torch.arange(200)[None] < torch.tensor([73, 200])[:, None]
    prediction = a(x, mask)
    loss = (prediction-torch.tensor(arrays["y"], dtype=torch.float32)).abs().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert a.stem[0].weight.grad.norm() > 0


def test_larger_native_checkpoint_reload_is_self_contained(tmp_path, monkeypatch):
    import minimol.models.construct_reg_v2 as construct
    from minimol.models.reg_construct_window import WindowConstructReg
    from minimol.reg_size_control_runtime import load_independent

    model = WindowConstructReg("construct_4m", flanks=["A"*300, "T"*300], window_bp=600).eval()
    metadata = dict(model_family="own_size_control_v1", recipe="construct_4m", window_bp=600,
                    parameters=3602819, learned_weights_copied=False, foreign_teacher_targets_used=False,
                    clean_from_scratch=True, test_labels_used=False, foreign_model_loaded=False,
                    full_training_completed=True)
    path = tmp_path / "model.pt"
    torch.save(dict(model_state=model.state_dict(), metadata=metadata), path)
    monkeypatch.setattr(construct, "reporter_flanks", lambda *a, **k: (_ for _ in ()).throw(AssertionError("external context")))
    loaded, _ = load_independent(path, sha256_file(path))
    x = torch.zeros(2, 5, 200)
    x[:, 1] = 1
    mask = torch.arange(200)[None] < torch.tensor([1, 200])[:, None]
    with torch.no_grad():
        torch.testing.assert_close(loaded(x, mask), model(x, mask), atol=0, rtol=0)
