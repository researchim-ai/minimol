import copy
import importlib.util

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.training import lowrank_dual_joint as engine
from minimol.training.reg_array_train import predict


def test_joint_cache_real_variable_length_dna_and_update_parity():
    spec = importlib.util.spec_from_file_location(
        "branch_test_fixture", "tests/unit/test_lowrank_branch_fit.py"
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    model = fixture.source()
    rng = np.random.default_rng(23)
    arrays = dict(
        codes=rng.integers(0, 5, (4, 200), dtype=np.uint8),
        lengths=np.array([200, 101, 199, 93]),
        y=np.zeros((4, 3)),
        mask=np.ones((4, 3), bool),
    )
    scaler = LabelScaler().fit(arrays["y"], arrays["mask"])
    data = engine.extract(model, arrays, scaler, torch.device("cpu"), 4, float("inf"))
    direct, _, _, _ = predict(model, arrays, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(engine.outputs(model, data, 4), direct, atol=1e-6, rtol=1e-5)
    before = copy.deepcopy(model.state_dict())
    names, params = engine.configure(model, 4)
    assert "construct.heads.0.4.bias" in names
    assert any(name.startswith("construct.project.1.") for name in names)
    assert not any(name.startswith("construct.stages.") for name in names)
    optimizer = torch.optim.SGD(params, lr=0.001)
    loss = (engine.from_features(model, data, slice(None), 4) - (direct + 0.1)).square().mean()
    loss.backward()
    optimizer.step()
    for name, value in model.state_dict().items():
        if name not in names:
            assert torch.equal(value, before[name]), name
    assert not torch.equal(
        model.state_dict()["construct.heads.0.4.bias"], before["construct.heads.0.4.bias"]
    )
    direct, _, _, _ = predict(model, arrays, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(engine.outputs(model, data, 4), direct, atol=1e-6, rtol=1e-5)
