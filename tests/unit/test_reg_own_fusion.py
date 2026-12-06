import copy

import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.models.reg_own_fusion import OwnFusionReg
from minimol.reg_own_fusion_runtime import load_own_fusion
from minimol.tracking import sha256_file
from minimol.training.reg_array_train import predict
from minimol.training.reg_own_fusion_fit import extract, objective, outputs
from minimol.training.reg_readout_probe import ResidualReadout


def model():
    base = OwnRegEnsemble(
        ConstructRegV2(flanks=["A" * 300, "T" * 300]), ResidualReadout(ExpandedReg(), "summary")
    ).eval()
    return OwnFusionReg(base).eval()


def arrays():
    rng = np.random.default_rng(11)
    return dict(
        codes=rng.integers(0, 5, (4, 200), dtype=np.uint8),
        lengths=np.array([200, 73, 181, 104]),
        y=np.full((4, 3), 0.2),
        mask=np.ones((4, 3), bool),
    )


def test_zero_initialization_and_cached_variable_length_parity_after_updates():
    m = model()
    ar = arrays()
    scaler = LabelScaler().fit(ar["y"], ar["mask"])
    old, _, _, _ = predict(m.base, ar, scaler, torch.device("cpu"), 128)
    initial, _, _, _ = predict(m, ar, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(initial, old, atol=0, rtol=0)
    cache = extract(m, ar, scaler, torch.device("cpu"), float("inf"))
    torch.testing.assert_close(outputs(m, cache), initial, atol=1e-6, rtol=1e-5)
    before = copy.deepcopy(m.base.state_dict())
    optimizer = torch.optim.AdamW(m.fusion.parameters(), lr=0.01)
    m.train()
    assert not m.base.training and m.fusion.training
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        objective(m.forward_features(cache), cache).backward()
        optimizer.step()
    assert m.fusion.construct_projection.weight.grad.norm() > 0
    assert m.fusion.expanded_projection.weight.grad.norm() > 0
    assert all(torch.equal(value, before[k]) for k, value in m.base.state_dict().items())
    assert all(p.grad is None for p in m.base.parameters())
    m.eval()
    direct, _, _, _ = predict(m, ar, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(outputs(m, cache), direct, atol=1e-6, rtol=1e-5)
    assert (direct - old).abs().max() <= 0.25


def test_self_contained_reload_requires_no_component_artifacts(tmp_path, monkeypatch):
    m = model()
    ar = arrays()
    scaler = LabelScaler().fit(ar["y"], ar["mask"])
    path = tmp_path / "own.pt"
    meta = dict(
        model_family="own_cross_fusion_v1",
        parameters=m.parameter_count,
        width=32,
        hidden=64,
        published_malinois_component=False,
        test_labels_used=False,
        license_status="LOCAL_USE",
    )
    torch.save(dict(model_state=m.state_dict(), metadata=meta), path)
    import minimol.models.construct_reg_v2 as construct

    monkeypatch.setattr(
        construct, "reporter_flanks", lambda *a, **kw: pytest.fail("external flanks read")
    )
    loaded, _ = load_own_fusion(path, sha256_file(path))
    a, _, _, _ = predict(m, ar, scaler, torch.device("cpu"), 128)
    b, _, _, _ = predict(loaded, ar, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert loaded.parameter_count == 3730712
    with pytest.raises(ValueError, match="SHA256"):
        load_own_fusion(path, "0" * 64)


def test_measured_objective_rejects_incomplete_or_nonfinite_labels():
    data = dict(y=torch.ones(2, 3), a=torch.zeros(2, 3), b=torch.zeros(2, 3))
    prediction = torch.zeros(2, 3, requires_grad=True)
    loss = objective(prediction, data)
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    data["y"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        objective(prediction, data)
