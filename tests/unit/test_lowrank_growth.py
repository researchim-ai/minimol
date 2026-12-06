import copy

import numpy as np
import torch
from torch import nn

from minimol.models.activation_lowrank import LowRankAffine
from minimol.models.lowrank_growth import grow_projection, train_added_rank_only


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.construct = nn.Module()
        self.construct.project = nn.Sequential(nn.Identity(), LowRankAffine(64, 32, 8))
        self.expanded = nn.Module()
        self.expanded.primary = nn.Module()
        self.expanded.primary.scale_head = nn.Linear(64, 64)

    def forward(self, x):
        return self.construct.project(x)


def test_growth_zero_output_removes_dead_weight_and_adds_independent_directions():
    torch.manual_seed(4)
    source = Toy().eval()
    model, info = grow_projection(source, torch.randn(32, 64))
    x = torch.randn(5, 64)
    torch.testing.assert_close(model(x), source(x), atol=5e-7, rtol=2e-6)
    assert info["new_rank"] == 16 and info["old_rank"] == 8
    assert info["parameters"] < info["old_parameters"]
    assert isinstance(model.expanded.primary.scale_head, nn.Identity)
    a = model.construct.project[1].right.weight
    torch.testing.assert_close(a[8:] @ a[:8].T, torch.zeros(8, 8), atol=2e-6, rtol=0)


def test_only_added_factors_train_with_no_drift_of_original_weights():
    torch.manual_seed(5)
    source = Toy().eval()
    model, info = grow_projection(source, torch.randn(32, 64))
    before = copy.deepcopy(model.state_dict())
    parameters = train_added_rank_only(model, info["old_rank"])
    optimizer = torch.optim.AdamW(parameters, lr=1e-3, weight_decay=0)
    x, y = torch.randn(20, 64), torch.randn(20, 32)
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        (model(x) - y).square().mean().backward()
        optimizer.step()
    state = model.state_dict()
    assert torch.equal(
        state["construct.project.1.right.weight"][:8],
        before["construct.project.1.right.weight"][:8],
    )
    assert torch.equal(
        state["construct.project.1.left.weight"][:, :8],
        before["construct.project.1.left.weight"][:, :8],
    )
    assert torch.equal(
        state["construct.project.1.left.bias"], before["construct.project.1.left.bias"]
    )
    assert not torch.equal(
        state["construct.project.1.left.weight"][:, 8:],
        before["construct.project.1.left.weight"][:, 8:],
    )
    assert not torch.equal(
        state["construct.project.1.right.weight"][8:],
        before["construct.project.1.right.weight"][8:],
    )


def test_real_growth_cache_fit_and_standalone_export_preserve_end_to_end_function(tmp_path):
    from minimol.data.normalize import LabelScaler
    from minimol.models.activation_lowrank import MeanOnlyReadout, eligible, replace
    from minimol.models.construct_reg_v2 import ConstructRegV2
    from minimol.models.own_reg_ensemble import OwnRegEnsemble
    from minimol.models.reg_expanded import ExpandedReg
    from minimol.reg_growth_runtime import load_growth
    from minimol.tracking import sha256_file
    from minimol.training import lowrank_growth_fit as engine
    from minimol.training.reg_array_train import predict
    from minimol.training.reg_readout_probe import ResidualReadout

    torch.manual_seed(6)
    source = OwnRegEnsemble(
        ConstructRegV2(flanks=["A" * 300, "T" * 300]),
        MeanOnlyReadout(ResidualReadout(ExpandedReg(), "summary")),
    ).eval()
    specs = []
    for name, layer in eligible(source).items():
        if name.startswith("expanded.primary.scale_head"):
            continue
        out, incoming = layer.weight.shape[:2]
        pointwise = layer.weight.ndim == 3
        replace(source, name, LowRankAffine(incoming, out, 8, pointwise))
        specs.append(
            {"name": name, "incoming": incoming, "outgoing": out, "rank": 8, "pointwise": pointwise}
        )
    model, info = grow_projection(source, torch.randn(384, 2048) * 0.01)
    rng = np.random.default_rng(4)
    arrays = {
        "codes": rng.integers(0, 5, (4, 200), dtype=np.uint8),
        "lengths": np.array([200, 103, 199, 97]),
        "y": np.zeros((4, 3)),
        "mask": np.ones((4, 3), bool),
    }
    scaler = LabelScaler().fit(arrays["y"], arrays["mask"])
    data = engine.extract(model, arrays, scaler, torch.device("cpu"), float("inf"))
    torch.testing.assert_close(
        engine.outputs(model, data), data["initial_mu"], rtol=1e-5, atol=1e-6
    )
    data["target"] = data["initial_mu"] + 0.1
    fit = engine.fit(
        model,
        data,
        data,
        {"old_rank": 8, "lr": 1e-3, "batch_size": 2, "epochs": 2, "seed": 11},
        float("inf"),
    )
    assert fit["status"] == "COMPLETED" and fit["steps"] == 4
    for spec in specs:
        if spec["name"] == "construct.project.1":
            spec["rank"] = 16
    path = tmp_path / "growth.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "specs": specs,
            "metadata": {
                "model_family": "own_ensemble_lowrank_mean_growth_v1",
                "test_labels_used": False,
                "parameters": info["parameters"],
            },
        },
        path,
    )
    loaded, _ = load_growth(path, sha256_file(path))
    mu, _, _, _ = predict(loaded, arrays, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(mu, engine.outputs(model, data), rtol=1e-5, atol=1e-6)
    assert loaded.parameter_count == info["parameters"]
