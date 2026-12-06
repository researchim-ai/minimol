import copy

import numpy as np
import pytest
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.models.activation_lowrank import LowRankAffine, MeanOnlyReadout, eligible, replace
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.training import lowrank_branch_fit as engine
from minimol.training import lowrank_growth_fit as old_engine
from minimol.training.reg_array_train import predict
from minimol.training.reg_readout_probe import ResidualReadout


def source():
    torch.manual_seed(5)
    model = OwnRegEnsemble(
        ConstructRegV2(flanks=["A" * 300, "T" * 300]),
        MeanOnlyReadout(ResidualReadout(ExpandedReg(), "summary")),
    ).eval()
    model.expanded.primary.scale_head = nn.Identity()
    for name, layer in eligible(model).items():
        out, incoming = layer.weight.shape[:2]
        replace(model, name, LowRankAffine(incoming, out, 8, layer.weight.ndim == 3))
    with torch.no_grad():
        model.expanded.primary.head.out.weight.normal_(std=0.01)
        model.expanded.residual[2].weight.normal_(std=0.01)
    return model.eval()


def test_branch_zero_output_cache_variable_lengths_and_only_added_parameters_change():
    base = source()
    path = "expanded.primary.encoder.blocks.4.mix"
    model, growth = engine.grow_branch(base, torch.randn(576, 288) * 0.01, path, 12, 2053591)
    assert (
        growth["old_rank"] == 8 and growth["new_rank"] == 20 and growth["added_parameters"] == 10368
    )
    rng = np.random.default_rng(4)
    arrays = {
        "codes": rng.integers(0, 5, (4, 200), dtype=np.uint8),
        "lengths": np.array([200, 103, 199, 97]),
        "y": np.zeros((4, 3)),
        "mask": np.ones((4, 3), bool),
    }
    scaler = LabelScaler().fit(arrays["y"], arrays["mask"])
    a, _, _, _ = predict(base, arrays, scaler, torch.device("cpu"), 128)
    b, _, _, _ = predict(model, arrays, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    data = engine.extract(model, arrays, scaler, torch.device("cpu"), 4, float("inf"))
    torch.testing.assert_close(
        engine.outputs(model, data, 4), data["initial_mu"], atol=1e-6, rtol=1e-5
    )
    data["target"] = data["initial_mu"] + 0.05
    before = copy.deepcopy(model.state_dict())
    original_function = old_engine.from_features
    fit = engine.fit(
        model,
        data,
        data,
        {
            "layer": path,
            "block_index": 4,
            "old_rank": 8,
            "batch_size": 2,
            "epochs": 2,
            "lr": 1e-3,
            "seed": 11,
        },
        float("inf"),
    )
    assert fit["status"] == "COMPLETED" and fit["steps"] == 4
    assert old_engine.from_features is original_function
    for name, value in before.items():
        actual = model.state_dict()[name]
        if name == path + ".right.weight":
            value, actual = value[:8], actual[:8]
        elif name == path + ".left.weight":
            value, actual = value[:, :8], actual[:, :8]
        assert torch.equal(value, actual), name
    assert not torch.equal(
        before[path + ".left.weight"][:, 8:], model.state_dict()[path + ".left.weight"][:, 8:]
    )
    actual, _, _, _ = predict(model, arrays, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(actual, engine.outputs(model, data, 4), atol=1e-6, rtol=1e-5)


def test_branch_budget_and_shape_rejection():
    model = source()
    path = "expanded.primary.encoder.blocks.4.mix"
    with pytest.raises(ValueError, match="cap"):
        engine.grow_branch(model, torch.randn(576, 288), path, 12, 1)
    with pytest.raises(ValueError, match="matching"):
        engine.grow_branch(model, torch.randn(144, 288), path, 12, 2053591)


def test_memory_safe_profile_selection_preserves_full_fixed_horizon():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "branch_runner", "scripts/run_reg_lowrank_branch.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    cases = [
        {
            "status": "PASS",
            "batch_size": 128,
            "mean_update_seconds": 0.02,
            "examples_per_second": 6400.0,
            "peak_bytes": 15 * 1024**3,
        },
        {
            "status": "PASS",
            "batch_size": 256,
            "mean_update_seconds": 0.03,
            "examples_per_second": 8533.0,
            "peak_bytes": 19 * 1024**3,
        },
        {
            "status": "PASS",
            "batch_size": 512,
            "mean_update_seconds": 0.04,
            "examples_per_second": 12800.0,
            "peak_bytes": 22 * 1024**3,
        },
    ]
    config = {"train_rows": 32768, "epochs": 16}
    admitted = runner.admission(cases, config, 300.0)
    assert admitted["status"] == "PASS" and admitted["batch_size"] == 256
    assert admitted["updates"] == 2048 and not admitted["horizon_cut"]
    assert runner.admission(cases, config, 100.0)["status"] == "NOT_ADMITTED"
