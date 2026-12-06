import copy

import pytest
import torch
from torch import nn

from minimol.models.activation_lowrank import LowRankAffine
from minimol.models.lowrank_bn_fold import expand_projection, fold_construct, fold_pair


@pytest.mark.parametrize("kind", ["dense", "depthwise", "lowrank"])
def test_folding_matches_affine_bn_outputs_and_input_gradients_without_mutation(kind):
    torch.manual_seed(8)
    layer = {
        "dense": lambda: nn.Conv1d(4, 8, 3, padding=1, bias=False),
        "depthwise": lambda: nn.Conv1d(4, 4, 7, padding=3, groups=4, bias=True),
        "lowrank": lambda: LowRankAffine(4, 8, 2, True),
    }[kind]().double()
    width = 4 if kind == "depthwise" else 8
    bn = nn.BatchNorm1d(width).double().eval()
    with torch.no_grad():
        bn.running_mean.normal_()
        bn.running_var.uniform_(0.2, 2.0)
        bn.weight.normal_()
        bn.bias.normal_()
    before = copy.deepcopy(layer.state_dict())
    folded = fold_pair(layer, bn)
    x = torch.randn(3, 4, 19, dtype=torch.float64, requires_grad=True)
    z = x.detach().clone().requires_grad_(True)
    a, b = bn(layer(x)), folded(z)
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    a.square().sum().backward()
    b.square().sum().backward()
    torch.testing.assert_close(x.grad, z.grad, rtol=1e-11, atol=1e-11)
    assert all(torch.equal(value, layer.state_dict()[key]) for key, value in before.items())


def test_fold_rejects_batch_dependent_norms_and_expansion_respects_cap():
    with pytest.raises(ValueError, match="eval"):
        fold_pair(nn.Conv1d(4, 4, 1), nn.BatchNorm1d(4))
    with pytest.raises(ValueError, match="running"):
        fold_pair(nn.Conv1d(4, 4, 1), nn.BatchNorm1d(4, track_running_stats=False).eval())

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.construct = nn.Module()
            self.construct.stem = nn.Sequential(nn.Conv1d(4, 4, 1), nn.BatchNorm1d(4))
            self.construct.project = nn.Sequential(nn.Identity(), LowRankAffine(16, 8, 4))

    model = Model().eval()
    folded, plan = fold_construct(model)
    assert len(plan) == 1 and isinstance(folded.construct.stem[1], nn.Identity)
    grown, info = expand_projection(folded, torch.randn(8, 16), extra_rank=2)
    x = torch.randn(9, 16)
    torch.testing.assert_close(
        grown.construct.project(x), folded.construct.project(x), rtol=1e-6, atol=1e-7
    )
    assert info["old_rank"] == 4 and info["new_rank"] == 6
    with pytest.raises(ValueError, match="cap"):
        expand_projection(folded, torch.randn(8, 16), extra_rank=2, cap=1)


def test_full_family_folding_growth_cache_and_standalone_reload(tmp_path):
    import numpy as np

    from minimol.data.normalize import LabelScaler
    from minimol.models.activation_lowrank import MeanOnlyReadout, eligible, replace
    from minimol.models.construct_reg_v2 import ConstructRegV2
    from minimol.models.own_reg_ensemble import OwnRegEnsemble
    from minimol.models.reg_expanded import ExpandedReg
    from minimol.reg_folded_runtime import load_folded
    from minimol.tracking import sha256_file
    from minimol.training import lowrank_growth_fit as engine
    from minimol.training.reg_array_train import predict
    from minimol.training.reg_readout_probe import ResidualReadout

    torch.manual_seed(4)
    source = OwnRegEnsemble(
        ConstructRegV2(flanks=["A" * 300, "T" * 300]),
        MeanOnlyReadout(ResidualReadout(ExpandedReg(), "summary")),
    ).eval()
    source.expanded.primary.scale_head = nn.Identity()
    specs = []
    for name, layer in eligible(source).items():
        out, incoming = layer.weight.shape[:2]
        pointwise = layer.weight.ndim == 3
        replace(source, name, LowRankAffine(incoming, out, 8, pointwise))
        specs.append(
            {"name": name, "incoming": incoming, "outgoing": out, "rank": 8, "pointwise": pointwise}
        )
    folded, plan = fold_construct(source.eval())
    assert len(plan) == 21
    model, info = expand_projection(folded, torch.randn(384, 2048) * 0.01)
    rng = np.random.default_rng(4)
    arrays = {
        "codes": rng.integers(0, 5, (4, 200), dtype=np.uint8),
        "lengths": np.array([200, 103, 199, 97]),
        "y": np.zeros((4, 3)),
        "mask": np.ones((4, 3), bool),
    }
    scaler = LabelScaler().fit(arrays["y"], arrays["mask"])
    expected, _, _, _ = predict(source, arrays, scaler, torch.device("cpu"), 128)
    actual, _, _, _ = predict(model, arrays, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    data = engine.extract(model, arrays, scaler, torch.device("cpu"), float("inf"))
    data["target"] = data["initial_mu"] + 0.1
    result = engine.fit(
        model,
        data,
        data,
        {"old_rank": 8, "lr": 1e-3, "batch_size": 2, "epochs": 2, "seed": 11},
        float("inf"),
    )
    assert result["status"] == "COMPLETED"
    for spec in specs:
        if spec["name"] == "construct.project.1":
            spec["rank"] = 12
    path = tmp_path / "folded.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "specs": specs,
            "folds": plan,
            "metadata": {
                "model_family": "own_ensemble_folded_mean_v1",
                "test_labels_used": False,
                "parameters": info["parameters"],
            },
        },
        path,
    )
    loaded, _ = load_folded(path, sha256_file(path))
    mu, _, _, _ = predict(loaded, arrays, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(mu, engine.outputs(model, data), rtol=1e-5, atol=1e-6)
    assert loaded.parameter_count == info["parameters"]


def test_folded_loader_checks_sha_before_deserialization(tmp_path, monkeypatch):
    from minimol.reg_folded_runtime import load_folded

    path = tmp_path / "unsafe.pt"
    path.write_bytes(b"changed")
    monkeypatch.setattr(
        torch, "load", lambda *a, **k: pytest.fail("loaded before SHA verification")
    )
    with pytest.raises(ValueError, match="SHA256"):
        load_folded(path, "0" * 64)


def test_incremental_and_cumulative_gates_are_distinct_without_relaxing_fixed_primary():
    import importlib.util

    spec = importlib.util.spec_from_file_location("fold_runner", "scripts/run_reg_lowrank_fold.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    primary = {
        "mae": 1.0,
        "rmse": 2.0,
        "per_cell_mae": [1.0] * 3,
        "strata_mae": {"weak": 0.5, "moderate": 1.0, "strong": 2.0},
    }
    parent = dict(primary, mae=0.9986)
    candidate = dict(primary, mae=0.997, rmse=1.99)
    refs = {
        "primary_saved": {"metric": primary, "candidate_minus_reference_CI95": [-0.004, -0.002]},
        "source_strict": {"metric": parent, "candidate_minus_reference_CI95": [-0.002, -0.001]},
        "legacy_compact": {"metric": primary},
    }
    result = runner.gates(candidate, refs, True)
    assert not result["incremental_gate"] and result["cumulative_primary_gate"]
    assert not runner.gates(candidate, refs, False)["cumulative_primary_gate"]
    refs["source_strict"]["candidate_minus_reference_CI95"] = [-0.002, 0.001]
    assert not runner.gates(candidate, refs, True)["cumulative_primary_gate"]


def test_reference_comparison_rejects_misaligned_predictions(tmp_path):
    import importlib.util

    import numpy as np

    spec = importlib.util.spec_from_file_location(
        "fold_runner_check", "scripts/run_reg_lowrank_fold.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    y = np.array([[-0.1, 0.1, 0.2], [0.7, 0.8, 0.9], [2.0, 2.1, 2.3]])
    hashes = np.array(list("abc"))
    path = tmp_path / "reference.npz"
    np.savez(path, y=y, mu=y + 0.1, sequence_hash=hashes[::-1], locus_group=np.arange(3))
    with pytest.raises(ValueError, match="identity"):
        runner.compare(
            torch.tensor(y),
            torch.tensor(y),
            {"y": y, "sequence_hash": hashes},
            {"source": (path, "mu")},
        )
