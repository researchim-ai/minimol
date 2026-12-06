import copy
import importlib.util

import numpy as np
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.models.activation_lowrank import MeanOnlyReadout
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.training.reg_readout_probe import ResidualReadout


def test_real_mean_wrapper_preserves_masked_function_and_enables_encoder_gradients():
    torch.manual_seed(2)
    source = OwnRegEnsemble(
        ConstructRegV2(flanks=["A" * 300, "T" * 300]), ResidualReadout(ExpandedReg(), "summary")
    ).eval()
    with torch.no_grad():
        source.expanded.primary.head.out.weight.normal_(std=0.01)
    model = copy.deepcopy(source)
    model.expanded = MeanOnlyReadout(source.expanded)
    model.requires_grad_(True).eval()
    x = torch.nn.functional.one_hot(torch.randint(4, (2, 21)), 5).transpose(1, 2).float()
    mask = torch.arange(21)[None] < torch.tensor([21, 13])[:, None]
    with torch.no_grad():
        expected = source(x, mask)
    actual = model(x, mask)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    actual.sum().backward()
    assert model.expanded.primary.encoder.stem.conv.weight.grad is not None
    assert model.expanded.primary.encoder.stem.conv.weight.grad.abs().sum() > 0
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in source.parameters())


def test_reconstruction_does_not_use_measured_labels_or_change_bn_buffers(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "lowrank_runner", "scripts/run_reg_ensemble_lowrank.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "ROOT", tmp_path)

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.BatchNorm1d(5)
            self.mean = nn.Linear(5, 3)
            self.expanded = nn.Module()
            self.expanded.primary = nn.Module()
            self.expanded.primary.scale_head = nn.Linear(5, 3)

        def forward(self, x, pad_mask=None):
            return self.mean(self.norm(x).mean(-1))

    torch.manual_seed(3)
    model = Toy().eval()
    other = copy.deepcopy(model)
    data = {
        "codes": np.zeros((8, 5), dtype=np.uint8),
        "lengths": np.full(8, 5),
        "y": np.zeros((8, 3)),
        "mask": np.ones((8, 3), dtype=bool),
    }
    scaler = LabelScaler().fit(data["y"], data["mask"])
    target = torch.full((8, 3), 0.5)
    config = {"batch_size": 4, "repair_lr": 1e-4, "seed": 11, "repair_epochs": 2}
    bn = {
        key: value.clone()
        for key, value in model.norm.state_dict().items()
        if "running" in key or "tracked" in key
    }
    result = runner.repair(model, data, target, data, target, scaler, config, float("inf"))
    changed = dict(data, y=np.full((8, 3), 10000.0))
    result_other = runner.repair(
        other, changed, target, changed, target, scaler, config, float("inf")
    )
    assert result == result_other
    assert result["status"] == "COMPLETED" and result["steps"] == 4
    assert all(
        torch.equal(value, other.state_dict()[key]) for key, value in model.state_dict().items()
    )
    assert all(torch.equal(value, model.norm.state_dict()[key]) for key, value in bn.items())
    assert model.mean.weight.grad is not None
    assert not model.expanded.primary.scale_head.weight.requires_grad
