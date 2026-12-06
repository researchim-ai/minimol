"""Regression coverage for epoch-zero preservation and train-probe selection."""

import copy

import torch
from torch import nn

from minimol.models.activation_lowrank import LowRankAffine
from minimol.training import lowrank_dual_teacher as engine


def toy_model():
    model = nn.Module()
    model.expanded = nn.Module()
    model.expanded.primary = nn.Module()
    model.expanded.primary.encoder = nn.Module()
    model.expanded.primary.encoder.blocks = nn.ModuleList(
        [
            nn.ModuleDict(
                {"mix": LowRankAffine(4, 6, 2, True), "output": LowRankAffine(3, 4, 2, True)}
            )
        ]
    )
    model.frozen = nn.Linear(4, 3)
    with torch.no_grad():
        model.expanded.primary.encoder.blocks[0]["mix"].left.bias.zero_()
    return model


def install_toy_forward(monkeypatch):
    def forward(model, data, ids, index):
        n = len(data["initial_mu"][ids])
        return model.expanded.primary.encoder.blocks[index]["mix"].left.bias[:3].expand(n, 3)

    monkeypatch.setattr(engine, "from_features", forward)
    monkeypatch.setattr(engine, "outputs", lambda m, d, i, b: forward(m, d, slice(None), i))


def data(target):
    return {"initial_mu": torch.zeros(8, 3), "target": torch.full((8, 3), target)}


def config():
    return dict(block_index=0, batch_size=4, seed=11, epochs=2, lr=0.1)


def test_worsening_probe_restores_exact_epoch_zero(monkeypatch):
    install_toy_forward(monkeypatch)
    model = toy_model()
    before = copy.deepcopy(model.state_dict())
    result = engine.fit(model, data(1.0), data(0.0), config(), float("inf"))
    assert result["status"] == "COMPLETED" and result["steps"] == 4
    assert result["best_epoch"] == 0 and result["best_probe_mse"] == 0
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_learning_reduces_fixed_teacher_probe_and_keeps_frozen_weights(monkeypatch):
    install_toy_forward(monkeypatch)
    model = toy_model()
    frozen = copy.deepcopy(model.frozen.state_dict())
    result = engine.fit(model, data(0.2), data(0.2), config(), float("inf"))
    assert result["best_epoch"] > 0
    assert result["best_probe_mse"] < result["initial_probe_mse"]
    assert all(torch.equal(v, frozen[k]) for k, v in model.frozen.state_dict().items())
