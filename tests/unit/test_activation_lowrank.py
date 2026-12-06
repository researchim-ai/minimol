import copy

import pytest
import torch
from torch import nn

from minimol.models.activation_lowrank import (
    Moments,
    allocate,
    decompose,
    factorize,
    replace,
)


def test_full_rank_affine_pointwise_parity_and_gradients():
    torch.manual_seed(8)
    for module in [nn.Linear(12, 8, bias=False), nn.Conv1d(12, 8, 1)]:
        pointwise = isinstance(module, nn.Conv1d)
        x = torch.randn(31, 12, 19) if pointwise else torch.randn(31, 12)
        moments = Moments(12, "cpu")
        moments.add(x, pointwise)
        spectrum = decompose(module, moments)
        compressed = factorize(module, spectrum, 8)
        torch.testing.assert_close(compressed(x), module(x), atol=2e-6, rtol=2e-6)
        compressed(x).square().mean().backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in compressed.parameters()
        )


def test_weighted_factorization_uses_input_variance_and_preserves_mean():
    module = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        module.weight.copy_(torch.diag(torch.tensor([10.0, 1.0])))
    x = torch.tensor([[-1.0, -100.0], [1.0, 100.0], [-1.0, 100.0], [1.0, -100.0]])
    x = x + torch.tensor([8.0, 300.0])
    stats = Moments(2, "cpu")
    stats.add(x)
    compressed = factorize(module, decompose(module, stats, ridge=1e-6), 1)
    # Weight-only rank1 keeps the large first weight, missing the important input.
    naive = x @ torch.diag(torch.tensor([10.0, 0.0]))
    assert (compressed(x) - module(x)).square().mean() < (naive - module(x)).square().mean()
    torch.testing.assert_close(compressed(x).mean(0), module(x).mean(0), atol=1e-5, rtol=1e-5)


def test_allocation_accounts_bias_dense_fallback_and_replacement():
    torch.manual_seed(4)
    model = nn.Sequential(nn.Linear(64, 64, bias=False), nn.GELU(), nn.Linear(64, 32))
    spectra = {}
    for name in ["0", "2"]:
        layer = model.get_submodule(name)
        stats = Moments(64, "cpu")
        stats.add(torch.randn(200, 64))
        spectra[name] = decompose(layer, stats)
    original = sum(p.numel() for p in model.parameters())
    choices, count = allocate(spectra, original, 4000)
    saved = copy.deepcopy(model.state_dict())
    for name, choice in choices.items():
        if choice["rank"] is not None:
            replace(
                model, name, factorize(model.get_submodule(name), spectra[name], choice["rank"])
            )
    assert sum(p.numel() for p in model.parameters()) == count <= 4000
    assert torch.isfinite(model(torch.randn(3, 64))).all()
    assert all(torch.equal(value, saved[key]) for key, value in saved.items())
    with pytest.raises(ValueError, match="impossible"):
        allocate(spectra, original, 1)


def test_empty_and_nonfinite_calibration_rejected():
    with pytest.raises(ValueError, match="observed"):
        decompose(nn.Linear(2, 2), Moments(2, "cpu"))
    with pytest.raises(ValueError, match="nonfinite"):
        Moments(2, "cpu").add(torch.full((3, 2), float("nan")))
