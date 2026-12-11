import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from minimol.gene_warmup_model import ChannelsNorm, GeneWarmup


def runner(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "warmup_training", scripts / "train_gene_warmup_v1.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_architecture_is_compact_two_strand_and_all_gradients_finite():
    torch.set_num_threads(2)
    torch.manual_seed(11)
    m = GeneWarmup()
    assert 1000000 < sum(p.numel() for p in m.parameters()) <= 5000000
    y = m(torch.randint(5, (2, 256)))
    assert y.shape == (2, 2, 256)
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    with pytest.raises(ValueError):
        m(torch.zeros((1, 255), dtype=torch.long))


def test_local_normalization_does_not_depend_on_other_positions():
    torch.set_num_threads(2)
    n = ChannelsNorm(8)
    x = torch.randn(1, 8, 32)
    longer = torch.cat([x, torch.randn(1, 8, 100) * 100], dim=2)
    torch.testing.assert_close(n(x), n(longer)[:, :, :32], atol=0, rtol=0)


def test_reverse_complement_swaps_strands_and_is_an_involution(monkeypatch):
    m = runner(monkeypatch)
    x = np.array([0, 1, 2, 3, 4], np.uint8)
    y = np.array([[1, 0, 0, 1, 0], [0, 1, 0, 0, 1]], np.uint8)
    a, b = m.rc(x, y)
    np.testing.assert_array_equal(a, [4, 0, 1, 2, 3])
    np.testing.assert_array_equal(b[0], y[1, ::-1])
    xx, yy = m.rc(a, b)
    np.testing.assert_array_equal(xx, x)
    np.testing.assert_array_equal(yy, y)


def test_masked_loss_ignores_unknown_label_values(monkeypatch):
    m = runner(monkeypatch)
    logits = torch.zeros(1, 2, 32, requires_grad=True)
    y = torch.zeros_like(logits)
    mask = torch.ones((1, 32), dtype=torch.bool)
    mask[:, :8] = False
    first = m.loss_fn(logits, y, mask)
    altered = y.clone()
    altered[:, :, :8] = 1
    torch.testing.assert_close(first, m.loss_fn(logits, altered, mask))
    first.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad[:, :, :8] == 0)


def test_validation_metrics_use_fixed_coordinates_masks_and_both_strands(monkeypatch):
    m = runner(monkeypatch)
    codes = np.zeros((2, 16384), np.uint8)
    labels = np.zeros((2, 2, 16384), np.uint8)
    labels[:, 0, 500:900] = 1
    labels[:, 1, 1000:1200] = 1
    p = labels.astype(np.float32)
    p[:, :, :256] = 1 - labels[:, :, :256]
    result = m.metrics(p, labels, codes, [0, 0])
    assert result["macro_f1"] == 1 and result["macro_brier"] == 0
    assert result["known_bases_per_strand"] == 2 * (16384 - 512)
    codes[:, 600:700] = 4
    p[:, :, 600:700] = 1 - p[:, :, 600:700]
    assert m.metrics(p, labels, codes, [0, 0])["macro_f1"] == 1
