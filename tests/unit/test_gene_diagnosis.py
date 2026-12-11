import importlib
from pathlib import Path

import numpy as np
import pytest
import torch

from minimol.gene_objectives import binary_cds_loss


def load(monkeypatch, name):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module(name)


def test_control_objective_matches_frozen_original_loss(monkeypatch):
    old = load(monkeypatch, "train_gene_warmup_v1")
    torch.manual_seed(7)
    logits = torch.randn(3, 2, 64)
    target = torch.randint(0, 2, (3, 2, 64)).float()
    known = torch.rand(3, 64) > 0.3
    torch.testing.assert_close(
        binary_cds_loss(logits, target, known, 0.25),
        old.loss_fn(logits, target, known),
        atol=0,
        rtol=0,
    )


def test_ranking_audit_distinguishes_perfect_ranking_from_constant_overcalling(monkeypatch):
    m = load(monkeypatch, "diagnose_gene_models_v6")
    c = np.zeros((1, 98304), np.uint8)
    y = np.zeros((1, 2, 98304), np.uint8)
    y[:, :, 8192:16384] = 1
    p = 0.1 + 0.8 * y[:, :, :16384].astype(float)
    perfect = m.error_summary(p, y, c, [0])
    assert perfect["macro_f1"] == 1 and perfect["auroc_macro"] == 1 and perfect["auprc_macro"] == 1
    constant = m.error_summary(np.full_like(p, 0.8), y, c, [0])
    assert constant["auroc_macro"] == 0.5
    assert constant["auprc_macro"] == pytest.approx(0.5)
    assert constant["predicted_positive_fraction"] == 1
    assert constant["false_positive_rate_by_strand"] == [1, 1]


def test_binary_switch_band_coordinates_and_error_partition(monkeypatch):
    m = load(monkeypatch, "diagnose_gene_boundaries_v6")
    values = np.array([0] * 5 + [1] * 5)
    np.testing.assert_array_equal(
        m.boundary_band(values, 2), [False] * 3 + [True] * 4 + [False] * 3
    )
