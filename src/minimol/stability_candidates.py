"""Bounded sequence-only stability candidates: additive sites and Ridge residuals."""

import numpy as np

from minimol.fluoro_model import AA

SITE_FEATURES = 182


def site_features(reference, variant):
    """Two substitutions maximum; separate site contexts avoid count averaging."""
    if (
        not isinstance(reference, str)
        or not isinstance(variant, str)
        or not 1 <= len(reference) <= 512
        or len(reference) != len(variant)
        or set(reference + variant) - set(AA)
    ):
        raise ValueError("equal-length canonical sequences1..512AA required")
    positions = [i for i, (a, b) in enumerate(zip(reference, variant, strict=True)) if a != b]
    if len(positions) > 2:
        raise ValueError("pilot supports zero, one or two substitutions")
    x = np.zeros((2, SITE_FEATURES), np.float32)
    mask = np.zeros(2, np.float32)
    composition = np.array([reference.count(a) / len(reference) for a in AA], np.float32)
    for slot, pos in enumerate(positions):
        x[slot, AA.index(reference[pos])] = 1
        x[slot, 20 + AA.index(variant[pos])] = 1
        for k, offset in enumerate([-3, -2, -1, 1, 2, 3]):
            if 0 <= pos + offset < len(reference):
                x[slot, 40 + k * 20 + AA.index(reference[pos + offset])] = 1
        x[slot, 160:180] = composition
        x[slot, 180:] = [(pos + 0.5) / len(reference), len(reference) / 512]
        mask[slot] = 1
    return x, mask


def additive_network():
    from torch import nn

    class Additive(nn.Module):
        def __init__(self):
            super().__init__()
            self.site = nn.Sequential(
                nn.Linear(SITE_FEATURES, 128),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )

        def forward(self, x, mask):
            return (self.site(x).squeeze(-1) * mask).sum(-1)

    return Additive()


def residual_network():
    from minimol.fluoro_model import network

    model = network()
    # Start at the frozen TRAIN-only Ridge prediction, not a random correction.
    model[-1].weight.data.zero_()
    model[-1].bias.data.zero_()
    return model


def select_candidate(reports, ridge, correlation_tolerance=0.01):
    """Advance only a neural mean improving MAE without a material rho drop."""
    eligible = [
        key
        for key, value in reports.items()
        if key.endswith("_mean")
        and value["macro_spearman"] is not None
        and value["macro_mae"] < ridge["macro_mae"]
        and value["macro_spearman"] >= ridge["macro_spearman"] - correlation_tolerance
    ]
    return min(eligible, key=lambda key: (reports[key]["macro_mae"], key)) if eligible else None
