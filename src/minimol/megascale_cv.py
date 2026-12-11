"""TRAIN-component folds, regularized residual architecture and fixed recipe selection."""

import hashlib

import numpy as np


def folds(lock, reference_ids, n_folds=5):
    admitted = {key for key, role in lock["roles"].items() if role == "train"}
    if set(reference_ids) != admitted:
        raise ValueError("exact fresh TRAIN references required")
    groups = []
    seen = set()
    for group in lock["fresh_components"]:
        selected = set(group) & admitted
        if selected:
            if selected != set(group):
                raise ValueError("component crosses original roles")
            if selected & seen:
                raise ValueError("duplicate TRAIN component reference")
            seen.update(selected)
            groups.append(sorted(selected))
    if len(groups) < n_folds or n_folds < 2:
        raise ValueError("enough TRAIN components required")
    groups.sort(
        key=lambda g: hashlib.sha256(("megascale_cv_v1:" + ":".join(g)).encode()).hexdigest()
    )
    result = {key: i % n_folds for i, group in enumerate(groups) for key in group}
    if set(result) != admitted:
        raise ValueError("complete component membership required")
    return result


def residual_network():
    from torch import nn

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.site = nn.Sequential(
                nn.Linear(182, 64),
                nn.SiLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.site[-1].weight)
            nn.init.zeros_(self.site[-1].bias)

        def forward(self, x, mask):
            return (self.site(x).squeeze(-1) * mask).sum(-1)

    return Residual()


def combine(base, correction, strength):
    a = np.asarray(base)
    b = np.asarray(correction)
    if (
        a.ndim != 1
        or a.shape != b.shape
        or not len(a)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("matching finite base/correction vectors required")
    if strength not in [0, 0.1, 0.25, 0.5]:
        raise ValueError("preregistered correction strengths only")
    return a + strength * b


def select(reports, fold_reports):
    baseline = reports["ridge10"]
    eligible = []
    for name, value in reports.items():
        if name == "ridge10":
            continue
        wins = sum(
            f[name]["component_macro_mae"] < f["ridge10"]["component_macro_mae"]
            for f in fold_reports
        )
        if (
            value["component_macro_spearman"] is not None
            and value["component_macro_mae"] < baseline["component_macro_mae"]
            and value["component_macro_spearman"] >= baseline["component_macro_spearman"] - 0.01
            and value["reference"]["macro_mae"] <= baseline["reference"]["macro_mae"] * 1.01
            and wins > len(fold_reports) / 2
        ):
            eligible.append(name)
    return (
        min(eligible, key=lambda k: (reports[k]["component_macro_mae"], k))
        if eligible
        else "ridge10"
    )
