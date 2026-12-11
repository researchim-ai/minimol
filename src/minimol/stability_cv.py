"""Protein-component TRAIN-only folds and fixed out-of-fold router assessment."""

import hashlib

import numpy as np


def train_folds(lock, assays, n_folds=5):
    admitted = {key for key, role in lock["roles"].items() if role == "train"}
    if set(assays) != admitted or not 2 <= n_folds <= len(admitted):
        raise ValueError("exact original TRAIN assays and valid fold count required")
    groups = []
    covered = set()
    for component in lock["components"]:
        selected = set(component) & admitted
        if selected:
            if selected != set(component) or selected & covered:
                raise ValueError("component crosses original roles or is duplicated")
            groups.append(sorted(selected))
            covered.update(selected)
    if covered != admitted or len(groups) < n_folds:
        raise ValueError("complete TRAIN components required")
    groups.sort(
        key=lambda g: hashlib.sha256(("stability_cv_v1:" + ":".join(g)).encode()).hexdigest()
    )
    assignments = {key: i % n_folds for i, group in enumerate(groups) for key in group}
    return assignments


def route(single_predictions, ridge_predictions, mutation_counts):
    a = np.asarray(single_predictions)
    b = np.asarray(ridge_predictions)
    n = np.asarray(mutation_counts)
    if a.ndim != 1 or a.shape != b.shape or a.shape != n.shape or not len(a):
        raise ValueError("matching nonempty prediction/count vectors required")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not set(n) <= {1, 2}:
        raise ValueError("finite single/double substitution predictions required")
    return np.where(n == 1, a, b)


def gate(aggregate, folds, tolerance=0.01):
    """Fixed MAE/rho gate plus MAE improvement in a majority of folds."""
    if not folds:
        raise ValueError("nonempty fold reports required")
    baseline, candidate = aggregate["ridge"], aggregate["router"]
    wins = sum(r["router"]["macro_mae"] < r["ridge"]["macro_mae"] for r in folds)
    return dict(
        passed=bool(
            candidate["macro_spearman"] is not None
            and baseline["macro_spearman"] is not None
            and candidate["macro_mae"] < baseline["macro_mae"]
            and candidate["macro_spearman"] >= baseline["macro_spearman"] - tolerance
            and wins > len(folds) / 2
        ),
        folds_better_mae=int(wins),
        folds=len(folds),
    )
