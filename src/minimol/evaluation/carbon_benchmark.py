"""Shared, label-masked metrics for the local Carbon development pilot."""
import numpy as np
from scipy.special import expit

THRESHOLDS = np.array([.25, .75, 1.25, 1.75])


def object_errors(probabilities, y, mask):
    p = np.asarray(probabilities)
    if p.shape != (*y.shape, len(THRESHOLDS)) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('finite probabilities in [0,1] with matching shape required')
    if not np.isfinite(y[mask]).all():
        raise ValueError('finite observed labels required')
    valid = np.broadcast_to(mask[..., None], p.shape)
    squared = (p-(y[..., None] > THRESHOLDS))**2
    n = valid.sum((1, 2))
    if (n == 0).any():
        raise ValueError('each object needs an observed assay')
    return np.where(valid, squared, 0).sum((1, 2))/n


def fit_temperature(logits, y, mask):
    # One scalar, fixed grid, calibration only; report raw and calibrated results.
    grid = np.exp(np.linspace(-3, 3, 121))
    return float(min(grid, key=lambda t: object_errors(expit(logits/t), y, mask).mean()))


def paired_summary(errors, baseline, groups):
    delta = np.asarray(errors)-baseline
    names, ids = np.unique(groups, return_inverse=True)
    counts, sums = np.bincount(ids), np.bincount(ids, weights=delta)
    rng = np.random.default_rng(23)
    draws = []
    for _ in range(2000):
        selected = rng.integers(0, len(names), len(names))
        draws.append(float(sums[selected].sum()/counts[selected].sum()))
    return {'brier': float(np.mean(errors)), 'minimol_brier': float(np.mean(baseline)),
        'candidate_minus_minimol_delta': float(delta.mean()),
        'descriptive_group_ci95': np.quantile(draws, [.025, .975]).tolist(),
        'n_objects': len(delta), 'n_groups': len(names)}


def prompt(sequence, assay, threshold):
    # Labels, assay measurements and model predictions must never enter this prompt.
    return (f'DNA sequence: <dna>{sequence}</dna>\n'
        f'In a massively parallel reporter assay (MPRA), does this sequence have '
        f'regulatory activity greater than {threshold:g} log2 fold change in {assay} cells? '
        'Answer with exactly one word: Yes or No.')
