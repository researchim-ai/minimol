"""Frozen GFP feature projections for TRAIN-only protein-level development experiments."""

import numpy as np

VARIANTS = ("train_zscore", "physical", "physical_no_reference")


def physical(x, *, remove_reference=False):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 601 or not np.isfinite(x).all():
        raise ValueError("finite [rows,601] mutation features required")
    count = x[:, -5]
    if np.any((count < 0) | (count > 512)):
        raise ValueError("bounded canonical substitution counts required")
    divisor = np.maximum(count, 1)[:, None]
    z = x.copy()
    z[:, :400] /= divisor
    z[:, 440:596] /= divisor
    z[:, -5] = np.log1p(count) / np.log(513)
    z[:, -4] = x[:, -4]
    z[:, -3] = x[:, -3] * 100 / 512
    z[:, -2] = x[:, -2]
    z[:, -1] = x[:, -1] / np.maximum(count * (count - 1) / 2, 1)
    if remove_reference:
        z[:, 420:440] = x[:, 420:440] - x[:, 400:420]
        z[:, 400:420] = 0
        z[:, -3] = 0
    if np.any(np.abs(z) > 1.00001):
        raise ValueError("feature values exceed theoretical physical bounds")
    return z


def fit_projection(x, variant):
    if variant not in VARIANTS:
        raise ValueError("unknown preregistered projection")
    if variant == "train_zscore":
        mean = x.mean(0)
        scale = x.std(0)
        scale[scale < 1e-6] = 1
        return dict(variant=variant, mean=mean, scale=scale)
    return dict(variant=variant)


def project(x, state):
    variant = state["variant"]
    if variant == "train_zscore":
        return ((x - state["mean"]) / state["scale"]).astype(np.float32)
    if variant not in VARIANTS:
        raise ValueError("unknown preregistered projection")
    return physical(x, remove_reference=variant == "physical_no_reference")
