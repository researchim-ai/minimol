"""Numerically stable TRAIN statistics; an added development arm, not an external-test change."""

import numpy as np

from minimol import fluoro_projection as original


def fit_projection(x, variant):
    if variant != "train_zscore_f64":
        return original.fit_projection(x, variant)
    x = np.asarray(x)
    mean = x.mean(0, dtype=np.float64)
    scale = x.std(0, dtype=np.float64)
    scale[scale < 1e-6] = 1
    return dict(variant=variant, mean=mean.astype(np.float32), scale=scale.astype(np.float32))


def project(x, state):
    if state["variant"] == "train_zscore_f64":
        return ((x - state["mean"]) / state["scale"]).astype(np.float32)
    return original.project(x, state)
