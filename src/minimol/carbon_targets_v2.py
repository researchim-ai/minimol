"""Versioned ±2 signed-occupancy adapter; retain original strict adapter for frozen runs."""

import numpy as np

from minimol.carbon_training_data import carbon_row


def signed_occupancy_row(row):
    raw = np.asarray([row["label+"], row["label-"]])
    if (
        raw.shape != (2, 98304)
        or raw.dtype.kind not in "iu"
        or not np.isin(raw, [-2, -1, 0, 1, 2]).all()
    ):
        raise ValueError("aligned integer signed occupancy values -2,-1,0,1,2 required")
    binary = (raw != 0).astype(np.uint8)
    proxy = dict(row)
    proxy["label+"], proxy["label-"] = binary
    codes, _, checked, metadata = carbon_row(
        proxy
    )  # includes exact coordinates, ACGTN and gene_ratio checks
    return codes, raw.astype(np.int8), checked, metadata
