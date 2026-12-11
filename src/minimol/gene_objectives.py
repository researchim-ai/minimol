"""Explicit binary-CDS objective and two-cohort proper-score selection for new recipes."""

import math

from torch.nn import functional as F


def binary_cds_loss(logits, targets, known, dice_weight=0.0):
    if dice_weight < 0:
        raise ValueError("nonnegative Dice weight required")
    mask = known[:, None, :].expand_as(targets)
    bce = (
        F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none") * mask
    ).sum() / mask.sum().clamp_min(1)
    if not dice_weight:
        return bce
    probability = logits.float().sigmoid()
    dice = 1 - (2 * (probability * targets * mask).sum() + 1) / (
        (probability * mask).sum() + (targets * mask).sum() + 1
    )
    return bce + dice_weight * dice


def proper_score_key(scores, reference, tolerance=0.01, brier_tolerance=0.0):
    required = {"coccidioides", "mycena"}
    if set(scores) != required or set(reference) != required:
        raise ValueError("both declared development genera required")
    if (
        tolerance < 0
        or brier_tolerance < 0
        or any(
            not math.isfinite(s[k]) for s in scores.values() for k in ["macro_f1", "macro_brier"]
        )
    ):
        raise ValueError("finite metrics and nonnegative tolerance required")
    if any(scores[g]["macro_f1"] < reference[g]["macro_f1"] - tolerance for g in required):
        return None
    if any(
        scores[g]["macro_brier"] > reference[g]["macro_brier"] + brier_tolerance for g in required
    ):
        return None
    return (
        -sum(s["macro_brier"] for s in scores.values()) / 2,
        sum(s["macro_f1"] for s in scores.values()) / 2,
    )
