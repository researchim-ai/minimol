"""Train-only isolated-layer output distortion for a fixed rank budget."""

import math
import time

import torch

from minimol.models.activation_lowrank import allocate, factorize, replace


def pareto_options(options):
    """Drop dominated intermediate ranks, retain the original dense accounting."""
    if not options or options[-1]["rank"] is not None:
        raise ValueError("final original dense option required")
    previous_cost, best = -1, math.inf
    retained = []
    for option in options:
        cost, error = option["parameters"], option["relative_error"]
        if cost <= previous_cost or not math.isfinite(error) or error < 0:
            raise ValueError("increasing parameter costs and finite nonnegative errors required")
        previous_cost = cost
        if error < best or option["rank"] is None:
            retained.append(dict(option))
            best = min(best, error)
    return retained


@torch.no_grad()
def output_rank_search(
    model, spectra, evaluate, reference, original_parameters, cap, deadline=float("inf")
):
    """Evaluate one changed layer at a time; never claim joint-error optimality.

    `evaluate` must use only fixed TRAIN DNA. No labels are accepted by this API.
    The original model's exact modules are restored, including on failure.
    """
    curves, scored = {}, {}
    for name, spectrum in spectra.items():
        original = model.get_submodule(name)
        curve = []
        try:
            for option in spectrum["options"]:
                if time.monotonic() >= deadline:
                    raise TimeoutError("full train-only rank sensitivity horizon not admitted")
                if option["rank"] is None:
                    error = 0.0
                else:
                    replace(model, name, factorize(original, spectrum, option["rank"]))
                    actual = evaluate(model)
                    if actual.shape != reference.shape or not torch.isfinite(actual).all():
                        raise ValueError("finite shape-matched reconstruction outputs required")
                    error = float((actual.double() - reference.double()).square().mean())
                curve.append(
                    {
                        "rank": option["rank"],
                        "parameters": option["parameters"],
                        "relative_error": error,
                    }
                )
        finally:
            replace(model, name, original)
        curves[name] = curve
        scored[name] = {"options": pareto_options(curve)}
    choices, count = allocate(scored, original_parameters, cap)
    return choices, count, curves


def repair_indices(
    order, calibration_rows=2048, repair_rows=8192, probe_rows=2048, wide_rows=32768
):
    """Keep the old disjoint probe and extend repair past it, never through it."""
    cal_end = calibration_rows
    repair_end = cal_end + repair_rows
    probe_end = repair_end + probe_rows
    need = probe_end + wide_rows - repair_rows
    if (
        min(calibration_rows, repair_rows, probe_rows) < 1
        or wide_rows < repair_rows
        or len(order) < need
    ):
        raise ValueError("sufficient disjoint train rows required")
    import numpy as np

    return {
        "calibration": order[:cal_end],
        "repair": order[cal_end:repair_end],
        "probe": order[repair_end:probe_end],
        "wide": np.concatenate([order[cal_end:repair_end], order[probe_end:need]]),
    }
