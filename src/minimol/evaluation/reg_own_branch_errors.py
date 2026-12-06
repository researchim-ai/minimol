"""Read-only branch attribution; target-informed oracle is diagnostic only."""

import numpy as np


def describe(a, b, y, lengths, reference=None):
    a, b, y = (np.asarray(v, dtype=np.float64) for v in (a, b, y))
    lengths = np.asarray(lengths)
    if a.shape != b.shape or a.shape != y.shape or y.ndim != 2 or y.shape[1] != 3:
        raise ValueError("aligned Nx3 predictions required")
    if not len(y) or lengths.shape != (len(y),) or not all(np.isfinite(v).all() for v in [a, b, y]):
        raise ValueError("finite nonempty aligned inputs required")
    if not ((lengths >= 1) & (lengths <= 200)).all():
        raise ValueError("native insert lengths1..200 required")
    mean = (a + b) * 0.5
    predictions = dict(construct=a, expanded=b, cached_equal_mean=mean)
    if reference is not None:
        reference = np.asarray(reference, dtype=np.float64)
        if reference.shape != y.shape or not np.isfinite(reference).all():
            raise ValueError("aligned finite reference required")
        predictions["published_reference"] = reference
    peak = y.max(1)
    masks = dict(
        all=np.ones(len(y), bool), weak=peak < 0.5,
        moderate=(peak >= 0.5) & (peak < 2), strong=peak >= 2,
        length_1_149=lengths < 150, length_150_199=(lengths >= 150) & (lengths < 200),
        length_200=lengths == 200,
    )
    strata = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        metrics = {}
        for model, mu in predictions.items():
            error = mu[mask] - y[mask]
            metrics[model] = dict(
                mae=float(np.abs(error).mean()),
                macro_rmse=float(np.sqrt(np.square(error).mean(0)).mean()),
                per_cell_mae=np.abs(error).mean(0).tolist(), bias=error.mean(0).tolist(),
                share_total_squared_error=float(np.square(error).sum() / max(np.square(mu-y).sum(), 1e-30)),
            )
        ea, eb = a[mask] - y[mask], b[mask] - y[mask]
        winner_a = np.abs(ea).mean(1) < np.abs(eb).mean(1)
        oracle = np.where(winner_a[:, None], a[mask], b[mask])
        strata[name] = dict(
            rows=int(mask.sum()), metrics=metrics,
            construct_better_row_fraction=float(winner_a.mean()),
            residual_correlation_per_cell=[
                float(np.corrcoef(ea[:, c], eb[:, c])[0, 1])
                if ea[:, c].std() > 0 and eb[:, c].std() > 0 else None for c in range(3)
            ],
            opposite_signed_error_fraction=float((ea * eb < 0).mean()),
            diagnostic_target_selected_row_oracle_mae=float(np.abs(oracle-y[mask]).mean()),
        )
    row_mse = np.square(mean-y).mean(1)
    count = max(1, int(np.ceil(len(y)*0.01)))
    return dict(
        scope="reused validation diagnostic; no fitting, no test, no deployable target-selected oracle",
        oracle_uses_labels=True, oracle_deployable=False,
        top_one_percent_rows_squared_error_share=float(
            np.sort(row_mse)[-count:].sum() / max(row_mse.sum(), 1e-30)
        ),
        strata=strata,
    )
