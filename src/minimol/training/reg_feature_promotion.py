"""Predeclared promotion gate for a single compact feature-transfer candidate."""
import math


def promotion_gate(report, *, previous_mae, remaining_seconds, fit_wall_seconds,
                   fit_epochs=16, max_fit_seconds=7200):
    if report.get('epochs_finetuning') != 24 or report.get('param_count') != 915375:
        raise ValueError('expected the unchanged 24-epoch compact candidate')
    if report.get('official_test_used') is not False:
        raise ValueError('test exposure is incompatible with this development gate')
    keys = ['best_uncalibrated_brier', 'random_init_same_rung_brier', 'inner_macro_mae']
    values = [report[k] for k in keys]
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError('finite positive development metrics required')
    if not all(math.isfinite(v) and v > 0 for v in
               [previous_mae, remaining_seconds, fit_wall_seconds, fit_epochs]):
        raise ValueError('finite positive budget/reference required')
    gain = 1 - values[0] / values[1]
    # Extra prediction/calibration time is included rather than extrapolated as training.
    projected = fit_wall_seconds / fit_epochs * 36 * 1.35 + 120
    reasons = []
    if gain < .005:
        reasons.append('less_than_0.5pct_brier_gain_at_equal_supervised_rung')
    if values[2] > previous_mae:
        reasons.append('MAE_regressed_since_rung8')
    if projected > max_fit_seconds or projected + 480 > remaining_seconds:
        reasons.append('insufficient_inherited_runtime')
    return {'status': 'PASS' if not reasons else 'NO_GO', 'reasons': reasons,
            'relative_brier_gain': gain, 'projected_fit_seconds': projected,
            'remaining_seconds': remaining_seconds, 'budget_reset': False}
