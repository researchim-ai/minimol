"""Validation-only matched error diagnosis; no test access or calibration export."""
import hashlib

import numpy as np
from scipy.optimize import minimize


def grouped_folds(groups):
    return np.array([hashlib.sha256(str(g).encode()).digest()[0] % 2 for g in groups])


def crossfit_affine(mu, y, groups):
    mu, y = np.asarray(mu, dtype=float), np.asarray(y, dtype=float)
    if mu.shape != y.shape or mu.ndim != 2 or not np.isfinite(mu).all() or not np.isfinite(y).all():
        raise ValueError('matching finite prediction/target matrices required')
    folds = grouped_folds(groups)
    if len(folds) != len(y) or set(folds) != {0, 1}:
        raise ValueError('two nonempty grouped folds required')
    result = np.empty_like(mu)
    fits = []
    for held in [0, 1]:
        train, test = folds != held, folds == held
        coefficients = []
        for cell in range(mu.shape[1]):
            x, target = mu[train, cell], y[train, cell]
            def objective(p):
                return np.abs(x*p[0]+p[1]-target).mean()
            initial = np.array([1., np.clip(np.median(target-x), -2., 2.)])
            fit = minimize(objective, initial, method='Powell', bounds=[(.25, 2.), (-2., 2.)],
                           options={'maxiter': 100, 'xtol': 1e-7, 'ftol': 1e-9})
            p = fit.x if objective(fit.x) < objective(initial) else initial
            result[test, cell] = mu[test, cell]*p[0]+p[1]
            coefficients.append({'slope': float(p[0]), 'bias': float(p[1])})
        fits.append({'held_fold': held, 'fit_rows': int(train.sum()), 'score_rows': int(test.sum()),
                     'per_cell': coefficients})
    return result, fits


def summarize(mu, y):
    residual = mu-y
    per_cell = np.abs(residual).mean(0)
    common = y.mean(1)
    mu_common = mu.mean(1)
    return {'macro_mae': float(per_cell.mean()), 'per_cell_mae': per_cell.tolist(),
        'per_cell_mean_residual': residual.mean(0).tolist(),
        'per_cell_prediction_std': mu.std(0).tolist(), 'per_cell_target_std': y.std(0).tolist(),
        'common_activity_mae': float(np.abs(mu_common-common).mean()),
        'cell_contrast_mae': float(np.abs((mu-mu_common[:, None])-(y-common[:, None])).mean()),
        'decomposition_note': 'common/contrast MAEs are descriptive, not additive to total MAE'}


def diagnose(own, reference, y, groups):
    own, reference, y = [np.asarray(a, dtype=float) for a in [own, reference, y]]
    if own.shape != reference.shape or own.shape != y.shape or len(groups) != len(y):
        raise ValueError('aligned predictions and groups required')
    raw_own, raw_ref = summarize(own, y), summarize(reference, y)
    own_cal, own_fits = crossfit_affine(own, y, groups)
    ref_cal, ref_fits = crossfit_affine(reference, y, groups)
    calibrated_own, calibrated_ref = summarize(own_cal, y), summarize(ref_cal, y)
    gap = raw_own['macro_mae']-raw_ref['macro_mae']
    strata = []
    peak = y.max(1)
    masks = [('max_activity<0.5', peak < .5), ('0.5<=max_activity<2', (peak >= .5) & (peak < 2)),
             ('max_activity>=2', peak >= 2)]
    for name, mask in masks:
        if not mask.any():
            continue
        a, b = summarize(own[mask], y[mask]), summarize(reference[mask], y[mask])
        delta = a['macro_mae']-b['macro_mae']
        strata.append({'stratum': name, 'rows': int(mask.sum()), 'own': a, 'malinois': b,
                       'delta_mae': delta, 'contribution_to_total_gap': float(mask.mean()*delta)})
    cell_bins = []
    for cell in range(3):
        items = []
        for name, mask in [('activity<0.5', y[:, cell] < .5),
            ('0.5<=activity<2', (y[:, cell] >= .5) & (y[:, cell] < 2)),
            ('activity>=2', y[:, cell] >= 2)]:
            if mask.any():
                a = float(np.abs(own[mask, cell]-y[mask, cell]).mean())
                b = float(np.abs(reference[mask, cell]-y[mask, cell]).mean())
                items.append({'stratum': name, 'rows': int(mask.sum()), 'own_mae': a,
                              'malinois_mae': b, 'delta_mae': a-b})
        cell_bins.append(items)
    return {'status': 'completed', 'split': 'full_public_validation', 'rows': len(y),
        'assays': ['K562', 'HepG2', 'SK-N-SH'], 'own_raw': raw_own, 'malinois_raw': raw_ref,
        'raw_mae_gap': gap, 'own_crossfit_affine': calibrated_own,
        'malinois_crossfit_affine': calibrated_ref,
        'crossfit_mae_gap': calibrated_own['macro_mae']-calibrated_ref['macro_mae'],
        'own_mae_reduction_from_affine': raw_own['macro_mae']-calibrated_own['macro_mae'],
        'own_affine_fits': own_fits, 'malinois_affine_fits': ref_fits,
        'max_activity_strata': strata, 'per_cell_activity_strata': cell_bins,
        'calibration_scope': 'group-hash two-fold L1 affine; both models same procedure; no deploy calibration exported',
        'limitations': 'Repeatedly used validation; model selected using this validation; OOF is not independent release evidence',
        'test_labels_read': False, 'architecture_change_tested': False}
