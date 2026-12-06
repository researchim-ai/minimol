"""Measured-effect and fixed-budget panel evaluation; model scores are not truth."""
import hashlib

import numpy as np


def select_panel(candidates, scores, k):
    """The selector accepts identities/constraints, never experimental outcome columns."""
    forbidden = {'delta', 'p_value', 'hit', 'Coefficient', 'RNA', 'rna_count'}
    if forbidden & set(candidates) or set(candidates) - {'variant_id', 'reference_id', 'context'}:
        raise ValueError('experimental outcomes must not enter selection')
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(candidates),) or not np.isfinite(scores).all() or k < 1:
        raise ValueError('finite aligned scores and positive panel size required')
    tie = np.array([int(hashlib.sha256(str(v).encode()).hexdigest()[:15], 16)
                    for v in candidates['variant_id']], dtype=np.int64)
    return np.lexsort((tie, -scores))[:min(k, len(scores))]


def calibrate_residual_scale(rows, mu, sigma, *, level=.9):
    if not 0 < level < 1 or not (rows['split'] == 'validation').all():
        raise ValueError('calibration uses validation only')
    mu, sigma = np.asarray(mu), np.asarray(sigma)
    if (mu.shape != (len(rows),) or sigma.shape != mu.shape or not len(rows)
            or not np.isfinite(mu).all() or not np.isfinite(sigma).all() or (sigma <= 0).any()):
        raise ValueError('finite predictions and positive scales required')
    score = abs(rows['delta'].to_numpy() - mu) / sigma
    global_q = float(np.quantile(score, level, method='higher'))
    contexts = {}
    for name, ids in rows.groupby('context', sort=False).indices.items():
        contexts[name] = float(np.quantile(score[ids], level, method='higher')) if len(ids) >= 50 else global_q
    return {'level': level, 'global_multiplier': global_q, 'context_multipliers': contexts,
            'calibration_variants': len(rows), 'calibration_elements': rows['family'].nunique(),
            'scope': 'empirical residual calibration on held-out elements; no exchangeability/coverage guarantee'}


def evaluate_edits(rows, mu, sigma, calibration, *, ks=(1, 5, 10, 20), hit_delta=.25, hit_pvalue=.05):
    mu, sigma = np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float)
    if mu.shape != (len(rows),) or sigma.shape != mu.shape or not np.isfinite(mu).all():
        raise ValueError('aligned finite variant predictions required')
    if not np.isfinite(sigma).all() or (sigma <= 0).any() or rows['variant_id'].duplicated().any():
        raise ValueError('positive finite uncertainty and unique identities required')
    y = rows['delta'].to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError('experimental effects must be finite')
    q = np.array([calibration['context_multipliers'].get(c, calibration['global_multiplier']) for c in rows['context']])
    radius = q * sigma
    pools = []
    for name, ids in rows.groupby('reference_id', sort=False).indices.items():
        observed = rows.iloc[ids]
        actual, pred, uncertainty = y[ids], mu[ids], radius[ids]
        hits = (actual >= hit_delta) & (observed['p_value'].to_numpy() <= hit_pvalue)
        safe = observed[['variant_id']].reset_index(drop=True)
        policies = {}
        for policy, score in [('predicted_effect', pred), ('lower_bound', pred - uncertainty)]:
            metrics = {}
            for k in ks:
                selected = select_panel(safe, score, k)
                oracle = np.argsort(-actual)[:len(selected)]
                metrics[str(k)] = {'selected_n': len(selected),
                    'mean_measured_effect': float(actual[selected].mean()),
                    'effect_hit_rate': float(hits[selected].mean()),
                    'oracle_mean_measured_effect': float(actual[oracle].mean()),
                    'regret': float(actual[oracle].mean() - actual[selected].mean()),
                    'uniform_random_expected_effect': float(actual.mean()),
                    'uniform_random_expected_hit_rate': float(hits.mean())}
            policies[policy] = metrics
        pools.append({'reference_id': name, 'family': observed['family'].iloc[0],
            'context': observed['context'].iloc[0], 'variants': len(ids),
            'mae': float(abs(actual - pred).mean()), 'zero_effect_mae': float(abs(actual).mean()),
            'sign_accuracy_abs_effect_ge_hit_threshold': (float((np.sign(pred[abs(actual) >= hit_delta])
                == np.sign(actual[abs(actual) >= hit_delta])).mean()) if (abs(actual) >= hit_delta).any() else None),
            'interval_coverage': float((abs(actual - pred) <= uncertainty).mean()),
            'mean_interval_width': float(2 * uncertainty.mean()), 'policies': policies})
    risk = {}
    for coverage in [1., .8, .5]:
        retained = np.argsort(radius, kind='stable')[:max(1, int(len(rows) * coverage))]
        risk[str(coverage)] = {'retained': len(retained), 'mae': float(abs(y[retained] - mu[retained]).mean())}
    return {'variant_mae': float(abs(y - mu).mean()),
            'element_macro_mae': float(np.mean([p['mae'] for p in pools])),
            'zero_effect_variant_mae': float(abs(y).mean()), 'pools': pools,
            'risk_at_fixed_retained_coverage': risk, 'interval_coverage': float((abs(y - mu) <= radius).mean()),
            'hit_definition': {'coefficient_at_least': hit_delta, 'p_value_at_most': hit_pvalue},
            'truth': 'experimental linear-model coefficients; no new wet-lab or off-target selectivity claim'}


def compare_edit_reports(candidate, reference, *, replicates=2000):
    left = {p['family']: p for p in candidate['pools']}
    right = {p['family']: p for p in reference['pools']}
    if set(left) != set(right) or not left:
        raise ValueError('same held-out parent families required')
    delta = np.array([left[k]['mae'] - right[k]['mae'] for k in sorted(left)])
    rng = np.random.default_rng(11)
    draws = delta[rng.integers(0, len(delta), size=(replicates, len(delta)))].mean(1)
    return {'element_macro_mae_delta': float(delta.mean()),
            'descriptive_parent_bootstrap_ci95': np.quantile(draws, [.025, .975]).tolist(),
            'parent_families': len(delta), 'replicates': replicates,
            'scope': 'descriptive parent-level interval; few parents and one seed are not release confirmation'}
