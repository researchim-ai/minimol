"""Auditable selection replay: outcome labels are disclosed only when queried."""
import numpy as np


class MeasuredPool:
    def __init__(self, candidate_ids, effects):
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError('unique candidate identities required')
        self.ids = tuple(candidate_ids)
        self._effects = np.asarray(effects, dtype=float)
        if self._effects.shape != (len(self.ids),) or not np.isfinite(self._effects).all():
            raise ValueError('aligned measured pool required')
        self.observed = {}

    def query(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self.ids):
            raise ValueError('valid single candidate index required')
        if index in self.observed:
            raise ValueError('duplicate measurements do not create a new query budget')
        self.observed[int(index)] = float(self._effects[index])
        return self.observed[int(index)]


def replay_selection(pool, predictions, uncertainty, *, budget=20, policy='greedy', seed=11):
    mu, sigma = np.asarray(predictions, dtype=float), np.asarray(uncertainty, dtype=float)
    if mu.shape != (len(pool.ids),) or sigma.shape != mu.shape or budget < 1 or budget > len(mu):
        raise ValueError('aligned predictions and feasible query budget required')
    if not np.isfinite(mu).all() or not np.isfinite(sigma).all() or (sigma < 0).any():
        raise ValueError('finite model predictions required')
    if policy not in {'greedy', 'random', 'adaptive_ucb'}:
        raise ValueError('unsupported acquisition policy')
    if pool.observed:
        raise ValueError('fresh hidden-label pool required')
    rng = np.random.default_rng(seed)
    tie_order = rng.permutation(len(mu))
    tie_rank = np.empty(len(mu), dtype=int)
    tie_rank[tie_order] = np.arange(len(mu))
    trace = []
    for step in range(budget):
        available = np.array([i for i in range(len(mu)) if i not in pool.observed])
        if policy == 'random':
            chosen = int(rng.choice(available))
        else:
            score = mu.copy()
            if policy == 'adaptive_ucb':
                # Recalibrate an affine score with observed outcomes only. This is a
                # pool-replay policy, not evidence that novel DNA has been measured.
                x = np.column_stack([mu, np.ones(len(mu))])
                observed = np.array(list(pool.observed), dtype=int)
                precision = np.eye(2)
                rhs = np.array([1., 0.])
                if len(observed):
                    precision += x[observed].T @ x[observed]
                    rhs += x[observed].T @ np.array(list(pool.observed.values()))
                inverse = np.linalg.inv(precision)
                mean = x @ (inverse @ rhs)
                leverage = np.sqrt(np.einsum('ij,jk,ik->i', x, inverse, x))
                score = mean + sigma + leverage
            chosen = int(available[np.lexsort((tie_rank[available], -score[available]))[0]])
        value = pool.query(chosen)
        trace.append({'query': step+1, 'candidate_id': pool.ids[chosen],
                      'observed_effect': value, 'best_observed_effect': max(pool.observed.values())})
    return {'policy': policy, 'budget': budget, 'trace': trace,
            'unique_measured_queries': len(pool.observed), 'scope': 'retrospective replay on an already measured library'}
