"""Trusted-host measured assay-panel replay; strategies receive public dicts only."""
import copy

import numpy as np


def entropy(p):
    p=np.clip(np.asarray(p,dtype=float),1e-12,1-1e-12)
    return -p*np.log(p)-(1-p)*np.log(1-p)


class PanelEnv:
    def __init__(self,ids,assays,probabilities,outcomes,*,budget=12,costs=None):
        n,k=len(ids),len(assays)
        p=np.asarray(probabilities,dtype=float)
        y=np.asarray(outcomes,dtype=float)
        costs=np.ones(k) if costs is None else np.asarray(costs,dtype=float)
        if n<1 or k<2 or len(set(ids))!=n or len(set(assays))!=k or p.shape!=(n,k) or y.shape!=(n,k):
            raise ValueError('unique candidate/assay IDs and aligned matrices required')
        if not np.isfinite(p).all() or ((p<0)|(p>1)).any() or not np.isin(y,[0.,1.]).all():
            raise ValueError('finite probabilities and completely measured binary subpanel required')
        if costs.shape!=(k,) or not np.isfinite(costs).all() or (costs<=0).any() or not np.isfinite(budget) or budget<0:
            raise ValueError('explicit nonnegative budget and positive assay costs required')
        self.ids=list(ids)
        self.assays=list(assays)
        self.p=np.clip(p.copy(),1e-6,1-1e-6)
        self._truth=y.copy()
        self.costs=costs.copy()
        self.budget=float(budget)
        self._active=False

    def reset(self):
        self._observed=np.full_like(self.p,np.nan)
        self._spent=0.
        self._queries=0
        self._active=True
        return self.observation()

    def observation(self):
        if not self._active:
            raise RuntimeError('reset required')
        known=np.isfinite(self._observed)
        positive=np.any(self._observed==1,axis=1)
        certified=positive|known.all(axis=1)
        remaining=np.where(known,0.,self.p)
        probability=1-np.prod(1-remaining,axis=1)
        probability[positive]=1.
        actions=[dict(candidate_id=id,assay=assay,cost=float(self.costs[j]))
                 for i,id in enumerate(self.ids) for j,assay in enumerate(self.assays)
                 if not certified[i] and not known[i,j] and self._spent+self.costs[j]<=self.budget+1e-9]
        return dict(schema='minimol_panel_observation_v1',candidate_ids=self.ids.copy(),assays=self.assays.copy(),
                    probabilities=self.p.tolist(),profile_probability=probability.tolist(),certified=certified.tolist(),
                    observed={id:{a:int(self._observed[i,j]) for j,a in enumerate(self.assays) if known[i,j]} for i,id in enumerate(self.ids)},
                    remaining_budget=max(0.,self.budget-self._spent),spent=self._spent,queries=self._queries,
                    valid_actions=actions,done=not actions,
                    profile_definition='any measured active label in this assay subset; not clinical toxicity',
                    probability_semantics='independent-assay probability heuristic updated with queried labels; not a calibrated joint confidence guarantee',
                    cost_units='simulated assay units; not laboratory prices')

    def step(self,action):
        obs=self.observation()
        if obs['done']:
            raise RuntimeError('episode finished')
        if not isinstance(action,dict) or set(action)!={'candidate_id','assay'}:
            raise ValueError('candidate_id and assay action required')
        matching=next((a for a in obs['valid_actions'] if all(a[k]==action[k] for k in action)),None)
        if matching is None:
            raise ValueError('invalid, duplicate, certified or unaffordable query')
        i=self.ids.index(action['candidate_id'])
        j=self.assays.index(action['assay'])
        self._observed[i,j]=self._truth[i,j]  # only this cell is disclosed
        self._queries+=1
        self._spent+=self.costs[j]
        return self.observation()

    def _host_metrics(self):
        """Evaluator only, never passed to a strategy/tool observation."""
        obs=self.observation()
        p=np.asarray(obs['profile_probability'])
        truth=self._truth.max(axis=1).astype(int)
        pred=(p>=.5).astype(int)
        certified=np.asarray(obs['certified'])
        tp=int(((truth==1)&(pred==1)).sum())
        tn=int(((truth==0)&(pred==0)).sum())
        fp=int(((truth==0)&(pred==1)).sum())
        fn=int(((truth==1)&(pred==0)).sum())
        return dict(accuracy=float((pred==truth).mean()),brier=float(((p-truth)**2).mean()),
                    balanced_accuracy=float(.5*(tp/(tp+fn)+tn/(tn+fp))) if tp+fn and tn+fp else None,
                    profile_positive_rate=float(truth.mean()),false_active=fp,false_inactive=fn,
                    certified_coverage=float(certified.mean()),certified_accuracy=float((pred[certified]==truth[certified]).mean()) if certified.any() else None,
                    deferred_candidates=int((~certified).sum()),spent=float(self._spent),queries=self._queries)


def choose(observation,policy,rng):
    """No environment, unqueried outcomes, future reward or host metric argument."""
    actions=observation['valid_actions']
    if not actions:
        raise ValueError('no valid action')
    if policy=='random':
        a=actions[int(rng.integers(len(actions)))]
    elif policy=='fixed_order':
        a=min(actions,key=lambda a:(a['candidate_id'],a['assay']))
    else:
        p=np.array(observation['probabilities'])
        q=np.array(observation['profile_probability'])
        ids=observation['candidate_ids']
        assays=observation['assays']
        scores=[]
        for a in actions:
            i,j=ids.index(a['candidate_id']),assays.index(a['assay'])
            if policy=='assay_uncertainty':
                gain=float(entropy(p[i,j]))
            elif policy=='greedy_certification':
                unknown=len(assays)-len(observation['observed'][a['candidate_id']])
                gain=1. if unknown==1 else p[i,j]
            elif policy in {'profile_information','frozen_information'}:
                current=q[i] if policy=='profile_information' else 1-float(np.prod(1-p[i]))
                negative=1-(1-current)/(1-p[i,j])
                gain=float(entropy(current)-(1-p[i,j])*entropy(np.clip(negative,0.,1.)))
            else:
                raise ValueError('unknown panel strategy')
            scores.append(gain/a['cost'])
        a=actions[int(np.argmax(scores))]
    return copy.deepcopy({k:a[k] for k in ['candidate_id','assay']})
