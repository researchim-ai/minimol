"""Common regression/event metrics for fixed ensemble-versus-author evaluation."""
import numpy as np
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from minimol.evaluation.carbon_benchmark import THRESHOLDS, fit_temperature

CELLS = ['K562','HepG2','SK-N-SH']


def event_calibration(mu,y):
    sigma = np.maximum(.05,np.std(mu-y,axis=0))
    logits = (mu[...,None]-THRESHOLDS)/sigma[None,:,None]
    temperature = fit_temperature(logits,y,np.ones_like(y,dtype=bool))
    return {'sigma':sigma.tolist(),'temperature':temperature,
            'scope':'fit on reused development validation, no test fitting'}


def probabilities(mu,calibration):
    sigma = np.array(calibration['sigma'])
    return expit((mu[...,None]-THRESHOLDS)/(sigma[None,:,None]*calibration['temperature']))


def regression_metrics(mu,y):
    mu,y = np.asarray(mu,dtype=float),np.asarray(y,dtype=float)
    if mu.shape!=y.shape or mu.ndim!=2 or mu.shape[1]!=3 or not np.isfinite(mu).all() or not np.isfinite(y).all():
        raise ValueError('finite matching Nx3 regression arrays required')
    per_cell = {}
    for c,name in enumerate(CELLS):
        e = mu[:,c]-y[:,c]
        per_cell[name] = {'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt(np.mean(e*e))),
            'pearson':float(pearsonr(mu[:,c],y[:,c]).statistic),
            'spearman':float(spearmanr(mu[:,c],y[:,c]).statistic),'bias':float(e.mean())}
    peak = y.max(1)
    masks = {'weak':peak<.5,'moderate':(peak>=.5)&(peak<2),'strong':peak>=2}
    strata = {}
    for name,mask in masks.items():
        e = mu[mask]-y[mask]
        strata[name] = {'rows':int(mask.sum()),'mae':float(np.abs(e).mean()) if len(e) else None,
            'rmse':float(np.sqrt(np.mean(e*e))) if len(e) else None,
            'per_cell_mae':np.abs(e).mean(0).tolist() if len(e) else None}
    sorted_y = np.sort(y,axis=1)
    untied = sorted_y[:,-1]>sorted_y[:,-2]
    chosen = mu.argmax(1)
    return {'macro_mae':float(np.mean([v['mae'] for v in per_cell.values()])),
            'macro_rmse':float(np.mean([v['rmse'] for v in per_cell.values()])),
            'macro_pearson':float(np.mean([v['pearson'] for v in per_cell.values()])),
            'macro_spearman':float(np.mean([v['spearman'] for v in per_cell.values()])),
            'per_cell':per_cell,'strata':strata,
            'cell_choice_accuracy_untied':float((chosen[untied]==y.argmax(1)[untied]).mean()),
            'cell_choice_untied_rows':int(untied.sum()),
            'cell_choice_mean_regret':float((y.max(1)-y[np.arange(len(y)),chosen]).mean())}


def event_metrics(mu,y,calibration):
    p = probabilities(mu,calibration)
    truth = y[...,None]>THRESHOLDS
    brier = (p-truth)**2
    clipped = np.clip(p,1e-7,1-1e-7)
    nll = -(truth*np.log(clipped)+(~truth)*np.log1p(-clipped))
    ece = 0.
    for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:],strict=True):
        mask = (p>=lo)&(p<=hi if hi==1 else p<hi)
        if mask.any():
            ece += mask.mean()*abs(p[mask].mean()-truth[mask].mean())
    endpoints = {}
    for c,cell in enumerate(CELLS):
        for t,threshold in enumerate(THRESHOLDS):
            actual = truth[:,c,t]
            endpoints[f'{cell}>{threshold:g}'] = {'positive_fraction':float(actual.mean()),
                'brier':float(brier[:,c,t].mean()),
                'auroc':float(roc_auc_score(actual,mu[:,c])) if len(np.unique(actual))==2 else None,
                'auprc':float(average_precision_score(actual,mu[:,c])) if actual.any() else None}
    return {'brier':float(brier.mean()),'nll':float(nll.mean()),'ece_10_equal_width_bins':float(ece),
            'endpoints':endpoints,'calibration':calibration},brier.mean((1,2)),nll.mean((1,2))


def paired_interval(a,b,groups):
    a,b = np.asarray(a),np.asarray(b)
    _,index = np.unique(groups,return_inverse=True)
    counts = np.bincount(index)
    sums = np.bincount(index,weights=a-b)
    rng = np.random.default_rng(731)
    values = []
    for _ in range(2000):
        chosen = rng.integers(0,len(counts),len(counts))
        values.append(float(sums[chosen].sum()/counts[chosen].sum()))
    return {'candidate_minus_reference':float((a-b).mean()),
            'descriptive_locus_bootstrap_CI95':np.quantile(values,[.025,.975]).tolist(),
            'replicates':2000,'loci':len(counts),'rows':len(a),
            'scope':'exploratory paired interval; no correction for prior adaptive development'}


def win_summary(a,b):
    primary = {name:bool(a[name]<b[name]) if name in {'macro_mae','macro_rmse','cell_choice_mean_regret'}
               else bool(a[name]>b[name]) for name in
               ['macro_mae','macro_rmse','macro_pearson','macro_spearman','cell_choice_accuracy_untied','cell_choice_mean_regret']}
    cells = {cell:{name:bool(a['per_cell'][cell][name]<b['per_cell'][cell][name]) if name in {'mae','rmse'}
                  else bool(a['per_cell'][cell][name]>b['per_cell'][cell][name])
                  for name in ['mae','rmse','pearson','spearman']} for cell in CELLS}
    strata = {s:bool(a['strata'][s]['mae']<b['strata'][s]['mae']) for s in ['weak','moderate','strong']}
    return {'macro_and_choice':primary,'cells':cells,'strata_mae':strata,
            'strictly_better_on_all_listed_regression_metrics':all(primary.values()) and all(v for c in cells.values() for v in c.values()) and all(strata.values())}
